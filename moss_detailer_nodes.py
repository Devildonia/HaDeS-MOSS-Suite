"""MOSS Face Detailer: finds the faces (or the hands) with MOSS-Image's own text encoder (Qwen3.5-9B, whose file holds the vision
tower; no YOLO, SAM or other detector file), redraws each on a crop at about 1 MP and pastes it back with a feathered edge; target
"eyes" redraws only the eyes, found by Qwen inside each face's crop.
Measured (tools/RESULTS.md, "Turbo face detailer"): the face pass costs about the VRAM of generating the image, whatever its size.
Hands and eyes: RESULTS "Qwen as a hand and eye finder" and "Redrawing hands and eyes" (2026-12-10)."""
import logging
import re

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
import nodes

from .moss_common import decode_fitting, file_sig, format_info
from .moss_enhancer_nodes import decode_fallback
from .moss_lora_nodes import apply_lora
from .moss_sampler_nodes import with_shift

FIND_FACES = ("Find every human face in this image. Answer only with a JSON list of boxes, one per face, as "
              "[x_min, y_min, x_max, y_max] with coordinates normalised to 0-1000 (0,0 top-left, 1000,1000 bottom-right). "
              "Include small and partly hidden faces. Answer [] if there is none.")
FIND_HANDS = ("Find every human hand in this image. Answer only with a JSON list of boxes, one per hand, as "
              "[x_min, y_min, x_max, y_max] with coordinates normalised to 0-1000 (0,0 top-left, 1000,1000 bottom-right). "
              "Include small and partly hidden hands. Answer [] if there is none.")
FIND_EYES = ("Find every human eye in this image. Answer only with a JSON list of boxes, one per eye, as "
             "[x_min, y_min, x_max, y_max] with coordinates normalised to 0-1000 (0,0 top-left, 1000,1000 bottom-right). "
             "Include small eyes. Answer [] if there is none.")
TARGETS = ("face", "eyes", "hands")
# measured settings per target (tools/RESULTS.md, 2026-12-10): hands cropped 0.1 wider than faces (x1.7 at the default 1.6, the
# crop of the 2026-12-06 hand tests) with an ellipse 1.41 x the box (it reaches the box's corners: fingers); eyes as an ellipse
# 1.5 x each eye box (lids), feathered over half the face's feather at the crop's scale. One value each, not swept.
HAND_CROP_EXTRA = 0.1
HAND_MASK_GROW = 1.41
EYE_MASK_GROW = 1.5
BOX = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
MAX_ANSWER = 600
MASK_GROW = 1.0  # the ellipse's radii over the face box's half sides
SAME_FACE = 0.7  # two boxes overlapping this much (intersection over union) are one face read twice
SEED_RANGE = 1 << 64  # the seed widget's range: seed + n wraps inside it (audit 1.0.5 #13)
COLORS = ((1.0, 0.25, 0.25), (0.25, 0.85, 1.0), (1.0, 0.85, 0.2), (0.5, 1.0, 0.4))


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def parse_boxes(text, width, height):
    """Face boxes in image pixels from Qwen's answer ([x1, y1, x2, y2] lists in 0-1000, bare or as "bbox_2d"); boxes outside
    the image or with no area are dropped, and a box that repeats one already read (SAME_FACE overlap) is dropped too, so one
    face is never redrawn twice (audit 1.0.5 #6)."""
    boxes = []
    for m in BOX.finditer(text):
        x1, y1, x2, y2 = (float(v) for v in m.groups())
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, y1 = max(0.0, x1) * width / 1000.0, max(0.0, y1) * height / 1000.0
        x2, y2 = min(1000.0, x2) * width / 1000.0, min(1000.0, y2) * height / 1000.0
        if x2 - x1 >= 2 and y2 - y1 >= 2 and all(iou((x1, y1, x2, y2), b) < SAME_FACE for b in boxes):
            boxes.append((x1, y1, x2, y2))
    return boxes


def answer_read(text, boxes):
    """How Qwen's answer was read: "boxes" (faces found), "none" (an empty list, or boxes with no usable area: no face) or
    "unreadable" (neither, e.g. cut off or prose), so a failed reading is not reported as an image with no face (audit 1.0.5 #6)."""
    if boxes:
        return "boxes"
    return "none" if re.search(r"\[\s*\]", text or "") or BOX.search(text or "") else "unreadable"


def report_shift(model):
    """The flow shift the faces are sampled at, or None when the model does not say (a stand-in model in a test)."""
    try:
        return round(float(model.get_model_object("model_sampling").shift), 4)
    except (AttributeError, TypeError, ValueError):
        return None


def find_faces(clip, image, question=None):
    """Qwen's answer and the boxes (faces, or what `question` asks for) for one image (1, H, W, 3), greedy, as the core's
    Generate Text node asks it."""
    tokens = clip.tokenize(question or FIND_FACES, image=image[:1, :, :, :3], min_length=1, thinking=False)
    with decode_fallback():
        ids = clip.generate(tokens, do_sample=False, max_length=MAX_ANSWER, temperature=1.0, top_k=50, top_p=1.0, min_p=0.0,
                            repetition_penalty=1.0, seed=0)
    answer = clip.decode(ids)
    answer = re.sub(r"<think>.*?(</think>|$)", "", answer.split("</think>")[-1], flags=re.DOTALL).strip()  # (audit ed91888 M23)
    return answer, parse_boxes(answer, int(image.shape[2]), int(image.shape[1]))


def crop_region(box, width, height, crop_factor):
    """The box grown crop_factor times around its centre, clamped to the image: (x1, y1, x2, y2) in whole pixels."""
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    hw, hh = (box[2] - box[0]) * crop_factor / 2.0, (box[3] - box[1]) * crop_factor / 2.0
    x1, y1 = max(0, int(round(cx - hw))), max(0, int(round(cy - hh)))
    x2, y2 = min(width, int(round(cx + hw))), min(height, int(round(cy + hh)))
    return x1, y1, x2, y2


def sample_size(w, h, size):
    """The crop's size for sampling: long side `size`, both sides multiples of 16 (MOSS's latent is 1/16 of the image)."""
    k = size / float(max(w, h))
    return max(16, int(round(w * k / 16.0)) * 16), max(16, int(round(h * k / 16.0)) * 16)


def face_mask(box, region, feather, grow=None, boxes=None):
    """(H, W) mask on the crop: the ellipse inside the face box (`grow`, by default MASK_GROW, times its half sides), its edge
    blurred over `feather` pixels. Measured (tools/RESULTS.md): an ellipse 1.41 x the box redrew hair and outline and moved faces
    further from the original. `boxes` (in the crop's pixels) gives several ellipses at once (the eyes)."""
    x1, y1, x2, y2 = region
    h, w = y2 - y1, x2 - x1
    grow = MASK_GROW if grow is None else grow
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32) + 0.5, torch.arange(w, dtype=torch.float32) + 0.5, indexing="ij")
    mask = torch.zeros(h, w)
    for b in boxes if boxes is not None else [(box[0] - x1, box[1] - y1, box[2] - x1, box[3] - y1)]:
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        rx, ry = max(1.0, (b[2] - b[0]) / 2.0 * grow), max(1.0, (b[3] - b[1]) / 2.0 * grow)
        mask = torch.maximum(mask, ((((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0).float())
    if feather <= 0:
        return mask
    # blurred, then faded to 0 over `feather` pixels at the crop's own edges, so no seam is left where the crop ends
    ramp_x = ((torch.minimum(xx, w - xx)) / feather).clamp(0.0, 1.0)
    ramp_y = ((torch.minimum(yy, h - yy)) / feather).clamp(0.0, 1.0)
    return blur(mask, feather) * ramp_x * ramp_y


def blur(mask, radius):
    """Gaussian blur of a (H, W) mask, sigma radius / 2, edges replicated."""
    sigma = max(radius / 2.0, 0.5)
    k = int(radius) * 2 + 1
    x = torch.arange(k, dtype=torch.float32) - radius
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    m = mask[None, None]
    m = F.conv2d(F.pad(m, (int(radius), int(radius), 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, int(radius), int(radius)), mode="replicate"), g.view(1, 1, k, 1))
    return m[0, 0].clamp(0.0, 1.0)


def scale(image, w, h):
    """(1, H, W, C) image to w x h, lanczos."""
    return comfy.utils.common_upscale(image.movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1).clamp(0.0, 1.0)


def draw_boxes(image, boxes, kept):
    """A copy of the image with each face box outlined (kept ones in colour, skipped ones grey), 6 px wide at 1 MP."""
    out = image.clone()
    h, w = int(out.shape[0]), int(out.shape[1])
    t = max(2, round(6 * ((w * h) / (1024 * 1024)) ** 0.5))
    for i, b in enumerate(boxes):
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(w, int(round(b[2]))), min(h, int(round(b[3])))
        color = torch.tensor(COLORS[i % len(COLORS)] if i in kept else (0.6, 0.6, 0.6), dtype=out.dtype)
        tb = max(1, min(t, (min(x2 - x1, y2 - y1)) // 6))  # small boxes (eyes) keep their inside visible
        out[y1:min(h, y1 + tb), x1:x2, :3] = color
        out[max(0, y2 - tb):y2, x1:x2, :3] = color
        out[y1:y2, x1:min(w, x1 + tb), :3] = color
        out[y1:y2, max(0, x2 - tb):x2, :3] = color
    return out


def plain_conditioning(positive, negative):
    """The crop is a new, smaller picture: a control map or an edit reference made for the whole image would not line up with it."""
    for c in list(positive or []) + list(negative or []):
        opts = c[1] if isinstance(c, (list, tuple)) and len(c) > 1 and isinstance(c[1], dict) else {}
        if opts.get("concat_latent_image") is not None or opts.get("reference_latents"):
            raise ValueError("MOSS Face Detailer: the conditioning carries a control map or an edit reference made for the whole image; "
                             "connect the plain prompt instead (e.g. the Prompt Enhancer's positive / negative before MOSS Control).")


class HaDeSMossFaceDetailer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP", {"tooltip": "MOSS-Image's text encoder (type moss_image): it finds the faces (Qwen3.5 sees the image) and no "
                                             "other detector is loaded. int8 and w4a8 gave the same box on the measured image (tools/RESULTS.md)."}),
                "vae": ("VAE",),
                "positive": ("CONDITIONING", {"tooltip": "The image's own prompt. Measured: a close-up face prompt per crop added nothing over the "
                                                         "scene prompt (tools/RESULTS.md)."}),
                "negative": ("CONDITIONING",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                                 "tooltip": "Seed of the first face; each next face uses seed + 1, + 2, ..."}),
                "denoise": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "How much of each face is redrawn; 0 leaves the image as it is. Measured with Turbo Base v2.0, 8 steps, 12 "
                                                 "images (ArcFace likeness, sweep on Impact FaceDetailer at the same settings): 0.40 mean 0.78, 0.50 0.71, 0.55 "
                                                 "0.66 but picked in blind pairs; this node at 0.50: 0.68 (tools/RESULTS.md)."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": "8 with a turbo LoRA (measured). With the turbo input "
                                                                                   "connected, the turbo node's steps are used instead."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "1 with a turbo LoRA (measured). With the turbo input connected, the turbo node's CFG is used instead."}),
                "crop_factor": ("FLOAT", {"default": 1.6, "min": 1.0, "max": 4.0, "step": 0.1,
                                          "tooltip": "How much of the face's surroundings each crop takes: the face box times this. 1.6 is what was measured."}),
                "crop_size": ("INT", {"advanced": True, "default": 1024, "min": 512, "max": 2048, "step": 16,
                                      "tooltip": "Long side each crop is sampled at. 1024 (about 1 MP for a square crop) is what was measured; "
                                                 "a face whose crop is already larger is left as it is."}),
                "feather": ("INT", {"advanced": True, "default": 20, "min": 0, "max": 128,
                                    "tooltip": "Soft edge, in pixels of the image, where the redrawn face meets the original."}),
                "max_faces": ("INT", {"advanced": True, "default": 8, "min": 1, "max": 64, "tooltip": "How many faces (or hands) are redrawn, the largest first; "
                                                                                     "one skipped for its size does not count. The rest are left as they are."}),
                "target": (list(TARGETS), {"default": "face",
                                           "tooltip": "What is redrawn: face, eyes (found inside each face's crop: 91 % of the eyes, 46 % on the whole image) or "
                                                      "hands. Blind review on 48 images: eyes clearly better, hands more subtly (tools/RESULTS.md). For several, "
                                                      "chain one detailer per target."}),
            },
            "optional": {
                "turbo": ("MOSS_TURBO", {"tooltip": "Optional: a MOSS Turbo LoRA, applied as in the MOSS KSampler (its steps, CFG, sampler and "
                                                    "scheduler). Measured with Turbo Base v2.0 on Base."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "boxes", "info")
    FUNCTION = "detail"
    CATEGORY = "HaDeS/MOSS/2 Fix and Guide"
    DESCRIPTION = ("Face, eye and hand fixer for MOSS-Image: Qwen3.5 (the text encoder) finds the faces (or hands), each is cropped, sampled "
                   "again at about 1 MP and pasted back with a soft edge; target eyes redraws only the eyes inside each face's crop. No YOLO / "
                   "SAM files. boxes shows what was found (grey: skipped).")

    def detail(self, image, model, clip, vae, positive, negative, seed, denoise, steps, cfg, crop_factor, crop_size, feather, max_faces,
               turbo=None, target="face"):
        if target not in TARGETS:
            raise ValueError(f"MOSS Face Detailer: target must be one of {', '.join(TARGETS)}, not {target!r}")
        if not hasattr(clip, "generate"):
            raise ValueError("MOSS Face Detailer: this CLIP cannot generate text; use MOSS-Image's text encoder (type moss_image)")
        plain_conditioning(positive, negative)
        sampler_name, scheduler = "euler", "simple"
        if turbo is not None and turbo["strength"] != 0.0 and turbo.get("enabled", True):
            model = apply_lora(model, turbo["lora_name"], turbo["strength"])
            steps, cfg, sampler_name, scheduler = turbo["steps"], turbo["cfg"], turbo["sampler_name"], turbo["scheduler"]
            if turbo.get("shift"):  # the shift the turbo file asks for (Turbo Faithful: 9), as the MOSS KSampler uses it (audit 38b8f4f M3)
                model = with_shift(model, float(turbo["shift"]))
        else:
            turbo = None
        flow_shift = report_shift(model)

        question = FIND_HANDS if target == "hands" else FIND_FACES
        crop_k = crop_factor + HAND_CROP_EXTRA if target == "hands" else crop_factor
        grow = HAND_MASK_GROW if target == "hands" else None
        images, masks, previews, report = [], [], [], []
        n = 0
        for b in range(image.shape[0]):
            img = image[b:b + 1, :, :, :3].float().cpu()
            H, W = int(img.shape[1]), int(img.shape[2])
            answer, boxes = find_faces(clip, img, question)
            read = answer_read(answer, boxes)
            if read == "unreadable":
                logging.warning(f"[HaDeS MOSS Face Detailer] image {b}: the text encoder's answer was not a list of boxes, no face redrawn: {answer[:120]!r}")
            order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
            out = img.clone()
            total = torch.zeros(H, W)
            kept, faces, n_image, eye_boxes = set(), [], 0, []
            for i in order:
                box = boxes[i]
                region = crop_region(box, W, H, crop_k)
                x1, y1, x2, y2 = region
                cw, ch = x2 - x1, y2 - y1
                entry = {"box": [round(v) for v in box], "crop": list(region)}
                if n_image >= max_faces:  # counts the faces redrawn, not the place in the list (audit 1.0.5 #5)
                    entry["skipped"] = "max_faces"
                elif denoise <= 0.0:  # nothing to redraw: no VAE round trip or rescaling touches the image (audit 1.0.5 #4)
                    entry["skipped"] = "denoise 0"
                elif max(cw, ch) > crop_size:
                    entry["skipped"] = f"crop {cw}x{ch} already larger than crop_size"
                elif cw < 8 or ch < 8:
                    entry["skipped"] = "too small"
                if "skipped" in entry:
                    faces.append(entry)
                    continue
                comfy.model_management.throw_exception_if_processing_interrupted()
                sw, sh = sample_size(cw, ch, crop_size)
                crop = scale(out[:, y1:y2, x1:x2, :], sw, sh)
                if target == "eyes":
                    # the eyes are asked for on the face's crop at sampling size (on the whole image Qwen missed the small faces' eyes)
                    eye_answer, eyes = find_faces(clip, crop, FIND_EYES)
                    if not eyes:
                        # a reading that failed is not "no eyes" (audit 38b8f4f M2)
                        entry["eye_read"] = answer_read(eye_answer, eyes)
                        entry["skipped"] = ("the eye answer was not understood" if entry["eye_read"] == "unreadable"
                                            else "no eyes found in the face's crop")
                        faces.append(entry)
                        continue
                    kx, ky = cw / float(sw), ch / float(sh)
                    in_crop = [(e[0] * kx, e[1] * ky, e[2] * kx, e[3] * ky) for e in eyes]
                    mask = face_mask(box, region, max(1, round(feather / 2)) if feather > 0 else 0, EYE_MASK_GROW, in_crop)
                    eye_boxes += [(x1 + e[0], y1 + e[1], x1 + e[2], y1 + e[3]) for e in in_crop]
                    entry["eyes"] = len(eyes)
                else:
                    mask = face_mask(box, region, feather, grow)
                latent = {"samples": vae.encode(crop[:, :, :, :3])}
                lm = F.interpolate(mask[None, None], size=latent["samples"].shape[-2:], mode="bilinear", align_corners=False)
                latent["noise_mask"] = lm.clamp(0.0, 1.0)
                face_seed = (int(seed) + n) % SEED_RANGE
                done = nodes.common_ksampler(model, face_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent,
                                             denoise=denoise)[0]
                redrawn = decode_fitting(vae, done["samples"])[0]
                if redrawn.ndim == 5:
                    redrawn = redrawn.reshape(-1, *redrawn.shape[-3:])
                redrawn = scale(redrawn[:1, :, :, :3].float().cpu(), cw, ch)
                m = mask[None, :, :, None]
                out[:, y1:y2, x1:x2, :] = redrawn * m + out[:, y1:y2, x1:x2, :] * (1.0 - m)
                total[y1:y2, x1:x2] = torch.maximum(total[y1:y2, x1:x2], mask)
                kept.add(i)
                entry.update(sampled=[sw, sh], seed=face_seed)
                faces.append(entry)
                n += 1
                n_image += 1
            if image.shape[-1] == 4:
                out = torch.cat([out, image[b:b + 1, :, :, 3:].float().cpu()], dim=-1)
            images.append(out)
            masks.append(total[None])
            shown = list(boxes) + eye_boxes
            previews.append(draw_boxes(img[0], shown, kept | set(range(len(boxes), len(shown))))[None])
            report.append({"image": b, "found": len(boxes), "redrawn": len(kept), "read": read, "faces": faces, "answer": answer[:300]})

        found, redrawn = sum(r["found"] for r in report), sum(r["redrawn"] for r in report)
        noun = "hand" if target == "hands" else "face"
        done = f"{redrawn} redrawn" if target != "eyes" else f"eyes redrawn in {redrawn}"
        text = (f"HaDeS MOSS Face Detailer | target {target} | {found} {noun}{'s' if found != 1 else ''} found, {done} | denoise {denoise:.2f} | "
                f"{steps} steps | CFG {cfg:g} | {sampler_name} / {scheduler} | crop x{crop_k:g} at {crop_size} | feather {feather} | seed {seed}")
        extra = {}
        if turbo is not None:
            text += f" | turbo {turbo['lora_name']} x {turbo['strength']:g}"
            extra.update(turbo=turbo["lora_name"], turbo_strength=turbo["strength"], turbo_sig=file_sig("loras", turbo["lora_name"]))
        if flow_shift is not None:
            extra["flow_shift"] = flow_shift
            text += f" | shift {flow_shift:g}"
        unreadable = [r["image"] for r in report if r["read"] == "unreadable"]
        if unreadable:
            text += f" | answer not understood for image {', '.join(str(i) for i in unreadable)} (left as it is)"
        eye_unreadable = sum(1 for r in report for f in r["faces"] if f.get("eye_read") == "unreadable")
        if eye_unreadable:
            text += f" | eye answer not understood for {eye_unreadable} face{'s' if eye_unreadable != 1 else ''} (left as it is)"
            extra["eye_unreadable"] = eye_unreadable
        for r in report:
            for f in r["faces"]:
                what = f"eyes ({f['eyes']}) of the face" if "eyes" in f else noun
                text += f"\n  image {r['image']}: {what} {f['box']}" + (f" skipped ({f['skipped']})" if "skipped" in f else f" redrawn at {f['sampled'][0]}x{f['sampled'][1]}, seed {f['seed']}")
        info = format_info(text, "face_detailer", target=target, found=found, redrawn=redrawn, denoise=float(denoise), steps=int(steps), cfg=float(cfg),
                           sampler=sampler_name, scheduler=scheduler, crop_factor=float(crop_factor), crop_size=int(crop_size),
                           feather=int(feather), max_faces=int(max_faces), seed=int(seed), unreadable=len(unreadable), images=report, **extra)
        return (torch.cat(images, dim=0), torch.cat(masks, dim=0), torch.cat(previews, dim=0), info)


NODE_CLASS_MAPPINGS = {"HaDeSMossFaceDetailer": HaDeSMossFaceDetailer}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossFaceDetailer": "MOSS Face Detailer"}
