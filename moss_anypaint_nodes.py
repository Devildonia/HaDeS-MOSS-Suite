"""MOSS AnyPaint: inpaint, outpaint and mixed edits in one node, with the MOSS AnyPaint LoRA (Hugging Face yijunwang2/moss-anypaint,
Apache-2.0; the user downloads it).

How the LoRA works: the whole canvas (the source placed on it, the part to redraw filled with the median colour of what is kept)
is shrunk to at most 384 px and given to the model as a reference image at t = 0, each of its tokens placed over the matching
spot of the image being drawn; the kept part is held by ComfyUI's noise mask, one latent pixel (16 x 16 px) at a time.

Ported from the moss-anypaint ComfyUI nodes (github.com/alexw5702-afk/moss-anypaint, MIT, Copyright (c) 2026 RealRebelAI; see
licenses/moss-anypaint-MIT.txt): the same canvas, reference, placement and mask, so the same image for the same inputs
(tools/RESULTS.md, "MOSS AnyPaint"). Changed: one node instead of three; the reference's placement is an object patch of this
node's model copy (the shared model is never changed in place); the Suite's turbo input; an info output.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.conds
import comfy.ldm.flux.math
import comfy.model_management
import comfy.utils
import folder_paths
import node_helpers
import nodes

from .moss_common import decode_fitting, file_sig, format_info
from .moss_detailer_nodes import blur, crop_region, sample_size, scale
from .moss_lora_nodes import apply_lora
from .moss_sampler_nodes import with_shift

ALIGN = 16             # MOSS-Image latent pixel: 16 x 16 image pixels
REFERENCE_EDGE = 384   # the LoRA card's reference size
SEAM = 32              # the LoRA card's redraw band where an outpaint meets the source
SEED_RANGE = 1 << 64


def align_up(value):
    return max(ALIGN, int(math.ceil(value / ALIGN) * ALIGN))


def resize_mask(mask, height, width):
    while mask.ndim > 3:
        mask = mask[:, 0]
    if mask.ndim == 2:
        mask = mask[None]
    return F.interpolate(mask[:, None].float(), (height, width), mode="nearest")[:, 0]


def to_uint8(image):
    return image.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8).numpy()[..., :3]


def from_uint8(values, device):
    return torch.from_numpy(np.array(values, dtype=np.uint8, copy=True)).to(device=device, dtype=torch.float32).div_(255.0)


def shrink_reference(values, max_edge):
    """The reference at most max_edge on its long side, both sides multiples of 16 (Lanczos, as in the original nodes)."""
    image = Image.fromarray(values)
    k = min(1.0, max_edge / max(image.size))
    w = max(ALIGN, int(round(image.width * k)) // ALIGN * ALIGN)
    h = max(ALIGN, int(round(image.height * k)) // ALIGN * ALIGN)
    return np.asarray(image.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)


def dilate(mask, radius):
    if radius <= 0:
        return mask
    return F.max_pool2d(mask[:, None], radius * 2 + 1, stride=1, padding=radius)[:, 0]


def prepare_canvas(source, mask, left, top, right, bottom, reference_edge, seam):
    """(reference, canvas, generated, keep): the source on a canvas grown by the padding (rounded up to 16 on the right / bottom),
    the rest filled with the source's median colour; generated = mask over the source + all the padding; keep excludes it and a
    seam-wide band of the source along the padding."""
    source = source[..., :3].detach().float().clamp(0, 1)
    batch, sh, sw, _ = source.shape
    cw, ch = align_up(sw + left + right), align_up(sh + top + bottom)
    m = (resize_mask(mask.to(source.device), sh, sw) > 0.5).float() if mask is not None else torch.zeros(batch, sh, sw, device=source.device)
    if m.shape[0] == 1 and batch > 1:
        m = m.expand(batch, -1, -1)
    if m.shape[0] != batch:
        raise ValueError(f"MOSS AnyPaint: the mask has {m.shape[0]} images for {batch} source images; give one mask or one per image")
    canvases, references, generated = [], [], []
    for b in range(batch):
        pixels = to_uint8(source[b])
        median = np.median(pixels.reshape(-1, 3), axis=0).round().astype(np.uint8)
        canvas = np.empty((ch, cw, 3), dtype=np.uint8)
        canvas[:] = median
        canvas[top:top + sh, left:left + sw] = pixels
        gen = torch.ones((ch, cw), dtype=torch.float32, device=source.device)
        gen[top:top + sh, left:left + sw] = m[b]
        # the strip that rounds the canvas up to 16 px is not something to draw by itself (audit ed91888 M15)
        if max(left, top, right, bottom) == 0 and not bool(m[b].any()):
            raise ValueError("MOSS AnyPaint: nothing to redraw: the mask has no white pixels and there is no padding")
        g = gen.detach().cpu().numpy() > 0.5
        reference = canvas.copy()
        kept = reference[~g]
        reference[g] = np.median(kept, axis=0).round().astype(np.uint8) if len(kept) else median
        canvases.append(from_uint8(canvas, source.device))
        references.append(from_uint8(shrink_reference(reference, reference_edge), source.device))
        generated.append(gen)
    generated = torch.stack(generated)
    outside = torch.ones_like(generated)
    outside[:, top:top + sh, left:left + sw] = 0
    keep = 1.0 - torch.maximum(generated, dilate(outside, seam)).clamp(0, 1)
    return torch.stack(references), torch.stack(canvases), generated, keep


def latent_noise_mask(keep, height, width):
    """1 = redraw, per latent pixel: one is kept only when all of it is kept (each latent pixel packs 2 x 2 sites of 8 px)."""
    k = resize_mask(keep, height * 2, width * 2)
    kept = -F.max_pool2d(-k[:, None], 2, stride=2)
    return (kept <= 0.5).float()


def encode_reference(vae, image):
    samples = image.movedim(-1, 1)
    h, w = samples.shape[-2:]
    if (align_up(h), align_up(w)) != (h, w):
        samples = F.interpolate(samples, (align_up(h), align_up(w)), mode="bilinear", align_corners=False)
    return vae.encode(samples.movedim(1, -1)[..., :3])


def reference_pe(dit, shapes, target_hw, text_len, device):
    """Rope for the reference tokens: reference i on r = i + 1, f = the text length (where the image sits), and each token at the
    centre of the canvas area it covers, in the image's own coordinates (the core puts a reference on its own grid)."""
    ht, wt = target_hw
    ids = []
    for i, (hs, ws) in enumerate(shapes):
        y, x = torch.meshgrid(torch.arange(hs, device=device), torch.arange(ws, device=device), indexing="ij")
        r = torch.zeros((1, hs * ws, 4), device=device, dtype=torch.float32)
        r[..., 0] = i + 1
        r[..., 1] = text_len
        r[..., 2] = (y.flatten().float() + .5) * ht / hs - .5 - (ht - 1) / 2
        r[..., 3] = (x.flatten().float() + .5) * wt / ws - .5 - (wt - 1) / 2
        ids.append(r)
    ids = torch.cat(ids, dim=1)
    pe = torch.cat([comfy.ldm.flux.math.rope(ids[..., a], d, 10000) for a, d in enumerate(dit.rope_axes_dim)], dim=-3)
    return pe.unsqueeze(1).transpose(1, 2).contiguous()


def anypaint_model(model):
    """A copy of the model whose conditioning turns an AnyPaint reference into keys and values placed over the canvas. Only this
    copy is patched (object patches, undone when another model is used)."""
    m = model.clone()
    base = m.model
    dit = m.get_model_object("diffusion_model")
    original_conds = base.extra_conds
    original_rope = type(dit).rope.__get__(dit)
    state = {}

    def rope(h, w, text_len, device, transformer_options={}, ref_shapes=(), f_offset=0):
        if h == 0 and w == 0 and text_len == 0 and "pe" in state:  # preprocess_refs asks for the references alone
            return state["pe"]
        return original_rope(h, w, text_len, device, transformer_options, ref_shapes, f_offset)

    def extra_conds(**kwargs):
        refs = kwargs.get("anypaint_reference")
        out = original_conds(**{k: v for k, v in kwargs.items() if k != "anypaint_reference"})
        if refs is None:
            return out
        device, dtype = kwargs["device"], base.get_dtype_inference()
        refs = [base.process_latent_in(r).to(device=device, dtype=dtype) for r in refs]
        text_len = kwargs["cross_attn"].shape[1]
        state["pe"] = reference_pe(dit, [r.shape[-2:] for r in refs], kwargs["noise"].shape[-2:], text_len, device)
        try:
            kv = dit.preprocess_refs(refs, {})
        finally:
            state.pop("pe", None)
        out["ref_kv"] = comfy.conds.CONDConstant(kv)
        # f_offset 0: the text from f = 0, the image and the references at f = text length, as the original nodes place them
        out["ref_latents_method"] = comfy.conds.CONDConstant("index_timestep_zero_text_start")
        return out

    m.add_object_patch("extra_conds", extra_conds)
    m.add_object_patch("diffusion_model.rope", rope)
    return m


def default_lora():
    names = folder_paths.get_filename_list("loras")
    return next((n for n in names if "anypaint" in n.lower()), names[0] if names else "")


class HaDeSMossAnyPaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The picture to change. It is not resized: the result has its size plus the padding."}),
                "model": ("MODEL", {"tooltip": "MOSS-Image Base (the LoRA card: not SFT)."}),
                "vae": ("VAE",),
                "positive": ("CONDITIONING", {"tooltip": "Describe the whole finished picture, not only the change (the LoRA card's "
                                                         "advice): e.g. 'a sunlit kitchen with a bowl of lemons on the island'. In crop "
                                                         "mode, describe only what is in the crop."}),
                "negative": ("CONDITIONING", {"tooltip": "Unused at CFG 1 (the LoRA card's setting)."}),
                "anypaint_lora": (folder_paths.get_filename_list("loras"), {"default": default_lora(),
                    "tooltip": "moss_anypaint_rank32.safetensors from Hugging Face yijunwang2/moss-anypaint (149 MB, Apache-2.0)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100,
                                  "tooltip": "8 with a turbo LoRA (the LoRA card). With the turbo input connected, the turbo node's steps are used."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "1 with a turbo LoRA (the LoRA card). With the turbo input connected, the turbo node's CFG is used."}),
                "left": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16, "tooltip": "Outpaint: pixels added on the left."}),
                "top": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16, "tooltip": "Outpaint: pixels added on top."}),
                "right": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16, "tooltip": "Outpaint: pixels added on the right "
                                                                                              "(the canvas is rounded up to 16 here)."}),
                "bottom": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16, "tooltip": "Outpaint: pixels added at the bottom "
                                                                                               "(the canvas is rounded up to 16 here)."}),
                "lora_strength": ("FLOAT", {"advanced": True, "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                            "tooltip": "1.0, the LoRA card's setting."}),
                "reference_size": ("INT", {"advanced": True, "default": REFERENCE_EDGE, "min": 128, "max": 768, "step": 16,
                                           "tooltip": "Long side of the reference the model sees; 384 is the LoRA card's setting."}),
                "seam": ("INT", {"advanced": True, "default": SEAM, "min": 0, "max": 256,
                                 "tooltip": "Outpaint: pixels of the source redrawn along the new area so they join; 32 is the LoRA card's "
                                            "setting. A mask inside the image has no seam band."}),
            },
            "optional": {
                "crop_size": ("INT", {"advanced": True, "default": 0, "min": 0, "max": 2048, "step": 16,
                                      "tooltip": "0 = off. Needs a mask and no padding (else the whole canvas is painted, info says so). For a small mask on a large picture: the area round the mask is cut out, painted with its long "
                                                 "side at this size (a larger area at its own size) and pasted back with a soft edge; the rest stays "
                                                 "exactly as it was. Then describe only what is in the crop in the prompt. 1024 on twelve 2048 / 3072 px "
                                                 "pictures: 21 of 24 objects drawn against 10 of 24 on the whole canvas, about 10 s against 45 s "
                                                 "(tools/RESULTS.md)."}),
                "crop_factor": ("FLOAT", {"advanced": True, "default": 3.0, "min": 1.1, "max": 8.0, "step": 0.1,
                                          "tooltip": "With crop_size on: how much around the mask is cut out (the mask's box times this). 3 and 4 drew as well; "
                                                     "2 left a visible ring round the painted part (tools/RESULTS.md)."}),
                "feather": ("INT", {"advanced": True, "default": 16, "min": 0, "max": 128,
                                    "tooltip": "With crop_size on: soft edge, in pixels of the picture, where the painted part meets the original. 16 is the only "
                                                "value measured."}),
                "mask": ("MASK", {"tooltip": "White (above 0.5) is redrawn, black is kept: the mask of Load Image (right click > Open in "
                                             "MaskEditor) or any mask node. Not needed for a pure outpaint."}),
                "turbo": ("MOSS_TURBO", {"tooltip": "The 8-step LoRA, applied as in the MOSS KSampler (its steps, CFG, sampler and "
                                                    "scheduler). The LoRA card uses lodestones' Base 8-steps DMD2."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "info")
    OUTPUT_TOOLTIPS = ("The finished picture, the size of the source plus the padding.",
                       "What was drawn: the mask and the padding (1 = drawn).",
                       "Canvas, reference and sampling settings.")
    FUNCTION = "paint"
    CATEGORY = "HaDeS/MOSS/2 Fix and Guide"
    DESCRIPTION = ("Inpaint, outpaint and both at once with the MOSS AnyPaint LoRA (yijunwang2): white in the mask is redrawn, the "
                   "padding is new canvas, the rest is kept. Ported from the moss-anypaint nodes (alexw5702-afk, MIT): same image, "
                   "one node.")

    def paint(self, image, model, vae, positive, negative, anypaint_lora, seed, steps, cfg, left, top, right, bottom,
              lora_strength=1.0, reference_size=REFERENCE_EDGE, seam=SEAM, crop_size=0, crop_factor=3.0, feather=16, mask=None, turbo=None):
        if min(left, top, right, bottom) < 0:
            raise ValueError("MOSS AnyPaint: the padding cannot be negative")
        sampler_name, scheduler = "euler", "simple"
        model = apply_lora(model, anypaint_lora, lora_strength)
        if turbo is not None and turbo["strength"] != 0.0 and turbo.get("enabled", True):
            model = apply_lora(model, turbo["lora_name"], turbo["strength"])
            steps, cfg, sampler_name, scheduler = turbo["steps"], turbo["cfg"], turbo["sampler_name"], turbo["scheduler"]
            if turbo.get("shift"):
                model = with_shift(model, float(turbo["shift"]))
        else:
            turbo = None
        model = anypaint_model(model)
        shift = float(model.get_model_object("model_sampling").shift)
        sh, sw = int(image.shape[1]), int(image.shape[2])
        crops, tiles = [], None
        if crop_size > 0 and mask is not None and max(left, top, right, bottom) == 0:
            m_full = (resize_mask(mask.cpu(), sh, sw) > 0.5).float()  # the crops are built on the CPU (audit ed91888 A4)
            if m_full.shape[0] not in (1, image.shape[0]):  # as prepare_canvas (audit ed91888 M18)
                raise ValueError(f"MOSS AnyPaint: the mask has {m_full.shape[0]} images for {image.shape[0]} source images; give one mask or one per image")
            outs, gens = [], []
            for b in range(image.shape[0]):
                mb = m_full[min(b, m_full.shape[0] - 1)]
                img = image[b:b + 1, :, :, :3].float().cpu()
                ys, xs = torch.nonzero(mb, as_tuple=True)
                if len(ys) == 0:
                    raise ValueError("MOSS AnyPaint: nothing to redraw: the mask has no white pixels and there is no padding")
                box = (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
                x1, y1, x2, y2 = crop_region(box, sw, sh, crop_factor)
                cw, ch = x2 - x1, y2 - y1
                # a crop already larger than crop_size is painted at its own size (never shrunk): still only that part changes
                tw, th = sample_size(cw, ch, max(crop_size, cw, ch))
                piece = scale(img[:, y1:y2, x1:x2], tw, th)
                pm = F.interpolate(mb[None, None, y1:y2, x1:x2], (th, tw), mode="bilinear", align_corners=False)[0]
                o, _, reference, t = self.run(model, vae, positive, negative, piece, pm, 0, 0, 0, 0, reference_size, seam,
                                              seed + b, steps, cfg, sampler_name, scheduler)
                o = scale(o[:1].float().cpu(), cw, ch)
                region = mb[y1:y2, x1:x2]
                soft = blur(dilate(region[None], feather)[0], feather) if feather > 0 else region
                soft = torch.maximum(soft, region)[None, :, :, None]
                o_full = img.clone()
                o_full[:, y1:y2, x1:x2] = o * soft + img[:, y1:y2, x1:x2] * (1.0 - soft)
                o = o_full
                g = torch.zeros(1, sh, sw)
                g[0, y1:y2, x1:x2] = soft[0, :, :, 0]
                crops.append({"image": b, "crop": [x1, y1, x2, y2], "sampled": [tw, th]})
                tiles = tiles or t
                outs.append(o[:1, :, :, :3].float().cpu())
                gens.append(g.float().cpu())
            out, generated = torch.cat(outs), torch.cat(gens)
            H, W = sh, sw
        else:
            out, generated, reference, tiles = self.run(model, vae, positive, negative, image, mask, left, top, right, bottom,
                                                        reference_size, seam, seed, steps, cfg, sampler_name, scheduler)
            H, W = int(out.shape[1]), int(out.shape[2])
        drawn = float(generated.mean()) * 100.0
        text = (f"HaDeS MOSS AnyPaint | {sw}x{sh} -> {W}x{H} (padding l{left} t{top} r{right} b{bottom}) | drawn {drawn:.1f} % of the canvas "
                f"| reference {reference.shape[2]}x{reference.shape[1]} | seam {seam} | {steps} steps | CFG {cfg:g} | shift {shift:g} "
                f"| {sampler_name} / {scheduler} "
                f"| seed {seed} | LoRA {anypaint_lora} x {lora_strength:g}")
        extra = {}
        if turbo is not None:
            text += f" | turbo {turbo['lora_name']} x {turbo['strength']:g}"
            extra.update(turbo=turbo["lora_name"], turbo_strength=turbo["strength"], turbo_sig=file_sig("loras", turbo["lora_name"]))
        for c in crops:
            text += f"\n  image {c['image']}: crop {c['crop']} painted at {c['sampled'][0]}x{c['sampled'][1]}"
        if crops:
            extra.update(crop_size=int(crop_size), crop_factor=float(crop_factor), feather=int(feather), crops=crops)
        if crop_size > 0 and not crops:
            why = "padding is set" if max(left, top, right, bottom) > 0 else "no mask is connected"
            text += f"\nnote: crop_size {crop_size} not used ({why}): the whole canvas was painted"
            extra.update(crop_ignored=why)
        if tiles:
            text += f" | {tiles}"
        info = format_info(text, "anypaint", source=[sw, sh], canvas=[W, H], padding=[left, top, right, bottom], drawn_pct=round(drawn, 2),
                           reference=[int(reference.shape[2]), int(reference.shape[1])], seam=int(seam), steps=int(steps), cfg=float(cfg), flow_shift=shift,
                           sampler=sampler_name, scheduler=scheduler, seed=int(seed), lora=anypaint_lora, lora_strength=float(lora_strength),
                           lora_sig=file_sig("loras", anypaint_lora), **extra)
        return (out[..., :3].float().cpu(), generated.float().cpu(), info)

    @staticmethod
    def run(model, vae, positive, negative, image, mask, left, top, right, bottom, reference_size, seam, seed, steps, cfg, sampler_name,
            scheduler):
        """(image, generated, reference, tiles note): one AnyPaint pass on the whole canvas."""
        reference, canvas, generated, keep = prepare_canvas(image, mask, left, top, right, bottom, reference_size, seam)
        comfy.model_management.throw_exception_if_processing_interrupted()
        ref_latent = encode_reference(vae, reference)
        positive = node_helpers.conditioning_set_values(positive, {"anypaint_reference": [ref_latent]})
        known = vae.encode(canvas[..., :3])
        if known.ndim == 5 and known.shape[2] != 1:
            raise ValueError("MOSS AnyPaint: still images only")
        latent = {"samples": known, "noise_mask": latent_noise_mask(keep, known.shape[-2], known.shape[-1])}
        done = nodes.common_ksampler(model, int(seed) % SEED_RANGE, steps, cfg, sampler_name, scheduler, positive, negative, latent,
                                     denoise=1.0)[0]
        out, tiles = decode_fitting(vae, done["samples"])
        if out.ndim == 5:
            out = out.reshape(-1, *out.shape[-3:])
        return out[..., :3].float().cpu(), generated, reference, tiles


NODE_CLASS_MAPPINGS = {"HaDeSMossAnyPaint": HaDeSMossAnyPaint}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossAnyPaint": "MOSS AnyPaint"}
