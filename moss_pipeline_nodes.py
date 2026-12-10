import json
import math

import torch
import comfy.model_management
import nodes

from .moss_common import format_info

# width : height; the size follows from the megapixels, snapped to the 16 px latent grid
ASPECTS = {"1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "3:2": (3, 2), "2:3": (2, 3), "16:9": (16, 9), "9:16": (9, 16), "21:9": (21, 9), "9:21": (9, 21)}
LATENT_CHANNELS = 128  # FLUX.2 latent, 16x downscale (latent_formats.Flux2)


def snap16(v):
    return max(16, int(round(v / 16.0)) * 16)


class HaDeSMossLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (list(ASPECTS) + ["custom"], {"default": "1:1"}),
                "megapixels": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05,
                                         "tooltip": "Image area, 1.0 = 1024x1024. Measured on square images: 768 (0.56) to 2048 (4.0) all render clean at "
                                                    "the default shift 5.0, larger ones show more scene around the subject (tools/RESULTS.md). "
                                                    "Other aspect ratios are not measured."}),
                "custom_width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16,
                                         "tooltip": "Snapped to 16 px. Editing it sets aspect_ratio to custom; linked from another node, it is used whatever aspect_ratio says."}),
                "custom_height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16,
                                          "tooltip": "Snapped to 16 px. Editing it sets aspect_ratio to custom; linked from another node, it is used whatever aspect_ratio says."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": "fixed",
                                 "tooltip": "A seed to share: connect the seed output to the MOSS KSampler and the Prompt Enhancer so one value "
                                            "reproduces the whole image. Starts on fixed (the image changes only when you change it); it does not change the latent itself, which is empty."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Optional: checks that it is a 128-channel FLUX.2 VAE, the one MOSS-Image uses."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("LATENT", "INT", "INT", "STRING", "INT")
    RETURN_NAMES = ("latent", "width", "height", "info", "seed")
    FUNCTION = "generate"
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Empty MOSS-Image latent (128 channels, 16 px grid) from an aspect ratio and megapixels; width / height out for layout "
                   "prompts, and a seed to share between the samplers and the Prompt Enhancer.")

    def generate(self, aspect_ratio, megapixels, custom_width, custom_height, batch_size, seed=0, vae=None, prompt=None, unique_id=None):
        if vae is not None and getattr(vae, "latent_channels", LATENT_CHANNELS) != LATENT_CHANNELS:
            raise ValueError(f"HaDeS MOSS Latent: the VAE has {vae.latent_channels} latent channels; MOSS-Image needs the 128-channel "
                             f"FLUX.2 VAE (flux2-vae / flux2-vae_small).")
        # a width or height linked from another node (an image size, a layout canvas) means custom whatever the combo says
        inputs = ((prompt or {}).get(str(unique_id)) or {}).get("inputs", {})
        if aspect_ratio != "custom" and any(isinstance(inputs.get(k), list) for k in ("custom_width", "custom_height")):
            aspect_ratio = "custom"
        if aspect_ratio == "custom":
            w, h = snap16(custom_width), snap16(custom_height)
        else:
            aw, ah = ASPECTS[aspect_ratio]
            unit = math.sqrt(megapixels * 1024 * 1024 / (aw * ah))
            w, h = snap16(aw * unit), snap16(ah * unit)
        latent = torch.zeros([batch_size, LATENT_CHANNELS, h // 16, w // 16], device=comfy.model_management.intermediate_device())
        mp = w * h / (1024 * 1024)
        text = f"HaDeS MOSS Latent | {w}x{h} ({mp:.2f} MP, {aspect_ratio}) | batch {batch_size} | {(w // 16) * (h // 16)} image tokens | seed {seed}"
        if not 0.55 <= mp <= 4.05:
            text += "\nOutside the measured range (768x768 to 2048x2048)."
        return ({"samples": latent}, w, h, format_info(text, "latent", width=w, height=h, batch=batch_size, seed=int(seed)), int(seed))


# ==============================================================================
# LAYOUT COMPILER
# ==============================================================================
# The draft schema and its compilation follow OpenMOSS' skills/moss-image-prompt-enhancer (scripts/compile_prompt.py and
# references/layout.md, Apache-2.0): absolute top-left xyxy pixel boxes in, centered yxyx boxes out, width / height dropped.
_SUMMARY_FIELDS = {"caption", "meta", "canvas", "palette"}
_ITEM_FIELDS = {"label", "caption", "bbox", "text", "tags", "palette"}
_DRAFT_FIELDS = {"width", "height", "bbox_coord_space", "bbox_format", "summary", "items"}

EXAMPLE_DRAFT = json.dumps({
    "width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
    "summary": {"canvas": "single", "caption": "Minimalist concert poster on off-white paper, a red sun behind a black mountain silhouette, bold sans-serif type."},
    "items": [
        {"label": "object", "caption": "Large red sun behind a black mountain silhouette.", "bbox": [160, 64, 864, 544]},
        {"label": "text", "caption": "Huge bold black condensed title on two lines.", "text": "NORTHERN\nLIGHTS", "bbox": [192, 576, 832, 960]},
    ],
}, ensure_ascii=False, indent=2)


def _check(condition, message):
    if not condition:
        raise ValueError(f"HaDeS MOSS Layout: {message}")


MAX_SIDE = 4096  # the MOSS Latent's own limit: a draft cannot ask for a larger latent than the latent node gives (audit 38b8f4f A1)


def parse_draft(text):
    """The draft's JSON as the Layout Compiler and the Layout Editor both read it: duplicate keys refused, an object required."""
    def unique(pairs):
        keys = [k for k, _ in pairs]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        _check(not duplicates, f"duplicate JSON key {duplicates[0]!r}" if duplicates else "")
        return dict(pairs)
    try:
        data = json.loads(text, object_pairs_hook=unique)
    except json.JSONDecodeError as e:
        raise ValueError(f"HaDeS MOSS Layout: the draft is not valid JSON ({e}).") from e
    _check(isinstance(data, dict), "the draft must be a JSON object")
    return data


def canvas_side(v):
    """A width or height the latent can be made from: a positive multiple of 16 up to MAX_SIDE."""
    return type(v) is int and 0 < v <= MAX_SIDE and v % 16 == 0


def _fields(value, allowed, required, where):
    _check(isinstance(value, dict), f"{where} must be an object")
    _check(not value.keys() - allowed, f"{where}: unknown fields {sorted(value.keys() - allowed)}")
    _check(not required - value.keys(), f"{where}: missing fields {sorted(required - value.keys())}")


def _text(value, where, hint=""):
    _check(isinstance(value, str) and value.strip(), f"{where} must be nonempty text{hint}")


def _strings(value, where):
    _check(isinstance(value, list), f"{where} must be an array")
    for i, v in enumerate(value):
        _text(v, f"{where}[{i}]")


def centered_box(box, width, height, where):
    """[x1, y1, x2, y2] top-left pixels -> [y1, x1, y2, x2] around the canvas center; edges floored / ceiled outward."""
    _check(isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in box),
           f"{where} must be four numbers [x1, y1, x2, y2]")
    x1, y1, x2, y2 = box
    _check(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, f"{where} {box} must lie inside the {width}x{height} canvas with x1 < x2 and y1 < y2")
    return [math.floor(round(y1, 9)) - height // 2, math.floor(round(x1, 9)) - width // 2,
            math.ceil(round(y2, 9)) - height // 2, math.ceil(round(x2, 9)) - width // 2]


def compile_layout(draft):
    """Draft dict -> (model prompt, width, height, text items as (text, box width, box height)); a caption draft's canvas is its
    optional width / height (the Prompt Enhancer writes them), None without them."""
    if "caption" in draft:
        _fields(draft, {"caption", "width", "height"}, {"caption"}, "caption draft")
        _text(draft["caption"], "caption")
        width, height = draft.get("width"), draft.get("height")
        _check((width is None) == (height is None), "a caption draft gives both width and height, or neither")
        for name, v in (("width", width), ("height", height)):
            _check(v is None or canvas_side(v), f"{name} must be a positive multiple of 16 up to {MAX_SIDE}")
        return draft["caption"], width, height, []
    # optional `dropped`: items the Prompt Enhancer left out for lack of a box, kept for the Layout Editor; never compiled
    _fields(draft, _DRAFT_FIELDS | {"dropped"}, _DRAFT_FIELDS, "layout draft")
    if "dropped" in draft:
        _check(isinstance(draft["dropped"], list) and all(isinstance(v, dict) for v in draft["dropped"]), "dropped must be an array of objects")
    width, height = draft["width"], draft["height"]
    for name, v in (("width", width), ("height", height)):
        _check(canvas_side(v), f"{name} must be a positive multiple of 16 up to {MAX_SIDE}")
    _check(draft["bbox_coord_space"] == "abs", "bbox_coord_space must be \"abs\" (top-left pixels)")
    _check(draft["bbox_format"] == "xyxy", "bbox_format must be \"xyxy\"")
    summary = draft["summary"]
    _fields(summary, _SUMMARY_FIELDS, {"caption"}, "summary")
    _text(summary["caption"], "summary.caption")
    if "canvas" in summary:
        _check(summary["canvas"] in ("single", "multi_panel", "collage"), "summary.canvas must be single, multi_panel or collage")
    for key in ("meta", "palette"):
        if key in summary:
            _strings(summary[key], f"summary.{key}")
    _check(isinstance(draft["items"], list) and draft["items"], "items must be a nonempty array"
           + (" (the items are in dropped: place them in the Layout Editor first)" if draft.get("dropped") else ""))
    items, texts = [], []
    for i, item in enumerate(draft["items"]):
        where = f"items[{i}]"
        _fields(item, _ITEM_FIELDS, {"label", "caption", "bbox"}, where)
        _check(item["label"] in ("object", "character", "text"), f"{where}.label must be object, character or text")
        box = f" (box {i + 1} in the Layout Editor: select it and write its {{}}, or delete it)"
        _text(item["caption"], f"{where}.caption", box.format("caption"))
        _check(item["label"] != "text" or "text" in item, f"{where}: text items need the literal text" + box.format("text"))
        if "text" in item:
            _text(item["text"], f"{where}.text", box.format("text"))
        for key in ("tags", "palette"):
            if key in item:
                _strings(item[key], f"{where}.{key}")
        items.append({k: centered_box(v, width, height, f"{where}.bbox") if k == "bbox" else v for k, v in item.items()})
        if "text" in item:
            x1, y1, x2, y2 = item["bbox"]
            texts.append((item["text"], x2 - x1, y2 - y1))
    prompt = json.dumps({"summary": summary, "items": items, "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"},
                        ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return prompt, width, height, texts


class HaDeSMossLayoutCompiler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "draft": ("STRING", {"multiline": True, "default": EXAMPLE_DRAFT,
                                     "tooltip": "OpenMOSS layout draft (JSON): width / height (multiples of 16), boxes in top-left pixels (abs, xyxy), summary "
                                                "and items {label, caption, bbox, text}. Line breaks in text as \\n. A {\"caption\": ...} draft passes through as "
                                                "plain text."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            },
        }

    RETURN_TYPES = ("STRING", "LATENT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "latent", "width", "height", "info")
    FUNCTION = "compile"
    CATEGORY = "HaDeS/MOSS/2 Fix and Guide"
    DESCRIPTION = ("Compiles an OpenMOSS layout draft into the model-facing MOSS-Image prompt (centered yxyx boxes) and the empty latent of the "
                   "draft's own canvas, so prompt and image size cannot drift apart.")

    def compile(self, draft, batch_size):
        _check(type(batch_size) is int and 1 <= batch_size <= 64, "batch_size must be 1 to 64")
        data = parse_draft(draft)
        prompt, width, height, texts = compile_layout(data)
        multi = [(t, w, h) for t, w, h in texts if "\n" in t]
        if "caption" in data:
            # a caption draft without a size (written by hand, or by a Suite before 0.9.6) keeps the old 1024x1024
            width, height = (width, height) if width is not None else (1024, 1024)
            text = f"HaDeS MOSS Layout | caption draft, passed through as plain text | latent {width}x{height}"
        else:
            text = f"HaDeS MOSS Layout | {width}x{height} | {len(data['items'])} items, {len(texts)} with text | prompt {len(prompt)} chars"
            if data.get("dropped"):
                text += f"\n{len(data['dropped'])} dropped item(s) without a box not compiled (place them in the Layout Editor)"
            if multi:
                text += ("\nMulti-line text (check that the box fits the lines: a two-line title in an 832x192 box came out on one line in "
                         "3 of 6 seeds, in a 640x384 box on two lines in 6 of 6, tools/RESULTS.md):")
                text += "".join(f"\n  {t.count(chr(10)) + 1} lines in a {w:g}x{h:g} box: {t[:40]!r}" for t, w, h in multi)
        latent = torch.zeros([batch_size, LATENT_CHANNELS, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        n_items = len(data["items"]) if "items" in data else 0
        return (prompt, {"samples": latent}, width, height, format_info(text, "layout", width=width, height=height, items=n_items, text_items=len(texts),
                                                                                multiline=[[t.count("\n") + 1, w, h] for t, w, h in multi]))


class HaDeSMossLayoutEditor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "draft": ("STRING", {"multiline": True, "default": EXAMPLE_DRAFT,
                                     "tooltip": "The layout draft the canvas edits (the Layout Compiler's schema): move, resize, draw and delete boxes "
                                                "on the canvas, edit a box's label, caption and text in the rows below it."}),
            },
            "optional": {
                "draft_in": ("STRING", {"forceInput": True, "tooltip": "A draft to start from, e.g. the Prompt Enhancer's draft output. After a run "
                                                                        "the canvas offers it with an IMPORT button; it never replaces your edits by itself."}),
                "image": ("IMAGE", {"tooltip": "Optional background for placing the boxes (a reference or an earlier render), shown on the canvas "
                                               "at once from a Load Image node (even a muted one), otherwise after a run. Not sent to the model."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    # 1.0.7: prompt and latent (as the Layout Compiler makes them, batch 1) at the end, so saved workflows keep their links
    RETURN_TYPES = ("STRING", "INT", "INT", "STRING", "STRING", "LATENT")
    RETURN_NAMES = ("draft", "width", "height", "info", "prompt", "latent")
    OUTPUT_TOOLTIPS = ("The edited draft (JSON), for the Layout Compiler or the Text Check.", "The draft's canvas width.", "The draft's canvas height.",
                       "The boxes, for Suite Telemetry.", "The model-facing prompt, as the Layout Compiler writes it: into the Prompt Enhancer's idea "
                       "(as written).", "The empty latent of the draft's canvas (one image; the Layout Compiler makes batches).")
    FUNCTION = "edit"
    # an output node, so its DRAFT LAYOUT button can run only the nodes up to it (ComfyUI partial execution, like Run selected)
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/MOSS/2 Fix and Guide"
    DESCRIPTION = ("Visual editor for a layout draft: boxes on a canvas of the draft's size, colored by label (object, character, text), "
                   "with an optional background image. Its prompt and latent go straight to the Prompt Enhancer and the KSampler.")

    def edit(self, draft, draft_in=None, image=None, prompt=None, unique_id=None):
        # An unfinished draft (a box without its caption, broken JSON) does not stop the editor: it still sends draft_in, so DRAFT
        # LAYOUT can replace it, and says what is missing; the Layout Compiler refuses to generate from it with the same message.
        problem, data = None, None
        try:
            data = parse_draft(draft)  # the Compiler's own reading: duplicate keys and non-object JSON are problems here too (M4)
        except ValueError as e:
            problem = str(e).removeprefix("HaDeS MOSS Layout: ").rstrip(".")
        if data is not None and "items" not in data:
            problem, data = "the editor needs a layout draft (width, height, summary, items), not a caption draft", None
        width = height = None
        if data is not None:
            try:
                _, width, height, _ = compile_layout(data)  # same validation as the Layout Compiler
            except (ValueError, KeyError, TypeError) as e:
                problem = str(e).removeprefix("HaDeS MOSS Layout: ")
        if not (isinstance(width, int) and isinstance(height, int)):
            w, h = (data or {}).get("width"), (data or {}).get("height")
            width, height = (w, h) if canvas_side(w) and canvas_side(h) else (1024, 1024)
        items = data["items"] if data is not None and isinstance(data.get("items"), list) else []
        counts = {label: sum(1 for it in items if isinstance(it, dict) and it.get("label") == label) for label in ("object", "character", "text")}
        text = (f"HaDeS MOSS Layout Editor | {width}x{height} | {len(items)} boxes: "
                + ", ".join(f"{n} {label}" for label, n in counts.items() if n))
        n_dropped = len(data["dropped"]) if data is not None and isinstance(data.get("dropped"), list) else 0
        if n_dropped:
            text += f"\n{n_dropped} dropped item(s) not placed (no box, so not sent to the model): place them on the canvas or discard them"
        if problem:
            text += f"\nnot ready to generate: {problem}"
        ui = {"draft_in": [draft_in] if draft_in is not None else []}  # always sent, so an unplugged draft_in clears IMPORT
        if image is not None:
            ui["images"] = nodes.PreviewImage().save_images(image[:1], filename_prefix="hades_moss_layout_bg")["ui"]["images"]
        out = json.dumps(data, ensure_ascii=False, indent=2) if data is not None else draft
        used = {v[1] for node in (prompt or {}).values() for v in (node.get("inputs") or {}).values()
                if isinstance(v, list) and len(v) == 2 and str(v[0]) == str(unique_id)}
        if problem is None:
            compiled, latent = HaDeSMossLayoutCompiler().compile(out, 1)[:2]
        elif used & {4, 5}:  # the prompt or latent is wired on: generating from an unfinished draft stops here, as in the Compiler
            raise ValueError(f"HaDeS MOSS Layout Editor: not ready to generate: {problem}")
        else:  # nothing uses them: the editor still runs, so DRAFT LAYOUT can replace the draft; a token latent, never one sized
            compiled = ""  # from an invalid draft (audit 38b8f4f A1)
            latent = {"samples": torch.zeros([1, LATENT_CHANNELS, 1, 1], device=comfy.model_management.intermediate_device())}
        info = format_info(text, "layout_editor", width=width, height=height, items=len(items), dropped=n_dropped,
                           **({"problem": problem} if problem else {}))
        return {"ui": ui, "result": (out, width, height, info, compiled, latent)}


NODE_CLASS_MAPPINGS = {"HaDeSMossLatent": HaDeSMossLatent, "HaDeSMossLayoutCompiler": HaDeSMossLayoutCompiler,
                       "HaDeSMossLayoutEditor": HaDeSMossLayoutEditor}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossLatent": "MOSS Latent", "HaDeSMossLayoutCompiler": "MOSS Layout Compiler",
                              "HaDeSMossLayoutEditor": "MOSS Layout Editor"}
