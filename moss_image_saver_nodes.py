"""MOSS Image Saver: a PNG with the generation settings written as A1111 "parameters" (the text Civitai and most image
browsers read), taken from Suite Telemetry's json output, plus ComfyUI's own prompt / workflow chunks."""
import hashlib
import json
import os
import re
import time

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
from comfy.cli_args import args

from .moss_common import file_sig, format_info, parse_info_meta, save_png

# sha256 per file, kept while the file is unchanged (same size and modification time) for this ComfyUI session
_HASHES = {}


def file_sha256(path):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def read_metas(text):
    """The HADES_META entries of Suite Telemetry's json output, or of one info output connected directly."""
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        return [m for m in data["nodes"] if isinstance(m, dict) and "node" in m]
    meta = parse_info_meta(text)
    if meta is not None:
        return [meta]
    raise ValueError("HaDeS MOSS Image Saver: connect Suite Telemetry's json output (or the info output of a HaDeS MOSS node) to metadata.")


def first(metas, node):
    return next((m for m in metas if m.get("node") == node), None)


def stem(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


def sampled_model(metas):
    """(kind, folder, file) of the model the first KSampler sampled with: the file its model input was walked up to ("model"),
    or a merge made in the workflow ("merge", None, "a + b"); else the first MOSS Loader's file (workflows saved before the
    KSampler recorded it, or a model it could not trace); None when nothing names it."""
    ks = first(metas, "ksampler") or {}
    files = ks.get("model_files") or []
    if len(files) == 1:
        return ("model", files[0].get("folder", "diffusion_models"), files[0]["file"])
    if len(files) > 1:
        return ("merge", None, " + ".join(stem(f["file"]) for f in files))
    loader = first(metas, "loader")
    if loader and loader.get("model_file"):
        return ("model", "diffusion_models", loader["model_file"])
    return None


def resources(metas):
    """[(kind, folder, file name, strength)] the image was made with: the diffusion model the KSampler sampled with (see
    sampled_model) and every LoRA (Multi-LoRA rows, LoRA Block Weight, the turbo input of the KSampler and of the Face Detailer),
    each LoRA file once."""
    out = []
    model = sampled_model(metas)
    if model:
        out.append((*model, None))
    seen = set()
    for m in metas:
        rows = []
        if m.get("node") == "multi_lora":
            rows = [(r["name"], r.get("strength", 1.0)) for r in m.get("loras", [])]
        elif m.get("node") == "lora_block_weight" and m.get("applied_weights", 1):
            rows = [(m["lora"], m.get("strength_model", 1.0))]
        elif m.get("node") == "ksampler" and m.get("turbo"):
            rows = [(m["turbo"], m.get("turbo_strength", 1.0))]
        elif m.get("node") == "face_detailer" and m.get("turbo") and m.get("redrawn") != 0:
            # a turbo used on the faces only (audit 1.0.5 #7); a pass that redrew no face made no pixel with it (audit 1.0.6 M2)
            rows = [(m["turbo"], m.get("turbo_strength", 1.0))]
        for name, strength in rows:
            if name not in seen:  # one LoRA in two stages (a turbo on the generation and on an upscale pass) is one resource
                seen.add(name)
                out.append(("lora", "loras", name, strength))
    return out


def later_face_passes(stage, full):
    """The Face Detailer entries of the full metadata that the selected stage does not already hold: they ran after the stage and
    changed the saved pixels, so the A1111 line and the resources name them too (audit 1.0.6 M2)."""
    held = [json.dumps(m, sort_keys=True) for m in stage if m.get("node") == "face_detailer"]
    out = []
    for m in full:
        if m.get("node") != "face_detailer":
            continue
        key = json.dumps(m, sort_keys=True)
        if key in held:
            held.remove(key)
        else:
            out.append(m)
    return out


CONFLICT = "conflict"


def recorded_sigs(metas):
    """{(folder, file): [size, mtime_ns]} as the nodes recorded them when they loaded or sampled with each file, or CONFLICT when two
    nodes recorded different signatures for the same file (it was replaced between them): the result no longer depends on the
    order of the metadata, and a contradiction is never resolved in favour of the file on disk (audit 0.9.9 A2)."""
    seen = {}
    for m in metas:
        node = m.get("node")
        found = []
        if node == "loader" and m.get("model_sig"):
            found.append((("diffusion_models", m.get("model_file")), m["model_sig"]))
        elif node == "face_detailer" and m.get("turbo_sig"):
            found.append((("loras", m.get("turbo")), m["turbo_sig"]))
        elif node == "ksampler":
            for f in m.get("model_files") or []:
                if isinstance(f, dict) and f.get("sig"):
                    found.append(((f.get("folder", "diffusion_models"), f.get("file")), f["sig"]))
            if m.get("turbo_sig"):
                found.append((("loras", m.get("turbo")), m["turbo_sig"]))
        elif node == "multi_lora":
            for r in m.get("loras") or []:
                if isinstance(r, dict) and r.get("sig"):
                    found.append((("loras", r.get("name")), r["sig"]))
        elif node == "lora_block_weight" and m.get("lora_sig"):
            found.append((("loras", m.get("lora")), m["lora_sig"]))
        for key, sig in found:
            seen.setdefault(key, []).append(list(sig))
    return {key: (sigs[0] if all(s == sigs[0] for s in sigs) else CONFLICT) for key, sigs in seen.items()}


def a1111_parameters(metas, positive=None, negative=None, with_hashes=True):
    """(parameters text, notes): prompt, 'Negative prompt:' and one settings line, as A1111 writes them."""
    notes = []
    enh = first(metas, "prompt_enhancer")
    positive = positive if positive is not None else (enh or {}).get("prompt", "")
    negative = negative if negative is not None else (enh or {}).get("negative", "")
    if not positive:
        notes.append("no prompt text: connect a Prompt Enhancer's info to Telemetry, or a string to positive")
    ks, latent, loader = first(metas, "ksampler"), first(metas, "latent"), first(metas, "loader")
    if ks is None:
        notes.append("no MOSS KSampler info: the sampling settings are missing")
    fields = []
    if ks:
        fields += [("Steps", ks["steps"]), ("Sampler", ks["sampler"]), ("Schedule type", ks["scheduler"]), ("CFG scale", f"{ks['cfg']:g}"),
                   ("Seed", ks["seed"]), ("Size", f"{ks['width']}x{ks['height']}")]
    elif latent:
        fields += [("Seed", latent.get("seed", 0)), ("Size", f"{latent['width']}x{latent['height']}")]

    hashes, lora_hashes = {}, []
    sigs = recorded_sigs(metas)
    for kind, folder, name, strength in resources(metas):
        if kind == "merge":  # no single file: named after its sources, no model hash for Civitai to link
            fields.append(("Model", f"merge: {name}"))
            notes.append(f"the model is a merge made in the workflow ({name}): no model hash")
            continue
        path = folder_paths.get_full_path(folder, name)
        short = file_sha256(path)[:10] if (with_hashes and path) else None
        recorded = sigs.get((folder, name))
        if short and recorded == CONFLICT:
            # two nodes saw two different files under this name: the image's file cannot be told, so no hash names it
            notes.append(f"{name} was recorded as two different files by the nodes (replaced during the run): hash not written")
            short = None
        elif short and recorded and recorded != file_sig(folder, name):
            # the file on disk changed after the pipeline loaded it: its hash would name another revision (audit 0.9.6 F08)
            notes.append(f"{name} changed on disk after it was loaded: hash not written")
            short = None
        if path is None:
            notes.append(f"{name} not found under models/{folder}: no hash")
        if kind == "model":
            if short:
                fields.append(("Model hash", short))
                hashes["model"] = short
            fields.append(("Model", stem(name)))
        else:
            if short:
                lora_hashes.append(f"{stem(name)}: {short}")
                hashes[f"lora:{stem(name)}"] = short
    if ks and ks.get("denoise", 1.0) < 1.0:
        fields.append(("Denoising strength", f"{ks['denoise']:g}"))
        # two schedules can share denoise and shift: the mode, the first sigma and the steps run tell them apart (audit 1.0.4 B5)
        sched = [ks.get("denoise_mode", "core")]
        if ks.get("start_sigma") is not None:
            sched.append(f"start sigma {ks['start_sigma']:g}")
        if ks.get("steps_run") is not None:
            sched.append(f"{ks['steps_run']} steps run")
        fields.append(("Denoise schedule", '"' + ", ".join(sched) + '"'))
    elif ks and ks.get("steps_run") is not None:  # e.g. beta merged repeated sigmas: fewer steps ran than asked for
        fields.append(("Steps run", ks["steps_run"]))
    if ks:
        fields.append(("Shift", f"{ks['flow_shift']:g}"))
    for fd in [m for m in metas if m.get("node") == "face_detailer"]:
        # the faces were sampled again after the KSampler: a reader of this line alone would not know (audit 1.0.5 #7)
        parts = [f"denoise {fd.get('denoise', 0):g}", f"{fd.get('steps')} steps", f"CFG {fd.get('cfg', 0):g}",
                 f"{fd.get('redrawn', 0)} of {fd.get('found', 0)} {'hands' if fd.get('target') == 'hands' else 'faces'}"]
        if fd.get("target") == "eyes":  # 1.0.7: target eyes redraws only the eyes of those faces
            parts[3] = f"eyes of {fd.get('redrawn', 0)} of {fd.get('found', 0)} faces"
        if fd.get("turbo"):
            parts.append(f"turbo {stem(fd['turbo'])} x {fd.get('turbo_strength', 1.0):g}")
        fields.append(("Face detailer", '"' + ", ".join(parts) + '"'))
    if loader:
        fields += [("VAE", stem(loader["vae"])), ("Text encoder", stem(loader["text_encoder"]))]
    if lora_hashes:
        fields.append(("Lora hashes", '"' + ", ".join(lora_hashes) + '"'))
    if hashes:
        fields.append(("Hashes", json.dumps(hashes, separators=(", ", ": "))))
    fields.append(("Version", "ComfyUI, HaDeS MOSS Suite"))

    lines = [positive.strip()]
    if negative and negative.strip():
        lines.append(f"Negative prompt: {negative.strip()}")
    lines.append(", ".join(f"{k}: {v}" for k, v in fields))
    return "\n".join(lines), notes


DATE_TOKEN = re.compile(r"%date:([^%]*)%")
DATE_PART = re.compile(r"yyyy|yyy|yy|dd?|MM?|[hH][hH]?|mm?|ss?")


def format_date(fmt, now=None):
    """The ComfyUI frontend's %date:...% format: yyyy / yy, MM / M, dd / d, hh / h (24 h), mm / m, ss / s; HH / H also mean hours.
    The frontend expands it only for the core save nodes, so the Saver does it here."""
    t = now or time.localtime()
    parts = {"M": t.tm_mon, "d": t.tm_mday, "h": t.tm_hour, "H": t.tm_hour, "m": t.tm_min, "s": t.tm_sec}

    def one(m):
        tok = m.group(0)
        if tok == "yyyy":
            return f"{t.tm_year:04d}"
        if tok == "yy":
            return f"{t.tm_year % 100:02d}"
        if tok == "yyy":
            return tok
        return str(parts[tok[0]]).zfill(len(tok))
    return DATE_PART.sub(one, fmt)


def expand_tokens(prefix, metas, now=None):
    """%seed%, %model%, %steps%, %cfg%, %sampler%, %width%, %height% from the metadata and %date:FORMAT% (as in the core Save Image)."""
    ks = first(metas, "ksampler") or {}
    model = sampled_model(metas)
    model_name = ("merge" if model[0] == "merge" else stem(model[2])) if model else ""
    values = {"seed": ks.get("seed", ""), "model": model_name, "steps": ks.get("steps", ""),
              "cfg": f"{ks['cfg']:g}" if "cfg" in ks else "", "sampler": ks.get("sampler", ""), "width": ks.get("width", ""), "height": ks.get("height", "")}
    out = DATE_TOKEN.sub(lambda m: re.sub(r'[\\/:*?"<>|]+', "_", format_date(m.group(1), now)), prefix)
    for k, v in values.items():
        out = out.replace(f"%{k}%", re.sub(r'[\\/:*?"<>|]+', "_", str(v)))
    return out


class HaDeSMossImageSaver:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "MOSS/%model%_%seed%",
                                               "tooltip": "Subfolder and name in ComfyUI/output. %seed%, %model%, %steps%, %cfg%, %sampler%, %width%, "
                                                          "%height% come from the metadata; %date:yyyy-MM-dd_hh-mm-ss% as in the core Save Image (yyyy yy MM dd hh mm ss)."}),
                "hashes": ("BOOLEAN", {"default": True, "tooltip": "SHA256 of the model and LoRA files (the first 10 characters, AutoV2) in Model hash, "
                                                                   "Lora hashes and Hashes, which Civitai uses to link the resources. The first save with a "
                                                                   "model reads the whole file once (seconds for 10 GB); later saves reuse it while the "
                                                                   "file is unchanged. Nothing is looked up online."}),
                "embed_workflow": ("BOOLEAN", {"default": True, "tooltip": "Also write ComfyUI's prompt and workflow, as the core Save Image does, "
                                                                           "so the image loads back into ComfyUI."}),
            },
            "optional": {
                "metadata": ("STRING", {"forceInput": True, "tooltip": "Suite Telemetry's json output (it gathers the Loader, Latent, KSampler, "
                                                                        "Multi-LoRA and Prompt Enhancer infos), or one info output connected directly. "
                                                                        "Without it the images are still saved, with the workflow and only the prompt "
                                                                        "texts given here as parameters."}),
                "primary_stage_metadata": ("STRING", {"forceInput": True, "tooltip": "Optional: json from a second Suite Telemetry connected only to the "
                                                                                      "stage this image represents. Its one KSampler and relevant Loader, "
                                                                                      "LoRA and prompt infos supply A1111 parameters and filename tokens; "
                                                                                      "metadata still records the complete pipeline."}),
                "positive": ("STRING", {"forceInput": True, "tooltip": "Prompt text when no Prompt Enhancer is in the pipeline (e.g. CLIPTextEncode's text)."}),
                "negative": ("STRING", {"forceInput": True, "tooltip": "Negative prompt text when no Prompt Enhancer is in the pipeline."}),
                "write_metadata": ("BOOLEAN", {"default": True, "tooltip": "On: the A1111 parameters (prompt, settings, model and LoRA names "
                                                                           "and hashes) and the Suite's metadata go into the PNG. Off: none of "
                                                                           "them; only the workflow if embed_workflow is on. Turn both off for "
                                                                           "an image with no generation data."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("parameters", "info")
    OUTPUT_TOOLTIPS = ("The A1111 parameters text written into the images.", "The files saved and what was written into them, for Suite Telemetry.")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/MOSS Pipeline"
    DESCRIPTION = ("Saves PNG images with the generation settings as A1111 parameters (prompt, negative prompt, steps, sampler, CFG, seed, "
                   "size, model and LoRAs with their hashes), read from Suite Telemetry, and ComfyUI's workflow.")

    def save(self, images, filename_prefix, hashes, embed_workflow, metadata=None, positive=None, negative=None, prompt=None,
             extra_pnginfo=None, primary_stage_metadata=None, write_metadata=True):
        metas = read_metas(metadata) if metadata else []
        primary = read_metas(primary_stage_metadata) if primary_stage_metadata else None
        # nothing is written to the PNG: no file is hashed and the stage checks do not stop the save (audit 0.9.9 M9); the
        # parameters output still carries the settings, without hashes
        writing = not args.disable_metadata and bool(write_metadata)
        if not writing:
            hashes = False
        if primary is not None and writing:
            for node in ("ksampler", "loader", "prompt_enhancer"):
                count = sum(m.get("node") == node for m in primary)
                if (node == "ksampler" and count != 1) or (node != "ksampler" and count > 1):
                    raise ValueError(f"HaDeS MOSS Image Saver: primary_stage_metadata needs exactly one KSampler and at most one "
                                     f"Loader and Prompt Enhancer (found {count} {node} entries).")
        selected = primary if primary is not None else metas
        parameters, notes = a1111_parameters(selected + (later_face_passes(primary, metas) if primary is not None else []),
                                             positive, negative, hashes)
        if primary is not None and sampled_model(primary) is None:
            notes.append("primary stage names no model (no MOSS Loader info, and the KSampler could not trace a loader): model and model hash are missing")
        if not metadata and primary is None:
            notes.insert(0, "metadata not connected: saved without sampling settings (connect Suite Telemetry's json for them)")
        if primary is None:
            stages = {n: sum(m.get("node") == n for m in metas) for n in ("ksampler", "loader")}
            if stages["ksampler"] > 1 or stages["loader"] > 1:
                # the first KSampler / Loader give steps, seed and model while the LoRA hashes come from every stage
                notes.insert(0, f"{stages['ksampler']} KSamplers / {stages['loader']} Loaders in metadata: A1111 parameters and filename "
                                "tokens take the first of each, LoRA hashes take every stage; connect primary_stage_metadata to pick one stage")
        prefix = expand_tokens(filename_prefix, selected)
        out_dir = folder_paths.get_output_directory()
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, out_dir, images[0].shape[1], images[0].shape[0])
        results = []
        for batch_number, image in enumerate(images):
            img = Image.fromarray(np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8))
            info = PngInfo()
            if not args.disable_metadata and write_metadata:  # audit 0.9.6 F06: its own switch, apart from the workflow
                info.add_text("parameters", parameters)
                info.add_text("hades_moss", json.dumps(metas if metadata else selected, ensure_ascii=False))
                if primary is not None:
                    info.add_text("hades_moss_primary_stage", json.dumps(primary, ensure_ascii=False))
            if embed_workflow and not args.disable_metadata:
                if prompt is not None:
                    info.add_text("prompt", json.dumps(prompt))
                for k, v in (extra_pnginfo or {}).items():
                    info.add_text(k, json.dumps(v))
            stem_name = filename.replace('%batch_num%', str(batch_number))
            file, counter = save_png(full_folder, lambda c: f"{stem_name}_{c:05}_.png", counter, img, info)
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
            counter += 1
        files = [f"{r['subfolder']}/{r['filename']}" if r["subfolder"] else r["filename"] for r in results]
        info = format_info(f"HaDeS MOSS Image Saver | {len(files)} image(s) | {files[0] if files else ''}"
                           + "".join(f"\nnote: {n}" for n in notes), "image_saver", files=files,
                           metadata=bool(metadata), primary_stage=primary is not None, hashes=bool(hashes),
                           embed_workflow=bool(embed_workflow) and not args.disable_metadata,
                           metadata_written=not args.disable_metadata and bool(write_metadata), notes=notes)
        if notes:
            parameters_note = "\n".join(f"note: {n}" for n in notes)
            return {"ui": {"images": results, "text": [parameters_note]}, "result": (parameters, info)}
        return {"ui": {"images": results}, "result": (parameters, info)}


NODE_CLASS_MAPPINGS = {"HaDeSMossImageSaver": HaDeSMossImageSaver}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossImageSaver": "MOSS Image Saver"}
