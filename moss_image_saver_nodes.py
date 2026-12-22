"""MOSS Image Saver: a PNG with the generation settings written as A1111 "parameters" (the text Civitai and most image
browsers read), taken from the HaDeS nodes upstream of the images (or from Suite Telemetry's json output when it is connected),
plus ComfyUI's own prompt / workflow chunks."""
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

from .moss_common import file_sig, format_info, full_path, parse_info_meta, recorded_info, save_png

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


# nodes whose info is not part of the image's pipeline (reports about it), and the sampling nodes a stage stops at
_NOT_PIPELINE = {"telemetry", "image_saver"}
_SAMPLERS = {"ksampler", "compare_sampler", "draft_preview", "face_detailer"}


def _linked(node):
    """The source node ids of a node's linked inputs, in input order."""
    return [str(v[0]) for v in (node.get("inputs") or {}).values() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int))]


def _expand(meta):
    """A Compare Sampler's info and the node infos of every model it sampled, as Suite Telemetry reads them."""
    out = [meta]
    if meta.get("node") == "compare_sampler" and isinstance(meta.get("branches"), dict):
        for branch in meta["branches"].values():
            if isinstance(branch, list):
                out += [m for m in branch if isinstance(m, dict) and isinstance(m.get("node"), str)]
    return out


def graph_metas(prompt, node_id, input_name="images"):
    """(metas, primary) read from the info registry by walking the workflow up from this node's `images` input, as if every
    HaDeS node upstream were connected to Suite Telemetry: the infos come upstream first (a node after the nodes feeding it).
    primary is the stage that made the image when the pipeline has more than one KSampler: the KSampler nearest to the image
    and the nodes feeding it, without crossing another sampling node (the first stage of an upscale is not part of the second);
    None with one KSampler, or when that stage is not one KSampler with at most one Loader and Prompt Enhancer."""
    prompt = prompt or {}
    node = prompt.get(str(node_id)) or {}
    start = (node.get("inputs") or {}).get(input_name)
    if not (isinstance(start, list) and len(start) == 2):
        return [], None
    memo, meta_of = {}, {}

    def meta(nid):
        if nid not in meta_of:
            m = recorded_info(prompt, nid, memo) if nid in prompt else None
            meta_of[nid] = m if (m and m.get("node") not in _NOT_PIPELINE) else None
        return meta_of[nid]

    order, seen = [], set()

    def visit(nid, stop_at_samplers=False, root=None):
        stack = [(nid, False)]
        while stack:
            cur, done = stack.pop()
            if done:
                order.append(cur)
                continue
            if cur in seen or cur not in prompt:
                continue
            seen.add(cur)
            m = meta(cur)
            if stop_at_samplers and cur != root and m and m.get("node") in _SAMPLERS:
                continue  # another sampling stage: neither it nor what feeds only it
            stack.append((cur, True))
            for src in reversed(_linked(prompt[cur])):
                stack.append((src, False))

    visit(str(start[0]))
    metas = []
    for nid in order:
        if meta(nid):
            metas += [m for m in _expand(meta(nid)) if m.get("node") not in _NOT_PIPELINE]

    def nearest(first_id, kind):
        """(node, tied) for the node of this kind nearest to first_id, breadth first up the workflow, level by level: tied is True
        when another one is just as near (a switch or a composite fed by two branches: which one made the pixels is decided at run
        time, so it is not guessed from the input order, audit 38b8f4f A2)."""
        level, looked = [first_id], set()
        while level:
            found, nxt = [], []
            for cur in level:
                if cur in looked or cur not in prompt:
                    continue
                looked.add(cur)
                if (meta(cur) or {}).get("node") == kind:
                    found.append(cur)
                else:
                    nxt += _linked(prompt[cur])
            if found:
                return found[0], len(found) > 1
            level = nxt
        return None, False

    # the KSampler that made the image, and the Prompt Enhancer on its positive input: with two Enhancers (one drafting a
    # layout, one encoding the prompt) the A1111 prompt is the one that was sampled, so it goes first
    near, tied = nearest(str(start[0]), "ksampler")
    if tied:
        near = None  # two candidate stages: the A1111 settings stay the first KSampler's, with the note asking for the stage
    positive = (prompt.get(near) or {}).get("inputs", {}).get("positive") if near else None
    enh, enh_tied = nearest(str(positive[0]), "prompt_enhancer") if isinstance(positive, list) and len(positive) == 2 else (None, False)
    if enh_tied:
        enh = None
    if enh is not None and meta(enh) in metas:
        chosen = meta(enh)
        rest = [m for m in metas if m is not chosen]
        at = next(i for i, m in enumerate(metas) if m.get("node") == "prompt_enhancer")  # where the first Enhancer was
        metas = rest[:at] + [chosen] + rest[at:]
    if sum(m.get("node") == "ksampler" for m in metas) < 2 or near is None:
        return metas, None
    order, seen = [], set()
    visit(near, stop_at_samplers=True, root=near)
    primary = [m for nid in order if meta(nid) for m in _expand(meta(nid))]
    primary = [m for m in primary if m.get("node") not in _NOT_PIPELINE and m.get("node") != "face_detailer"
               and (enh is None or m.get("node") != "prompt_enhancer" or m is meta(enh))]
    counts = {n: sum(m.get("node") == n for m in primary) for n in ("ksampler", "loader", "prompt_enhancer")}
    if counts["ksampler"] != 1 or counts["loader"] > 1 or counts["prompt_enhancer"] > 1:
        return metas, None
    return metas, primary


def first(metas, node):
    return next((m for m in metas if m.get("node") == node), None)


def sampler_meta(metas):
    """The first MOSS KSampler's info, else the first MOSS AnyPaint's (it samples by itself: steps, sampler, CFG and seed, its canvas
    as the size), else None."""
    ks = first(metas, "ksampler")
    if ks is not None:
        return ks
    ap = first(metas, "anypaint")
    if ap is None or "steps" not in ap:
        return None
    width, height = (ap.get("canvas") or [0, 0])[:2]
    return {"steps": ap["steps"], "sampler": ap.get("sampler", ""), "scheduler": ap.get("scheduler", ""), "cfg": ap.get("cfg", 1.0),
            "seed": ap.get("seed", 0), "width": width, "height": height,
            "flow_shift": ap.get("flow_shift", 5.0)}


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
        elif m.get("node") == "anypaint":  # the AnyPaint LoRA and its turbo
            rows = [(m["lora"], m.get("lora_strength", 1.0))] if m.get("lora") else []
            if m.get("turbo"):
                rows.append((m["turbo"], m.get("turbo_strength", 1.0)))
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
        elif node == "anypaint":
            if m.get("lora_sig"):
                found.append((("loras", m.get("lora")), m["lora_sig"]))
            if m.get("turbo_sig"):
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


def a1111_parameters(metas, positive=None, negative=None, with_hashes=True, lora_metas=None):
    """(parameters text, notes): prompt, 'Negative prompt:' and one settings line, as A1111 writes them. lora_metas (the whole
    pipeline, when metas is one stage of it) adds the LoRAs of the other stages to the LoRA hashes."""
    notes = []
    enh = first(metas, "prompt_enhancer")
    positive = positive if positive is not None else (enh or {}).get("prompt", "")
    negative = negative if negative is not None else (enh or {}).get("negative", "")
    if not positive:
        notes.append("no prompt text: connect a Prompt Enhancer's info to Telemetry, or a string to positive")
    ks, latent, loader = sampler_meta(metas), first(metas, "latent"), first(metas, "loader")
    if ks is None:
        notes.append("no MOSS KSampler or AnyPaint info: the sampling settings are missing")
    fields = []
    if ks:
        fields += [("Steps", ks["steps"]), ("Sampler", ks["sampler"]), ("Schedule type", ks["scheduler"]), ("CFG scale", f"{ks['cfg']:g}"),
                   ("Seed", ks["seed"]), ("Size", f"{ks['width']}x{ks['height']}")]
    elif latent:
        fields += [("Seed", latent.get("seed", 0)), ("Size", f"{latent['width']}x{latent['height']}")]

    hashes, lora_hashes = {}, []
    sigs = recorded_sigs(metas + (lora_metas or []))
    found = resources(metas)
    if lora_metas:  # the stage's model first, then every LoRA of the pipeline once (the stage's first)
        names = {r[2] for r in found}
        found += [r for r in resources(lora_metas) if r[0] == "lora" and r[2] not in names]
    # a LoRA in models/loras itself has only its file name to go by; one of the same name in a subfolder takes its path
    at_root = {stem(r[2]): r[2] for r in found if r[0] == "lora" and not os.path.dirname(str(r[2]).replace("\\", "/"))}
    for kind, folder, name, strength in found:
        if kind == "merge":  # no single file: named after its sources, no model hash for Civitai to link
            fields.append(("Model", f"merge: {name}"))
            notes.append(f"the model is a merge made in the workflow ({name}): no model hash")
            continue
        path = full_path(folder, name)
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
                key = stem(name)
                if hashes.get(f"lora:{key}", short) != short or at_root.get(key, name) != name:  # same file name in another subfolder (audit ed91888 M2)
                    key = os.path.splitext(str(name))[0].replace("\\", "/")
                lora_hashes.append(f"{key}: {short}")
                hashes[f"lora:{key}"] = short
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
    ks = sampler_meta(metas) or {}
    model = sampled_model(metas)
    model_name = ("merge" if model[0] == "merge" else stem(model[2])) if model else ""
    values = {"seed": ks.get("seed", ""), "model": model_name, "steps": ks.get("steps", ""),
              "cfg": f"{ks['cfg']:g}" if "cfg" in ks else "", "sampler": ks.get("sampler", ""), "width": ks.get("width", ""), "height": ks.get("height", "")}
    out = DATE_TOKEN.sub(lambda m: re.sub(r'[\\/:*?"<>|]+', "_", format_date(m.group(1), now)), prefix)
    for k, v in values.items():
        if k in ("width", "height") and v == "":
            continue  # folder_paths.get_save_image_path puts the image's own size there (audit ed91888 M3)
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
                "hashes": ("BOOLEAN", {"advanced": True, "default": True, "tooltip": "SHA256 of the model and LoRA files (AutoV2, first 10 characters), which Civitai uses to link the resources. "
                                                                   "The first save reads each file once (seconds for 10 GB), later saves reuse it. Nothing is looked up online."}),
                "embed_workflow": ("BOOLEAN", {"default": True, "tooltip": "Also write ComfyUI's prompt and workflow, as the core Save Image does, "
                                                                           "so the image loads back into ComfyUI."}),
            },
            "optional": {
                "metadata": ("STRING", {"forceInput": True, "tooltip": "Optional. Not connected: the Saver reads the HaDeS nodes that made the "
                                                                        "images (Loader, Prompt Enhancer, Latent, KSampler, LoRAs, Face Detailer). "
                                                                        "Connected (Suite Telemetry's json, or one info output): only what it carries."}),
                "primary_stage_metadata": ("STRING", {"forceInput": True, "tooltip": "Optional: json from a Suite Telemetry connected only to the stage "
                                                                                      "this image represents (one KSampler); it gives the A1111 parameters and "
                                                                                      "filename tokens. Not connected, with several KSamplers: the one nearest "
                                                                                      "to the images and the nodes feeding it."}),
                "positive": ("STRING", {"forceInput": True, "tooltip": "Prompt text when no Prompt Enhancer is in the pipeline (e.g. CLIPTextEncode's text)."}),
                "negative": ("STRING", {"forceInput": True, "tooltip": "Negative prompt text when no Prompt Enhancer is in the pipeline."}),
                "write_metadata": ("BOOLEAN", {"advanced": True, "default": True, "tooltip": "On: the A1111 parameters (prompt, settings, model and LoRA names "
                                                                           "and hashes) and the Suite's metadata go into the PNG. Off: none of "
                                                                           "them; only the workflow if embed_workflow is on. Turn both off for "
                                                                           "an image with no generation data."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("parameters", "info")
    OUTPUT_TOOLTIPS = ("The A1111 parameters text written into the images.", "The files saved and what was written into them, for Suite Telemetry.")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Saves PNG images with the generation settings as A1111 parameters (prompt, negative prompt, steps, sampler, CFG, seed, "
                   "size, model and LoRAs with their hashes), read from the HaDeS nodes that made them, and ComfyUI's workflow.")

    def save(self, images, filename_prefix, hashes, embed_workflow, metadata=None, positive=None, negative=None, prompt=None,
             extra_pnginfo=None, primary_stage_metadata=None, write_metadata=True, unique_id=None):
        metas = read_metas(metadata) if metadata else []
        primary = read_metas(primary_stage_metadata) if primary_stage_metadata else None
        # 1.0.7: nothing connected to metadata: the HaDeS nodes upstream of the images, as their infos were recorded when they ran
        from_graph = not metadata and prompt is not None and unique_id is not None
        auto_primary = False
        if from_graph:
            metas, found_primary = graph_metas(prompt, unique_id)
            if primary is None and found_primary is not None:
                primary, auto_primary = found_primary, True
            metadata = bool(metas)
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
                                             positive, negative, hashes, lora_metas=metas if auto_primary else None)
        if primary is not None and sampled_model(primary) is None:
            notes.append("primary stage names no model (no MOSS Loader info, and the KSampler could not trace a loader): model and model hash are missing")
        if not metadata and primary is None:
            notes.insert(0, "no HaDeS node info found upstream of the images and metadata not connected: saved without sampling settings")
        if auto_primary:
            notes.append(f"{sum(m.get('node') == 'ksampler' for m in metas)} KSamplers: the A1111 settings are the one nearest to the images, "
                         "the LoRA hashes every stage's")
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
                           metadata=bool(metadata), from_graph=from_graph, primary_stage=primary is not None, hashes=bool(hashes),
                           embed_workflow=bool(embed_workflow) and not args.disable_metadata,
                           metadata_written=not args.disable_metadata and bool(write_metadata), notes=notes)
        if notes:
            parameters_note = "\n".join(f"note: {n}" for n in notes)
            return {"ui": {"images": results, "text": [parameters_note]}, "result": (parameters, info)}
        return {"ui": {"images": results}, "result": (parameters, info)}


NODE_CLASS_MAPPINGS = {"HaDeSMossImageSaver": HaDeSMossImageSaver}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossImageSaver": "MOSS Image Saver"}
