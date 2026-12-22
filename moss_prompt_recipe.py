"""Recipes of the prompt libraries: the settings an image was made with, kept next to its prompt by MOSS Prompt Save and given back
by MOSS Prompt Library as numbers to wire into the MOSS Latent and the MOSS KSampler.

"recipe": {"seed", "width", "height", "steps", "cfg", "sampler_name", "scheduler", "denoise", "flow_shift",   (outputs of the Library)
           "files": [{"type", "file", "strength", "hash", ...}], "text_encoder", "vae", "notes": [...]}       (to read, set by hand)
"""
import math
import os

import comfy.samplers

from .moss_common import file_sig, full_path, parse_info_meta
from .moss_image_saver_nodes import CONFLICT, file_sha256, first, graph_metas, recorded_sigs, resources, sampler_meta

# field: (type, lowest, highest, value given for an entry without it). The defaults are the MOSS KSampler's and MOSS Latent's own.
NUMBERS = {"seed": (int, 0, 0xFFFFFFFFFFFFFFFF, 0), "width": (int, 16, 16384, 1024), "height": (int, 16, 16384, 1024),
           "steps": (int, 1, 10000, 25), "cfg": (float, 0.0, 100.0, 2.5), "denoise": (float, 0.0, 1.0, 1.0),
           "flow_shift": (float, 0.0, 100.0, 0.0)}
CHOICES = {"sampler_name": (lambda: comfy.samplers.KSampler.SAMPLERS, "er_sde"),
           "scheduler": (lambda: comfy.samplers.KSampler.SCHEDULERS, "simple")}
OUTPUTS = ("seed", "width", "height", "steps", "cfg", "sampler_name", "scheduler", "denoise", "flow_shift")


def listed(recipe, key):
    """recipe[key] when it is a list, else an empty one: a library can be written by hand."""
    v = recipe.get(key)
    return v if isinstance(v, list) else []


def number(key, value):
    """The value as this field's type, or ValueError. Integers keep all 64 bits (a seed can be past what a float holds)."""
    kind, low, high, _ = NUMBERS[key]
    try:
        if isinstance(value, bool):
            raise ValueError
        if kind is int:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            v = int(value)
        else:
            v = float(value)
            if not math.isfinite(v):
                raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} is not a{'n integer' if kind is int else ' number'}: {str(value)[:40]!r}") from None
    if not low <= v <= high:
        raise ValueError(f"{key} must be between {low} and {high}, not {v}")
    return v


def check_recipe(raw):
    """A recipe edited in the browser, its settings as the right types (ValueError names the wrong one); empty settings are left out,
    the other fields kept. None for no recipe."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("the recipe is not a list of settings")
    for key in ("files", "notes"):
        if raw.get(key) is not None and not isinstance(raw[key], list):
            raise ValueError(f"the recipe's {key} is not a list")
    out = {k: v for k, v in raw.items() if k not in OUTPUTS}
    for key in OUTPUTS:
        v = raw.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if key in NUMBERS:
            out[key] = number(key, v)
        elif isinstance(v, str):
            out[key] = v.strip()
        else:
            raise ValueError(f"{key} is not a name")
    return out or None


def recipe_values(recipe):
    """(the values of OUTPUTS, notes): what the entry says, the default where it says nothing or something unusable."""
    recipe = recipe if isinstance(recipe, dict) else {}
    values, notes = [], []
    for key in OUTPUTS:
        v = recipe.get(key)
        default = NUMBERS[key][3] if key in NUMBERS else CHOICES[key][1]
        if v is not None and key in NUMBERS:
            try:
                v = number(key, v)
            except ValueError as e:
                notes.append(f"{e}; {default} used")
                v = None
        elif v is not None and v not in CHOICES[key][0]():
            notes.append(f"{key} '{v}' is not in this ComfyUI; {default} used")
            v = None
        values.append(default if v is None else v)
    return tuple(values), notes


def file_line(f):
    name = os.path.splitext(str(f.get("file", "")).replace("\\", "/").rsplit("/", 1)[-1])[0]
    strength = f.get("strength")
    return (f"{f.get('type', 'file')} {name}" + (f" x {strength:g}" if isinstance(strength, (int, float)) and not isinstance(strength, bool) else "")
            + (" (strengths per layer group)" if f.get("groups") else "") + (f" [{f['hash']}]" if f.get("hash") else ""))


def recipe_text(recipe):
    """The recipe in words, for the info outputs."""
    if not isinstance(recipe, dict):
        return "no recipe with this prompt: seed 0 and the MOSS KSampler's and MOSS Latent's default settings"
    v = dict(zip(OUTPUTS, recipe_values(recipe)[0]))
    lines = [f"recipe: seed {v['seed']} | {v['width']}x{v['height']} | {v['steps']} steps | CFG {v['cfg']:g} | {v['sampler_name']} / "
             f"{v['scheduler']} | denoise {v['denoise']:g} | shift {v['flow_shift']:g}"]
    files = [f for f in listed(recipe, "files") if isinstance(f, dict)]
    if files:
        lines.append("made with (load these yourself): " + ", ".join(file_line(f) for f in files))
    lines += [f"note: {n}" for n in listed(recipe, "notes") if isinstance(n, str)]
    return "\n".join(lines)


def build_recipe(info, graph, node_id, input_name="recipe_info"):
    """(recipe or None, metas): the settings of the sampler whose info is linked, and the models and LoRAs upstream of it, read as
    MOSS Image Saver reads them. None when no MOSS KSampler or MOSS AnyPaint is found."""
    direct = parse_info_meta(info) or {}
    metas, primary = graph_metas(graph, node_id, input_name)
    if not metas and direct:
        metas = [direct]
    stage = primary or metas
    ks = direct if direct.get("node") == "ksampler" else sampler_meta(stage)
    if ks is None:
        return None, metas
    recipe = {"seed": ks["seed"], "width": ks["width"], "height": ks["height"], "steps": ks["steps"], "cfg": ks["cfg"],
              "sampler_name": ks["sampler"], "scheduler": ks["scheduler"], "denoise": ks.get("denoise", 1.0), "flow_shift": ks["flow_shift"]}
    sigs = recorded_sigs(stage)
    turbo = ks.get("turbo") or (first(stage, "anypaint") or {}).get("turbo")
    groups = {r.get("name"): r["groups"] for m in stage if m.get("node") == "multi_lora" for r in m.get("loras") or [] if r.get("groups")}
    groups.update({m["lora"]: m["weights"] for m in stage if m.get("node") == "lora_block_weight" and m.get("lora") and m.get("weights")})
    files = []
    for kind, folder, name, strength in resources(stage):
        f = {"type": "turbo" if name == turbo else kind, "file": name}
        if strength is not None:
            f["strength"] = strength
        if name in groups:
            f["groups"] = groups[name]
        path = full_path(folder, name) if folder else None
        seen = sigs.get((folder, name))
        # the hash of the file that made the image, not of another one put there under its name since (as MOSS Image Saver)
        if path and seen != CONFLICT and (not seen or seen == file_sig(folder, name)):
            f["hash"] = file_sha256(path)[:10]
        files.append(f)
    if files:
        recipe["files"] = files
    loader = first(stage, "loader") or {}
    for key in ("text_encoder", "vae"):
        if loader.get(key):
            recipe[key] = loader[key]
    enh, latent = first(stage, "prompt_enhancer") or {}, first(stage, "latent") or {}
    notes = []
    if ks.get("denoise", 1.0) < 1.0:
        notes.append(f"denoise {ks['denoise']:g}: it starts from another image or latent, which is not in the recipe")
        if ks.get("denoise_mode") == "exact":
            notes.append("denoise_mode exact")
    if first(stage, "anypaint") and direct.get("node") != "ksampler" and first(stage, "ksampler") is None:
        notes.append("made with MOSS AnyPaint: its picture, mask and reference are not in the recipe")
    if enh.get("edit_format", "off") not in ("off", None, ""):
        notes.append("an image edit: the reference image is not in the recipe")
    if first(stage, "control"):
        notes.append("made with MOSS Control: its color / depth map is not in the recipe")
    if ks.get("slg", "off") != "off":
        notes.append(f"slg {ks['slg']} on the MOSS KSampler")
    if latent.get("batch", 1) > 1:
        notes.append(f"made in a batch of {latent['batch']}: set the same batch_size to get all its images")
    if any(m.get("node") == "face_detailer" for m in metas):
        notes.append("the image went through MOSS Face Detailer afterwards: that pass is not in the recipe")
    if sum(m.get("node") == "ksampler" for m in metas) > 1:
        notes.append("made in several sampling stages: the recipe is the last one's" if primary or direct.get("node") == "ksampler"
                     else "several sampling stages: the recipe is the first one's")
    if notes:
        recipe["notes"] = notes
    return recipe, metas
