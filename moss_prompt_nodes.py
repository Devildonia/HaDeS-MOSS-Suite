"""MOSS Prompt Save and MOSS Prompt Library: keep prompts in a file and load them again by number, by name or at random.

Libraries live in models/moss_prompts (a folder of this pack's own, also read from extra_model_paths.yaml under `moss_prompts`),
plus the Suite's read-only sample in prompt_library/:
- .json, written by MOSS Prompt Save: {"format": "hades_moss_prompts", "version": 1, "prompts": [{"name", "prompt", "negative",
  "recipe": {...}, ...}]}; the recipe (moss_prompt_recipe.py) is the seed, size and sampler settings of the image made with it.
  A plain JSON list of strings, or of objects with a "prompt" key, is read too.
- .txt, read only: one prompt per line, named by its first words; empty lines and lines starting with # are skipped.
Standard library only, nothing downloaded.
"""
import datetime
import json
import math
import os
import random
import re
import threading

import comfy.samplers
import folder_paths

from .moss_common import format_info, full_path, parse_info_meta, write_atomic
from .moss_prompt_recipe import OUTPUTS, build_recipe, listed, recipe_text, recipe_values

FOLDER = "moss_prompts"
if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))
# the Suite's own sample library, read only: listed after models/moss_prompts, where MOSS Prompt Save writes
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_library")
if SAMPLE_DIR not in folder_paths.get_folder_paths(FOLDER):
    folder_paths.add_model_folder_path(FOLDER, SAMPLE_DIR)

FORMAT = "hades_moss_prompts"
EXTENSIONS = (".json", ".txt")
NO_LIBRARY = "(no library yet: save a prompt with MOSS Prompt Save, then press R)"
SELECTS = ["index", "name", "random"]
IF_EXISTS = ["keep both", "replace"]
# MOSS Prompt Save (the execution thread) and the library editor (the server's) both read, change and write a library
WRITE_LOCK = threading.Lock()
NAME_RE = re.compile(r"[^\w\- ]+", re.UNICODE)


def library_names():
    try:
        found = folder_paths.get_filename_list(FOLDER)
    except OSError:  # a library folder deleted while ComfyUI runs: ComfyUI's cached list stats it and raises; list again
        folder_paths.filename_list_cache.pop(FOLDER, None)
        found = folder_paths.get_filename_list(FOLDER)
    names = sorted(n for n in found if n.lower().endswith(EXTENSIONS))
    return names or [NO_LIBRARY]


def library_path(name):
    """Full path of an existing library, or None."""
    if not isinstance(name, str) or not name.lower().endswith(EXTENSIONS):
        return None
    return full_path(FOLDER, name)


def clean_library_name(name):
    """A safe file name for a new library: letters, digits, spaces, - and _; no folders, no extension needed."""
    base = str(name or "").strip()
    if base.lower().endswith(".json"):
        base = base[:-5]
    base = NAME_RE.sub("", base).strip(" .")
    if not base:
        raise ValueError("MOSS Prompt Save: write a library name (letters, digits, spaces, - or _), e.g. my prompts")
    return base[:80] + ".json"


def save_folder():
    """The first moss_prompts folder that is not the Suite's sample folder (models/moss_prompts unless extra_model_paths.yaml says)."""
    paths = [os.path.abspath(p) for p in folder_paths.get_folder_paths(FOLDER)]
    own = [p for p in paths if os.path.normcase(p) != os.path.normcase(SAMPLE_DIR)]
    return own[0] if own else os.path.join(folder_paths.models_dir, FOLDER)


def read_json(text):
    """json.loads, with NaN and infinities as null: they are not JSON, and the browser could not open the library again."""
    def real(s):
        v = float(s)
        return v if math.isfinite(v) else None
    return json.loads(text, parse_constant=lambda _: None, parse_float=real)


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError as e:
        raise ValueError(f"{os.path.basename(path)} is not UTF-8 text: save it as UTF-8 in a text editor") from e


def is_sample(file_name):
    """Whether a library name is one of the Suite's samples: a file with that name in models/moss_prompts would hide it."""
    return os.path.isfile(os.path.join(SAMPLE_DIR, file_name))


def read_entries(path):
    """[{"name", "prompt", "negative", ...}] of a .json or .txt library."""
    text = read_text(path)
    if path.lower().endswith(".txt"):
        entries, taken = [], set()
        for ln in (x.strip() for x in text.splitlines()):
            if ln and not ln.startswith("#"):
                name = auto_name(ln, taken)  # the prompt's first words, as MOSS Prompt Save names them
                taken.add(name.lower())
                entries.append({"name": name, "prompt": ln, "negative": ""})
        return entries
    try:
        data = read_json(text) if text.strip() else {"prompts": []}
    except json.JSONDecodeError as e:
        raise ValueError(f"{os.path.basename(path)} is not valid JSON (line {e.lineno}): fix it in a text editor, or save to another library") from e
    items = data.get("prompts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{os.path.basename(path)}: no prompt list (expected {{\"prompts\": [...]}} or a JSON list)")
    entries = []
    for i, it in enumerate(items, 1):
        if isinstance(it, str):
            it = {"prompt": it}
        if not isinstance(it, dict) or not isinstance(it.get("prompt"), str) or not it["prompt"].strip():
            continue  # an entry without prompt text is skipped, not an error
        e = dict(it)
        e["name"] = str(e.get("name") or "").strip() or f"#{i}"
        e["negative"] = e.get("negative") if isinstance(e.get("negative"), str) else ""
        entries.append(e)
    return entries


def write_library(path, data):
    def write(tmp):
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    write_atomic(path, write)


def auto_name(prompt, taken):
    """The prompt's first words (up to 48 characters), made unique with ' (2)', ' (3)'..."""
    words = " ".join(prompt.split())
    base = words[:48].rsplit(" ", 1)[0] if len(words) > 48 else words
    base = base.strip(" ,.;:") or "prompt"
    return unique_name(base, taken)


def unique_name(base, taken):
    name, n = base, 2
    while name.lower() in taken:
        name, n = f"{base} ({n})", n + 1
    return name


def pick(entries, select, index, name):
    """(position 0-based, entry) chosen by number (wraps around), by name (case ignored) or at random with index as seed."""
    if select == "name":
        want = str(name or "").strip().lower()
        if not want:
            raise ValueError("MOSS Prompt Library: select is 'name' but the name is empty; write the entry's name (see the info output)")
        for i, e in enumerate(entries):
            if e["name"].strip().lower() == want:
                return i, e
        shown = ", ".join(e["name"] for e in entries[:12]) + (" ..." if len(entries) > 12 else "")
        raise ValueError(f"MOSS Prompt Library: no entry named '{name}'. Names: {shown}")
    if select == "random":
        i = random.Random(int(index)).randrange(len(entries))
        return i, entries[i]
    i = int(index) % len(entries)
    return i, entries[i]


def same_recipe(a, b):
    """Whether two recipes make the same image: the settings, the files and their strengths (hashes and notes aside)."""
    def key(recipe):
        if not isinstance(recipe, dict):
            return None
        files = [{k: v for k, v in f.items() if k != "hash"} for f in listed(recipe, "files") if isinstance(f, dict)]
        return json.dumps([recipe_values(recipe)[0], files, recipe.get("text_encoder"), recipe.get("vae")], sort_keys=True, default=str)
    return key(a) == key(b)


class HaDeSMossPromptSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip":
                    "The prompt to keep. Link the Prompt Enhancer's prompt output, or type it. Empty with prompt_info connected: the "
                    "Enhancer's prompt is taken from its info."}),
                "library": ("STRING", {"default": "my prompts", "tooltip":
                    "The library (file) to add it to, in models/moss_prompts as <name>.json; created if it does not exist."}),
                "name": ("STRING", {"default": "", "tooltip":
                    "The entry's name, to load it by name later. Empty: the prompt's first words."}),
                "if_name_exists": (IF_EXISTS, {"default": "keep both", "tooltip":
                    "keep both: the new entry gets ' (2)' after its name. replace: the entry with that name is overwritten."}),
            },
            "optional": {
                "negative": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional negative prompt kept with it."}),
                "prompt_info": ("STRING", {"forceInput": True, "tooltip":
                    "The Prompt Enhancer's info: its mode, style and seed are kept with the prompt (and the prompt itself when the "
                    "prompt box is empty)."}),
                "recipe_info": ("STRING", {"forceInput": True, "tooltip":
                    "The MOSS KSampler's info: the seed, size, steps, CFG, sampler, scheduler, denoise and shift are kept with the prompt "
                    "as its recipe, with the names and hashes of the model and LoRAs, for MOSS Prompt Library to give back. The prompt "
                    "and negative come from the Prompt Enhancer before it when the boxes are empty. Every image with other settings "
                    "is a new entry: bypass this node when you do not want to keep them."}),
            },
            # not named "prompt", as other nodes do: that is this node's own input
            "hidden": {"graph": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "info")
    OUTPUT_TOOLTIPS = ("The prompt, unchanged, to go on to the sampler's text encoder.", "What was saved and where.")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Adds a prompt to a prompt library, a .json file in models/moss_prompts, to load it again with MOSS Prompt Library. "
                   "With the MOSS KSampler's info on recipe_info it also keeps the seed and settings that made the image. "
                   "The same prompt, negative and recipe are not added twice.")

    def save(self, prompt, library, name, if_name_exists, negative="", prompt_info=None, recipe_info=None, graph=None, unique_id=None):
        meta = parse_info_meta(prompt_info) if prompt_info else None
        if meta is not None and meta.get("node") != "prompt_enhancer":
            meta = None
        recipe, missing = None, ""
        if recipe_info:
            recipe, metas = build_recipe(recipe_info, graph, unique_id)
            if meta is None:
                meta = next((m for m in metas if m.get("node") == "prompt_enhancer"), None)
            if recipe is None:
                missing = "no recipe kept: recipe_info leads to no MOSS KSampler or MOSS AnyPaint"
        prompt = prompt if isinstance(prompt, str) else ""
        if not prompt.strip() and meta and isinstance(meta.get("prompt"), str):
            prompt = meta["prompt"]
        if not prompt.strip():
            raise ValueError("MOSS Prompt Save: nothing to save; link a prompt (or the Prompt Enhancer's info) or type one"
                             + (f" ({missing})" if missing else ""))
        negative = negative or ""
        if not negative.strip() and meta and isinstance(meta.get("negative"), str):
            from .moss_enhancer_nodes import DEFAULT_NEGATIVE
            # the template's negative is the default anyway; a recipe keeps it, to give the same image in any text encoder node
            negative = "" if meta["negative"] == DEFAULT_NEGATIVE and recipe is None else meta["negative"]
        file_name = clean_library_name(library)
        folder = save_folder()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, file_name)
        with WRITE_LOCK:
            if is_sample(file_name) and not os.path.exists(path):
                raise ValueError(f"MOSS Prompt Save: {file_name} is the Suite's own sample; write another library name")
            if os.path.exists(path):
                try:
                    text = read_text(path)
                except ValueError as e:
                    raise ValueError(f"MOSS Prompt Save: {e}") from e
                try:
                    data = read_json(text) if text.strip() else {}
                except json.JSONDecodeError as e:
                    raise ValueError(f"MOSS Prompt Save: {file_name} is not valid JSON (line {e.lineno}); fix it or save to another library") from e
                if isinstance(data, list):  # a plain list written by hand: kept, wrapped in the library format
                    data = {"prompts": data}
                if not isinstance(data, dict) or not isinstance(data.get("prompts", []), list):
                    raise ValueError(f"MOSS Prompt Save: {file_name} is not a prompt library; save to another library name")
            else:
                data = {}
            items = data.setdefault("prompts", [])
            data["format"], data["version"] = FORMAT, 1
            key = (prompt.strip(), negative.strip())
            for it in items:
                it_prompt = it if isinstance(it, str) else (it.get("prompt") if isinstance(it, dict) else None)
                it_neg = (it.get("negative") or "") if isinstance(it, dict) else ""
                if isinstance(it_prompt, str) and (it_prompt.strip(), str(it_neg).strip()) == key \
                        and (recipe is None or same_recipe(it.get("recipe") if isinstance(it, dict) else None, recipe)):
                    existing = it.get("name") if isinstance(it, dict) else None
                    info = format_info(f"HaDeS MOSS Prompt Save | already in {file_name}" + (f" as '{existing}'" if existing else "")
                                       + " | nothing written" + (f"\nnote: {missing}" if missing else ""), "prompt_save", library=file_name, name=existing, saved=False, count=len(items))
                    return {"ui": {"text": [f"already in {file_name}"]}, "result": (prompt, info)}
            taken = {str(it.get("name", "")).lower() for it in items if isinstance(it, dict)}
            wanted = " ".join(str(name or "").split())
            replaced = False
            if wanted and if_name_exists == "replace" and wanted.lower() in taken:
                entry_name, replaced = wanted, True
            else:
                entry_name = unique_name(wanted, taken) if wanted else auto_name(prompt, taken)
            entry = {"name": entry_name, "prompt": prompt, "negative": negative,
                     "saved": datetime.datetime.now().isoformat(timespec="seconds")}
            if meta:
                entry["enhancer"] = {k: meta.get(k) for k in ("mode", "style", "seed") if meta.get(k) is not None}
            if recipe:
                entry["recipe"] = recipe
            if replaced:
                pos = next(i for i, it in enumerate(items) if isinstance(it, dict) and str(it.get("name", "")).lower() == wanted.lower())
                items[pos] = entry
            else:
                items.append(entry)
                pos = len(items) - 1
            write_library(path, data)
        info = format_info(f"HaDeS MOSS Prompt Save | {'replaced' if replaced else 'added'} '{entry_name}' as index {pos} of {file_name} "
                           f"({len(items)} prompts) | {path}" + (f"\n{recipe_text(recipe)}" if recipe else "")
                           + (f"\nnote: {missing}" if missing else ""), "prompt_save", library=file_name, name=entry_name, index=pos,
                           saved=True, replaced=replaced, count=len(items), recipe=bool(recipe))
        return {"ui": {"text": [f"{'replaced' if replaced else 'saved'} '{entry_name}' in {file_name}{' with its recipe' if recipe else ''}"
                                + (f"\n{missing}" if missing else "")]}, "result": (prompt, info)}


class HaDeSMossPromptLibrary:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "library": (library_names(), {"tooltip":
                    "A prompt library in models/moss_prompts: a .json written by MOSS Prompt Save, or a .txt with one prompt per line. "
                    "A file added while ComfyUI runs shows up after pressing R."}),
                "select": (SELECTS, {"default": "index", "tooltip":
                    "index: the entry at that number (0 is the first; past the end it starts again). name: the entry with that name. "
                    "random: one entry drawn with index as the seed."}),
                "index": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": "fixed", "tooltip":
                    "Starts on fixed: the same entry every run. Set it to increment to go through the library one prompt per run "
                    "(Run with a batch count of the library's size does them all)."}),
                "name": ("STRING", {"default": "", "tooltip": "select = name: the entry's name (case ignored)."}),
            },
        }

    # the recipe's outputs come after info: workflows saved before the recipes keep their links
    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "STRING", "INT", "INT", "INT", "INT", "FLOAT",
                    comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS, "FLOAT", "FLOAT")
    RETURN_NAMES = ("prompt", "negative", "name", "count", "info", *OUTPUTS)
    OUTPUT_TOOLTIPS = ("The prompt: link it to the Prompt Enhancer's idea (mode as written) or any text input.",
                       "Its negative prompt (empty if none was saved): link it to the Enhancer's negative.",
                       "The entry's name.", "How many prompts the library holds.",
                       "Which entry was loaded, its recipe (with the model and LoRAs to load), and the library's names.",
                       "The recipe's seed: link it to the MOSS KSampler. 0 for an entry without a recipe.",
                       "The recipe's width: link it to the MOSS Latent's custom_width. 1024 without a recipe.",
                       "The recipe's height: link it to the MOSS Latent's custom_height. 1024 without a recipe.",
                       "The recipe's steps (25 without one). A turbo linked to the KSampler uses its own.",
                       "The recipe's CFG (2.5 without one). A turbo linked to the KSampler uses its own.",
                       "The recipe's sampler (er_sde without one).", "The recipe's scheduler (simple without one).",
                       "The recipe's denoise (1.0 without one).", "The recipe's flow shift (0, the model's own, without one).")
    FUNCTION = "load"
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Loads one prompt from a prompt library in models/moss_prompts (written by MOSS Prompt Save, or a .txt with one "
                   "prompt per line), by number, by name or at random, with the seed and settings kept with it (its recipe). "
                   "OPEN shows the library, to read, choose and edit its prompts.")

    @classmethod
    def IS_CHANGED(cls, library=None, **kwargs):
        """The file's [size, mtime]: a prompt saved or edited since the last run is read again."""
        path = library_path(library)
        try:
            st = os.stat(path) if path else None
        except OSError:
            st = None
        return json.dumps([st.st_size, st.st_mtime_ns] if st else None)

    def load(self, library, select, index, name):
        path = library_path(library)
        if path is None:
            raise ValueError("MOSS Prompt Library: no library chosen. Save a prompt with MOSS Prompt Save (or put a .txt / .json in "
                             "models/moss_prompts), press R, then pick it here")
        try:
            entries = read_entries(path)
        except ValueError as e:
            raise ValueError(f"MOSS Prompt Library: {e}") from e
        if not entries:
            raise ValueError(f"MOSS Prompt Library: {library} has no prompts yet")
        pos, e = pick(entries, select, index, name)
        wrapped = select == "index" and int(index) >= len(entries)
        names = [x["name"] for x in entries]
        shown = "\n".join(f"{'>' if i == pos else ' '} {i}: {n}" for i, n in enumerate(names[:50])) + ("\n  ..." if len(names) > 50 else "")
        head = (f"HaDeS MOSS Prompt Library | {library} | {select}: entry {pos} of {len(entries)} '{e['name']}'"
                + (f" (index {index} started the list again)" if wrapped else ""))
        recipe = e.get("recipe") if isinstance(e.get("recipe"), dict) else None
        values, notes = recipe_values(recipe)
        details = recipe_text(recipe) + "".join(f"\nnote: {n}" for n in notes)
        info = format_info(f"{head}\n{details}\n{shown}", "prompt_library", library=library, select=select, index=pos, name=e["name"],
                           count=len(entries), prompt=e["prompt"], negative=e["negative"],
                           recipe=recipe)
        return {"ui": {"text": [f"{pos}: {e['name']}\n{e['prompt']}\n{details}"]},
                "result": (e["prompt"], e["negative"], e["name"], len(entries), info, *values)}


NODE_CLASS_MAPPINGS = {"HaDeSMossPromptSave": HaDeSMossPromptSave, "HaDeSMossPromptLibrary": HaDeSMossPromptLibrary}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossPromptSave": "MOSS Prompt Save", "HaDeSMossPromptLibrary": "MOSS Prompt Library"}
