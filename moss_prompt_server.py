"""The Suite's server route for the prompt library editor (web/moss_prompt_library.js): reads a library, and writes it back.

GET  /hades_moss/prompts?library=<name>[&names=1]   the entries, or only their names for the line on the node
POST /hades_moss/prompts                            {"library", "stamp", "entries", "force", "save_as"}

Only files ComfyUI lists under models/moss_prompts are read, and only .json files there are written: a .txt and the Suite's sample
are saved as a new .json. Nothing leaves the computer.
"""
import json
import logging
import os
import shutil

from aiohttp import web

import comfy.samplers
from server import PromptServer

from .moss_prompt_nodes import (FORMAT, SAMPLE_DIR, WRITE_LOCK, clean_library_name, is_sample, library_path, read_entries, read_json, read_text,
                                save_folder, write_library)
from .moss_prompt_recipe import check_recipe

logger = logging.getLogger("HaDeSMossSuite")
ROUTE = "/hades_moss/prompts"
MISSING = "this library is not in models/moss_prompts any more; press R"
FIELDS = ("name", "prompt", "negative", "recipe")


class Refused(Exception):
    """A request that is not done: the message for the user, the HTTP status and a reason the editor can act on."""
    def __init__(self, message, status=400, reason="error"):
        super().__init__(message)
        self.status, self.reason = status, reason


def stamp(path):
    """The file's size and modification time as text (nanoseconds do not fit in a JavaScript number)."""
    st = os.stat(path)
    return f"{st.st_size}:{st.st_mtime_ns}"


def editable(path):
    inside = os.path.normcase(os.path.realpath(path)).startswith(os.path.normcase(os.path.realpath(SAMPLE_DIR)) + os.sep)
    return path.lower().endswith(".json") and not inside


def find(name):
    path = library_path(name)
    if path is None or not os.path.isfile(path):
        raise Refused(MISSING, 404, "missing")
    return path


def to_browser(entry):
    """An entry for the editor: the seed as text and the fields it does not edit as one JSON text, so that 64-bit numbers come back
    as they were."""
    recipe = entry.get("recipe") if isinstance(entry.get("recipe"), dict) else None
    if recipe and "seed" in recipe:
        recipe = {**recipe, "seed": str(recipe["seed"])}
    return {"name": entry["name"], "prompt": entry["prompt"], "negative": entry["negative"], "recipe": recipe,
            "rest": json.dumps({k: v for k, v in entry.items() if k not in FIELDS}, ensure_ascii=False)}


def from_browser(raw, position):
    where = f"entry {position}"
    if not isinstance(raw, dict) or not isinstance(raw.get("prompt"), str) or not raw["prompt"].strip():
        raise Refused(f"{where} has no prompt: write one or delete the entry")
    name = " ".join(str(raw.get("name") or "").split())
    if not name:
        raise Refused(f"{where} has no name")
    try:
        rest = raw.get("rest") or "{}"
        if not isinstance(rest, str):
            raise ValueError("its other fields must come as JSON text")
        rest = read_json(rest)
        recipe = check_recipe(raw.get("recipe"))
    except ValueError as e:
        raise Refused(f"{where} ('{name}'): {e}") from e
    entry = {"name": name, "prompt": raw["prompt"], "negative": raw["negative"] if isinstance(raw.get("negative"), str) else ""}
    entry.update({k: v for k, v in rest.items() if k not in FIELDS} if isinstance(rest, dict) else {})
    if recipe:
        entry["recipe"] = recipe
    return entry


def read_library(name, names_only=False):
    path = find(name)
    with WRITE_LOCK:
        mark = stamp(path)
        try:
            entries = read_entries(path)
        except ValueError as e:
            raise Refused(str(e)) from e
    if names_only:
        return {"library": name, "names": [e["name"] for e in entries], "recipes": [bool(e.get("recipe")) for e in entries]}
    return {"library": name, "stamp": mark, "editable": editable(path), "entries": [to_browser(e) for e in entries],
            "samplers": list(comfy.samplers.KSampler.SAMPLERS), "schedulers": list(comfy.samplers.KSampler.SCHEDULERS)}


def write_back(body):
    if not isinstance(body, dict) or not isinstance(body.get("entries"), list):
        raise Refused("nothing to save")
    path, name = find(body.get("library")), body["library"]
    entries = [from_browser(e, i) for i, e in enumerate(body["entries"])]
    with WRITE_LOCK:
        if not editable(path):
            try:
                name = clean_library_name(body.get("save_as"))
            except ValueError as e:
                raise Refused("write a name for the new library (letters, digits, spaces, - or _)", reason="name") from e
            folder = save_folder()
            os.makedirs(folder, exist_ok=True)
            if is_sample(name):
                raise Refused(f"{name} is the Suite's own sample: write another name", 409, "name")
            path = os.path.join(folder, name)
            if os.path.exists(path):
                raise Refused(f"{name} already exists: write another name", 409, "name")
            data = {"prompts": entries}
        else:
            if stamp(path) != body.get("stamp") and body.get("force") is not True:
                raise Refused("the file changed since you opened it (MOSS Prompt Save, or another window)", 409, "changed")
            try:
                text = read_text(path)
            except ValueError as e:
                raise Refused(f"{e}: nothing was written") from e
            try:
                data = read_json(text) if text.strip() else {}
            except json.JSONDecodeError as e:
                raise Refused(f"{name} is not valid JSON any more (line {e.lineno}): nothing was written") from e
            data = data if isinstance(data, dict) else {"prompts": data}
            old = data.get("prompts") if isinstance(data.get("prompts"), list) else []
            # rows of a file written by hand that hold no prompt are not shown in the editor: kept, at the end
            unread = [it for it in old if not isinstance(it, str) and not (isinstance(it, dict) and isinstance(it.get("prompt"), str)
                                                                          and it["prompt"].strip())]
            data["prompts"] = entries + unread
            shutil.copy2(path, path + ".bak")  # one step back: the library as it was before this save
        data["format"], data["version"] = FORMAT, 1
        try:
            write_library(path, data)
        except ValueError as e:  # a number that is not finite, from a client that is not the window
            raise Refused(f"nothing was written: {e}") from e
        return {"library": name, "stamp": stamp(path), "editable": True, "count": len(entries)}


async def answer(work):
    try:
        return web.json_response(work())
    except Refused as e:
        return web.json_response({"error": str(e), "reason": e.reason}, status=e.status)
    except FileNotFoundError:  # deleted between looking for it and reading it
        return web.json_response({"error": MISSING, "reason": "missing"}, status=404)
    except OSError as e:
        logger.warning("HaDeS MOSS Prompt Library: %s", e)
        return web.json_response({"error": f"the file could not be read or written: {e.strerror or type(e).__name__}", "reason": "error"}, status=500)


async def get_prompts(request):
    return await answer(lambda: read_library(request.query.get("library", ""), request.query.get("names") == "1"))


async def post_prompts(request):
    if request.content_type != "application/json":  # a page of another site cannot send JSON without the browser asking first
        return web.json_response({"error": "JSON expected", "reason": "error"}, status=415)
    try:
        body = await request.json(loads=read_json)
    except ValueError:
        return web.json_response({"error": "JSON expected", "reason": "error"}, status=400)
    return await answer(lambda: write_back(body))


def register():
    server = getattr(PromptServer, "instance", None)
    if server is None:  # imported without a running ComfyUI (tests)
        return False
    server.routes.get(ROUTE)(get_prompts)
    server.routes.post(ROUTE)(post_prompts)
    return True


register()
