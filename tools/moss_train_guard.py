"""Run guard shared by the trainers (moss_dmd_train, moss_edit_train, moss_slider_train), audit 0.9.6 F01 / F09.

- run_lock(out): an exclusive lock (O_EXCL) on the output folder, so two launches cannot both pass the check and train into it.
- seal_run(out, args, files): the run's identity (every argument that changes the result, and the identity of the models, VAE,
  prompts and datasets it reads) is written to run_identity.json on the first launch; a later launch on the same folder with a
  different identity stops before any checkpoint or cache is loaded. Operational arguments (total updates, save / preview
  intervals, gradient checkpointing) may change between launches.
- save_torch_atomic(obj, path): caches and checkpoints written to a per-process temporary file, then renamed.
- prompt_tag(prompt): a short hash of a prompt, part of the keys of per-index caches (regression pairs), so a different prompt at
  the same index never reuses an old target.
"""
import contextlib
import hashlib
import json
import os

OPERATIONAL = {"out", "updates", "steps", "save_every", "sample_every", "checkpoint", "no_checkpoint", "grad_check",
               "preview_pairs", "preview_steps", "preview_cfg"}
SMALL = 256 * 1024 * 1024  # files below this are identified by their SHA-256; larger ones (models) by name and size


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path, legacy=False):
    """Folders: every file's relative path, size and modification time, and the content hash of its manifests (.json), so an image
    or a pairs.json replaced by another of the same size changes the identity (audit 1.0.4 A4). Files: the SHA-256 below SMALL;
    larger ones (models) by name, size and modification time. legacy=True gives the identity of the guard before 1.0.4 (paths and
    sizes; models by name and size), only to recognise run_identity.json files written by it.
    Known limit (audit 1.0.5 #16): an image whose bytes change while its size and modification time stay the same (a copy or a
    sync that restores dates) keeps the same identity; images are not hashed so a resume does not reread the whole dataset."""
    if path is None:
        return None
    if os.path.isdir(path):
        h = hashlib.sha256()
        for root, _, names in sorted(os.walk(path)):
            for n in sorted(names):
                p = os.path.join(root, n)
                st = os.stat(p)
                line = f"{os.path.relpath(p, path)}|{st.st_size}"
                if not legacy:
                    line += f"|{st.st_mtime_ns}" + (f"|{_sha256(p)}" if n.lower().endswith(".json") else "")
                h.update(f"{line}\n".encode("utf-8"))
        return {"folder": os.path.basename(os.path.normpath(path)), "listing_sha256": h.hexdigest()}
    st = os.stat(path)
    ident = {"name": os.path.basename(path), "size": st.st_size}
    if st.st_size < SMALL:
        ident["sha256"] = _sha256(path)
    elif not legacy:
        ident["mtime_ns"] = st.st_mtime_ns
    return ident


@contextlib.contextmanager
def run_lock(out):
    lock = os.path.join(out, "TRAIN_RUNNING")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run may be writing to this folder (delete the file if it is not)") from None
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(lock)


def run_identity(args, files, structural=()):
    """`structural`: options in OPERATIONAL that this trainer must not let change on a resume (audit 0.9.9 A3: in PCM and DMD
    `steps` defines the phases / the generator's sigma schedule, so resuming with other steps trained part of a run for another
    target; in the edit trainer it is the run's length and may grow)."""
    operational = OPERATIONAL - set(structural)
    structural = {k: v for k, v in sorted(vars(args).items()) if k not in operational}
    return {"args": json.loads(json.dumps(structural, default=str)),
            "files": {k: file_identity(p) for k, p in sorted(files.items()) if p}, "identity": 2}


def seal_run(out, args, files, structural=()):
    """Writes or checks <out>/run_identity.json. Returns the identity. Stops with the differences when they do not match.
    An option sealed now but not by an older identity file (it was operational then) is added to the file with a note."""
    ident = run_identity(args, files, structural)
    path = os.path.join(out, "run_identity.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        upgraded = old.get("identity") != ident["identity"]
        if upgraded:
            # written by the guard before 1.0.4: compare its files with the old identities, then store the new ones
            legacy = {k: file_identity(p, legacy=True) for k, p in sorted(files.items()) if p}
            if old.get("files", {}) == legacy:
                old["files"], old["identity"] = ident["files"], ident["identity"]
        diffs, added = [], []
        for part in ("args", "files"):
            for k in sorted(set(old.get(part, {})) | set(ident[part])):
                if part == "args" and k in structural and k not in old.get("args", {}):
                    added.append(k)
                    continue
                if old.get(part, {}).get(k) != ident[part].get(k):
                    diffs.append(f"{part}.{k}: {old.get(part, {}).get(k)!r} -> {ident[part].get(k)!r}")
        if diffs:
            raise SystemExit(f"{out} holds a run with another recipe; its checkpoint and caches would be mixed with this one. "
                             "Use a new --out. Differences:\n  " + "\n  ".join(diffs))
        if upgraded and not added:
            print(f"note: {out}'s run_identity.json was written by an older guard (file paths and sizes); sealed now with "
                  "modification times and manifest hashes", flush=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(old, f, indent=1, ensure_ascii=False)
            os.replace(tmp, path)
        if added:
            print(f"note: {out}'s run_identity.json did not seal {', '.join(added)} (an older guard); sealed now as "
                  + ", ".join(f"{k}={ident['args'][k]!r}" for k in added) + ": make sure the checkpoint was trained with it", flush=True)
            old.setdefault("args", {}).update({k: ident["args"][k] for k in added})
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(old, f, indent=1, ensure_ascii=False)
            os.replace(tmp, path)
        return ident
    if any(os.path.exists(os.path.join(out, n)) for n in ("ckpt.pt", "prompts.pt", "reg_pairs.pt", "pairs.pt")):
        print(f"note: {out} has a checkpoint or caches from before run_identity.json existed; they cannot be checked and are "
              "taken as matching this launch", flush=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ident, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return ident


def save_torch_atomic(obj, path):
    import torch
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def prompt_tag(prompt):
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
