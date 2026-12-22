import collections
import contextlib
import hashlib
import json
import logging
import os
import re

import torch
import comfy.float
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import comfy.weight_adapter
from comfy.quant_ops import QuantizedTensor

logger = logging.getLogger("HaDeSMossSuite")

# ==============================================================================
# INFO CONTRACT - machine-readable trailer on every node's `info` output
# ==============================================================================
HADES_META_PREFIX = "HADES_META "


def format_info(text, node, **meta):
    return f"{text}\n{HADES_META_PREFIX}{json.dumps({'node': node, **meta}, separators=(',', ':'))}"


def format_model_info(text, node, model_patcher, **meta):
    """Keep the recipe on the patcher clone so later mergers can name their actual inputs."""
    model_patcher.set_attachments("hades_moss_recipe", {"node": node, **meta})
    return format_info(text, node, **meta)


def parse_info_meta(text):
    """Return the HADES_META trailer of an info string, or None for foreign strings (a trailer that is not a JSON object
    with a string "node" counts as foreign)."""
    for line in reversed(str(text).splitlines()):
        if line.startswith(HADES_META_PREFIX):
            try:
                meta = json.loads(line[len(HADES_META_PREFIX):])
            except json.JSONDecodeError:
                return None
            return meta if isinstance(meta, dict) and isinstance(meta.get("node"), str) else None
    return None


# ==============================================================================
# INFO REGISTRY - every HaDeS node's last HADES_META, so the MOSS Image Saver can read the pipeline without Suite Telemetry
# ==============================================================================
_INFO_REGISTRY = collections.OrderedDict()
_INFO_REGISTRY_MAX = 1024


def node_signature(prompt, node_id, _memo=None):
    """A hash of a node's id, class and inputs, every linked input replaced by its source's signature: what ComfyUI's cache key
    covers for a node that declares UNIQUE_ID (every node the registry wraps), so a node ComfyUI took from its cache (not run
    again) still finds the info it wrote when it ran, a node with the same id in another workflow does not, and two identical
    nodes keep their own infos (audit 38b8f4f M1)."""
    memo = {} if _memo is None else _memo
    node_id = str(node_id)
    if node_id in memo:
        return memo[node_id]
    memo[node_id] = "cycle"
    node = (prompt or {}).get(node_id)
    if not isinstance(node, dict):
        memo[node_id] = "missing"
        return "missing"
    parts = {}
    for k, v in sorted((node.get("inputs") or {}).items()):
        if isinstance(v, list) and len(v) == 2 and str(v[0]) in prompt:
            parts[k] = ["link", node_signature(prompt, v[0], memo), v[1]]
        else:
            parts[k] = v
    sig = hashlib.sha1(json.dumps([node_id, node.get("class_type"), parts], sort_keys=True, default=str).encode("utf-8")).hexdigest()
    memo[node_id] = sig
    return sig


def full_path(folder, name):
    """folder_paths.get_full_path, None instead of a ValueError for a name it cannot join (another drive on Windows, a NUL), as
    names read from file metadata can be (audit ed91888 M27)."""
    import folder_paths  # imported where used, as file_sig does
    try:
        return folder_paths.get_full_path(folder, name)
    except (ValueError, TypeError):
        return None


def record_info(prompt, node_id, info):
    """Called after a HaDeS node runs (the wrapper in __init__.py): keeps its HADES_META under its signature."""
    meta = parse_info_meta(info) if isinstance(info, str) else None
    if meta is None or not prompt or node_id is None:
        return
    key = node_signature(prompt, node_id)
    _INFO_REGISTRY[key] = meta
    _INFO_REGISTRY.move_to_end(key)
    while len(_INFO_REGISTRY) > _INFO_REGISTRY_MAX:
        _INFO_REGISTRY.popitem(last=False)


def recorded_info(prompt, node_id, memo=None):
    """The HADES_META a node of this workflow wrote when it ran with these inputs, or None. A read keeps it among the newest
    (least recently used out first): a node ComfyUI serves from its cache records nothing, and was evicted after about a
    thousand other infos in a long session (audit ed91888 M1)."""
    key = node_signature(prompt, node_id, memo)
    meta = _INFO_REGISTRY.get(key)
    if meta is not None:
        _INFO_REGISTRY.move_to_end(key)
    return meta


def wrap_for_registry(cls):
    """Makes a node class record its info output in the registry: two hidden inputs (the workflow and the node id) and a
    function that calls the node's own and records the info. The class name, inputs and outputs do not change."""
    names = getattr(cls, "RETURN_NAMES", None) or ()
    if "info" not in names or getattr(cls, "_hades_registry", False) or not isinstance(getattr(cls, "FUNCTION", None), str):
        return cls
    index = list(names).index("info")
    original_types = cls.INPUT_TYPES.__func__ if hasattr(cls.INPUT_TYPES, "__func__") else cls.INPUT_TYPES
    original_name = cls.FUNCTION

    def input_types(klass):
        types = dict(original_types(klass))
        hidden = dict(types.get("hidden") or {})
        hidden.setdefault("hades_graph", "PROMPT")
        hidden.setdefault("hades_node_id", "UNIQUE_ID")
        types["hidden"] = hidden
        return types

    def run(self, *args, hades_graph=None, hades_node_id=None, **kwargs):
        result = getattr(self, original_name)(*args, **kwargs)
        try:
            out = result.get("result") if isinstance(result, dict) else result
            if isinstance(out, (tuple, list)) and len(out) > index:
                record_info(hades_graph, hades_node_id, out[index])
        except Exception:  # the registry never fails a node
            logger.debug("HaDeS MOSS Suite: info not recorded for %s", cls.__name__, exc_info=True)
        return result

    cls.INPUT_TYPES = classmethod(input_types)
    # ComfyUI passes the hidden inputs to IS_CHANGED too; one without **kwargs (MOSS Loader, Metadata Reader) raised, and ComfyUI
    # then treats the node as changed on every run: the Loader and everything after it ran again each time (1.0.7-1.0.8, 1.0.9 fix)
    original_is_changed = getattr(cls, "IS_CHANGED", None)
    if callable(original_is_changed):
        def is_changed(klass, *args, hades_graph=None, hades_node_id=None, **kwargs):
            return original_is_changed(*args, **kwargs)
        cls.IS_CHANGED = classmethod(is_changed)
    cls._hades_run = run
    cls.FUNCTION = "_hades_run"
    cls._hades_registry = True
    return cls


# ==============================================================================
# VAE DECODE THAT FITS (1.0.7)
# ==============================================================================
# flux2-vae on an RTX 5090, ComfyUI's own VAE.decode (tools/RESULTS.md, "VAE decode at large sizes"): 5.65 GiB at 1024 x 1024,
# 19.88 at 1536 x 2048, 28.62 at 2048 x 2048, 48.91 at 2048 x 3072 (4.91 GiB per megapixel + 0.456 per megapixel squared gives
# 5.6 / 20.0 / 28.6 / 48.9), while ComfyUI planned 1.06 / 3.19 / 4.25 / 6.38. Past the card
# the driver spills into system RAM (2048 x 3072: 48.9 GiB, 56 s, 21 GB of RAM) or stops with a CUDA error that ComfyUI's tiled retry
# does not catch (2944 x 3840). Tiles cost colour (a 2048 x 2048 photo: 64-latent tiles 5.99 / 255 mean difference and slightly
# darker, 96 4.90, 128 2.79), so they are used only when the whole image does not fit, the largest tile that does.
DECODE_GIB = (4.91, 0.456)  # GiB per megapixel, per megapixel squared
DECODE_TILES = ((128, 32, 16.74), (96, 24, 5.55), (64, 16, 1.31))  # latent tile, overlap, measured peak GiB


def decode_fitting(vae, samples):
    """(image, note): each image of the batch decoded whole when it fits once ComfyUI has made room for it, else in tiles; note says
    when tiles were used (None otherwise)."""
    h, w = samples.shape[-2] * 16, samples.shape[-1] * 16
    mpx = w * h / 1e6
    need = int((DECODE_GIB[0] * mpx + DECODE_GIB[1] * mpx * mpx) * 2**30)
    device = getattr(vae, "device", None)
    if getattr(device, "type", "cpu") == "cpu" or getattr(vae, "patcher", None) is None:
        return vae.decode(samples), None
    comfy.model_management.load_models_gpu([vae.patcher], memory_required=need, force_full_load=getattr(vae, "disable_offload", False))
    free = vae.patcher.get_free_memory(device)
    if need <= free:
        parts = [vae.decode(samples[i:i + 1]) for i in range(samples.shape[0])]  # one at a time: the plan above is per image
        return (parts[0] if len(parts) == 1 else torch.cat(parts, 0)), None
    fits = [(t, o, p) for t, o, p in DECODE_TILES if p * 2**30 * 1.2 <= free]
    tile, overlap, peak = fits[0] if fits else DECODE_TILES[-1]
    note = (f"decoded in {tile * 16} px tiles: {w}x{h} needs about {need / 2**30:.0f} GiB whole, {free / 2**30:.1f} GiB free "
            "(tiles can shift the colour slightly)")
    if not fits:  # the smallest measured tile is above the free memory: tried anyway, and said (audit 38b8f4f)
        note += f"; even these tiles need about {peak:.1f} GiB, so the decode may still run out of memory"
    logger.info("HaDeS MOSS: %s", note)
    # one image at a time, as the whole decode: the tiled path's output and accumulators grow with the batch (audit 38b8f4f)
    parts = [vae.decode_tiled(samples[i:i + 1], tile_x=tile, tile_y=tile, overlap=overlap) for i in range(samples.shape[0])]
    return (parts[0] if len(parts) == 1 else torch.cat(parts, 0)), note


def write_atomic(path, write):
    """write(tmp_path) to a temporary file in the target's folder, then rename it onto `path`: an interrupted save never leaves a
    partial file under the final name nor destroys the file it replaces."""
    tmp = f"{path}.{os.getpid()}.part"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


@contextlib.contextmanager
def reserved(path):
    """Around the work that fills a path reserve_path() created: if it fails, the empty placeholder is removed, so a failed
    export leaves no empty .safetensors under the final name (audit 0.8.1). A file with content is never touched."""
    try:
        yield path
    except BaseException:
        with contextlib.suppress(OSError):
            if os.path.getsize(path) == 0:
                os.remove(path)
        raise


def reserve_path(candidate_fn):
    """The first free path from candidate_fn(0), candidate_fn(1), ..., created empty with O_EXCL so a concurrent export cannot pick it."""
    i = 0
    while True:
        path = candidate_fn(i)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return path
        except FileExistsError:
            i += 1


def file_sig(folder, name):
    """[size, modification time in ns] of a file under models/<folder>, recorded when a node loads or samples with it, so the
    MOSS Image Saver can tell whether the file it hashes later is still that one (audit 0.9.6 F08); None if not found."""
    import folder_paths
    try:
        path = folder_paths.get_full_path(folder, name) if folder and name else None
        st = os.stat(path) if path else None
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns] if st else None


def save_png(folder, name_fn, counter, image, pnginfo=None, compress_level=4):
    """Saves a PIL image as the first free name_fn(counter), name_fn(counter + 1) ...: the name is reserved with O_EXCL and the
    PNG written to a temporary file then renamed, so two ComfyUIs sharing an output folder never overwrite each other and an
    interrupted save leaves no partial PNG (audit 0.9.6 F03). Returns (file name, the counter used)."""
    used = []

    def candidate(i):
        used[:] = [counter + i]
        return os.path.join(folder, name_fn(counter + i))
    path = reserve_path(candidate)
    with reserved(path):
        write_atomic(path, lambda tmp: image.save(tmp, format="PNG", pnginfo=pnginfo, compress_level=compress_level))
    return os.path.basename(path), used[0]


# ==============================================================================
# MOSS-IMAGE TOPOLOGY
# ==============================================================================
# Everything outside `layers.N` falls in one of three parts. They are named after what they are, not after what they
# are supposed to do: what each part changes in the image is measured with tools/moss_eval.py.
PARTS = {
    "text_embedder": ("text_embedder.",),
    "time_modulation": ("time_embedding.", "shared_block_modulation."),
    "io": ("video_embedder.", "final_norm_video.", "final_linear_video.", "video_head_modulation."),
}
_LAYER_RE = re.compile(r"^layers\.(\d+)\.")


def count_layers(keys):
    return 1 + max((int(m.group(1)) for k in keys if (m := _LAYER_RE.match(k))), default=-1)


def layer_count(model):
    """The number of layers of a loaded MOSS-Image model; another architecture is named as the cause, not an AttributeError."""
    layers = getattr(model.model.diffusion_model, "layers", None)
    if layers is None or not hasattr(model.model.diffusion_model, "video_embedder"):
        raise ValueError(f"HaDeS MOSS: this is not a MOSS-Image model ({type(model.model).__name__}).")
    return len(layers)


def key_slot(key):
    """'layers.N.*' -> N, a PARTS name for the rest, None for keys of no part (e.g. rope buffers)."""
    m = _LAYER_RE.match(key)
    if m:
        return int(m.group(1))
    for part, prefixes in PARTS.items():
        if key.startswith(prefixes):
            return part
    return None


def model_weights(model):
    """Merge-able parameters of a MOSS MODEL by key (no 'diffusion_model.' prefix). Quantized layers (int8 ConvRot, fp8)
    come back as their QuantizedTensor, not as the raw int8 / weight_scale / comfy_quant pieces of the state_dict."""
    dm = model.model.diffusion_model
    return {k: comfy.utils.get_attr(dm, k) for k in dm.state_dict() if k.endswith((".weight", ".bias")) and key_slot(k) is not None}


def require_float(key, w):
    if not isinstance(w, QuantizedTensor) and not w.is_floating_point():
        raise ValueError(f"HaDeS MOSS Merger: '{key}' is stored as {w.dtype} without a quantization layout ComfyUI can dequantize.")


# ==============================================================================
# LAZY MERGE PATCH
# ==============================================================================
def same_weight(a, b):
    """Exact equality of two stored weights that may sit on different devices (one model already loaded on the GPU)."""
    return torch.equal(a, b.to(a.device))


def key_patches(model, key):
    """get_key_patches() for one key. The ModelPatcher method itself fails on quantized models: it reads every state_dict
    entry as a module attribute, comfy_quant included."""
    weight, _, convert = comfy.model_patcher.get_key_weight(model.model, key)
    if key in model.backup:
        weight = model.backup[key].weight
    if key in model.hook_backup:
        weight = model.hook_backup[key][0]
    return [(weight, convert or (lambda a, **kwargs: a))] + model.patches.get(key, [])


def key_patches_float(key_patches, device, key):
    """One key_patches() entry with its patches applied in float32, not rounded. Quantized weights are dequantized first."""
    (w, convert), patches = key_patches[0], key_patches[1:]
    w32 = comfy.model_management.cast_to_device(w, device, torch.float32, copy=True)
    if isinstance(w32, QuantizedTensor):
        w32 = w32.dequantize().float()
    return comfy.lora.calculate_weight(patches, convert(w32, inplace=True), key)


def key_patches_weight(key_patches, device, key):
    """One key_patches() entry baked like a saved model: patches applied in float32, rounded to the stored dtype.
    Quantized weights are dequantized first, so the result is the rounded (lossy) weight, not the pre-quantization one."""
    w = key_patches[0][0]
    return key_patches_float(key_patches, device, key).to(torch.bfloat16 if isinstance(w, QuantizedTensor) else w.dtype).float()


def key_patches_live(key_patches, device, key, dynamic_dtype=None):
    """One key_patches() entry patched the way ComfyUI patches it when it samples, so a baked file renders like the live LoRAs.
    Classic loading (ModelPatcher.patch_weight_to_device, a model whole in VRAM): the stored weight cast to the LoRA compute
    dtype of `device` (float16 on most GPUs, float32 on CPU), the patches applied, rounded back to the stored dtype.
    Dynamic VRAM loading (ModelPatcherDynamic, `dynamic_dtype` = the dtype the layers compute in): the patches are applied
    at each forward pass by LowVramPatch, on the weight already cast to that dtype and with it as the intermediate dtype,
    then rounded to the stored dtype. Quantized weights keep the float32 path of key_patches_weight()."""
    (w, convert), patches = key_patches[0], key_patches[1:]
    if isinstance(w, QuantizedTensor):
        return key_patches_weight(key_patches, device, key)
    if dynamic_dtype is not None:
        temp = convert(comfy.model_management.cast_to_device(w, device, dynamic_dtype, copy=True), inplace=True)
        out = comfy.lora.calculate_weight(patches, temp, key, intermediate_dtype=dynamic_dtype)
    else:
        temp = comfy.model_management.cast_to_device(w, device, comfy.model_management.lora_compute_dtype(device), copy=True)
        out = comfy.lora.calculate_weight(patches, convert(temp, inplace=True), key)
    return comfy.float.stochastic_rounding(out, w.dtype, seed=comfy.utils.string_to_seed(key))


def dynamic_compute_dtype(model):
    """The dtype a model's layers compute in when ComfyUI loads it with Dynamic VRAM, or None when it loads it the classic way
    (or this ComfyUI has no Dynamic VRAM). LoRAs are then applied in this dtype at sampling time (comfy/ops.py, LowVramPatch)."""
    is_dynamic = getattr(model, "is_dynamic", None)
    if is_dynamic is None or not is_dynamic():
        return None
    return getattr(model.model, "manual_cast_dtype", None) or model.model.get_dtype()


def stochastic_round_bf16(x, seed):
    """float32 -> bfloat16, each element rounded up or down to a neighbouring bfloat16 value with probability proportional to its
    distance (unbiased: the expected value is x). ComfyUI's stochastic_rounding() rounds bfloat16 to nearest, which drops most
    of a change smaller than half a bfloat16 step. Seeded, so the same inputs give the same file."""
    bits = x.float().contiguous().view(torch.int32)
    gen = torch.Generator(device=bits.device).manual_seed(seed)
    noise = torch.randint(0, 1 << 16, bits.shape, generator=gen, device=bits.device, dtype=torch.int32)
    out = ((bits + noise) & -65536).view(torch.float32)
    # inf / nan, and the few finite values the carry would push to inf, keep round-to-nearest
    keep = ~torch.isfinite(out) | ~torch.isfinite(x)
    if keep.any():
        out = torch.where(keep, x.float().to(torch.bfloat16).float(), out)
    return out.to(torch.bfloat16)


class MossMergeAdapter(comfy.weight_adapter.WeightAdapterBase):
    """Lazy merge patch: (1 - ratio) * model1 + ratio * model2, each with its own patches, computed in float32 at load time
    and rounded to model1's storage dtype, so the loaded weights match a merge baked into that dtype. Both sides start from
    the stored tensors: the incoming weight may already be cast to a lossy compute dtype."""
    name = "hades_moss_merge"

    def __init__(self, loaded_keys, weights):
        self.loaded_keys = loaded_keys
        self.weights = weights  # (model1 key patches, model2 key patches, ratio, model1 storage dtype, model2 rescale or None)

    def calculate_weight(self, weight, key, strength, strength_model, offset, function, intermediate_dtype=torch.float32, original_weight=None):
        key_patches1, key_patches2, ratio, storage_dtype, rescale2 = self.weights
        w1 = key_patches_weight(key_patches1, weight.device, key)
        w2 = key_patches_weight(key_patches2, weight.device, key)
        if rescale2 is not None:
            w2 = w2 * rescale2.to(w2.device)
        return (w1 + (w2 - w1) * ratio).to(storage_dtype).to(weight.dtype)


# ==============================================================================
# RESIDUAL STREAM SCALE ("fp16-fixed" files)
# ==============================================================================
# Every MOSS norm is an RMSNorm, so scaling all writes into the residual stream by one factor gives the same model.
# fp16 conversions use that to stay in fp16 range (miaomiaoHaremMOSS_baseV11_fp16: x 1/16, tools/RESULTS.md).
# The writes: the latent embedder, the text embedder's projection and block outputs, and the two gates of the shared modulation.
_RESIDUAL_WRITER_RE = re.compile(r"^(video_embedder|text_embedder\.proj|text_embedder\.blocks\.\d+\.(proj|ffn_down))\.(weight|bias)$")
_MODULATION_GATES = (2, 5)  # shared_block_modulation chunks: shift, scale, gate (attention), shift, scale, gate (ffn)


def residual_scale(w1s, w2s):
    """Factor that brings the second model's residual stream to the first's (least squares on the latent embedder), or None
    when they match."""
    a = w1s["video_embedder.weight"]
    b = w2s["video_embedder.weight"]
    a = (a.dequantize() if isinstance(a, QuantizedTensor) else a).float().cpu()
    b = (b.dequantize() if isinstance(b, QuantizedTensor) else b).float().cpu()
    s = ((a * b).sum() / (b * b).sum()).item()
    # finetunes move this weight by well under 1%; a residual rescale moves it by a large factor and leaves it otherwise equal
    # (miaomiao: residual 0.0000 after x16). Unrelated weights also fit some small s, but leave a residual near 1.
    residual = ((a - s * b).norm() / a.norm().clamp(min=1e-12)).item()
    return s if abs(s - 1.0) > 0.05 and residual < 0.1 else None


def rescale_for(key, w, s):
    """model2's rescale factor for one key: a scalar, per-row factors for the modulation, None for keys off the residual stream."""
    if _RESIDUAL_WRITER_RE.match(key):
        return torch.tensor(s)
    if key.startswith("shared_block_modulation."):
        rows = torch.ones(w.shape[0])
        for c in _MODULATION_GATES:
            rows.view(6, -1)[c] = s
        return rows.view(-1, *([1] * (w.ndim - 1)))
    return None


def is_quantized(ws):
    return any(isinstance(w, QuantizedTensor) for w in ws.values())


def check_compatible(names_ws):
    """Same depth, same q/k/v layout, the same weights and the same shapes for every (name, weights) pair. Returns the number of
    layers. A weight present in one model only is an error: the mergers and the Extractor used to skip it without a word, so a
    model missing a projection merged as if it were complete (audit 0.9.9 M6)."""
    (name0, ws0), rest = names_ws[0], names_ws[1:]
    for name, ws in names_ws:
        if "video_embedder.weight" not in ws:  # the residual rescale and the layer map are MOSS-Image's (audit ed91888 M4)
            raise ValueError(f"HaDeS MOSS Merger: {name} is not a MOSS-Image model (no video_embedder.weight).")
    n_layers = count_layers(ws0.keys())
    for name, ws in rest:
        if count_layers(ws.keys()) != n_layers:
            raise ValueError(f"HaDeS MOSS Merger: {name0} has {n_layers} layers, {name} has {count_layers(ws.keys())}.")
        if ("layers.0.proj.qkv.weight" in ws0) != ("layers.0.proj.qkv.weight" in ws):
            raise ValueError(f"HaDeS MOSS Merger: {name0} and {name} store q/k/v differently (fused proj.qkv vs split proj.q/k/v); "
                             "load them from files of the same layout.")
        only0, only = sorted(set(ws0) - set(ws)), sorted(set(ws) - set(ws0))
        if only0 or only:
            listed = ", ".join([f"{k} (only in {name0})" for k in only0[:3]] + [f"{k} (only in {name})" for k in only[:3]])
            raise ValueError(f"HaDeS MOSS Merger: {name0} and {name} do not hold the same weights ({len(only0) + len(only)} differ: "
                             f"{listed}{' ...' if len(only0) + len(only) > 6 else ''}); a file is incomplete or of another kind.")
        for k, w in ws.items():
            if k in ws0 and w.shape != ws0[k].shape:
                raise ValueError(f"HaDeS MOSS Merger: shape mismatch on '{k}': {tuple(ws0[k].shape)} ({name0}) vs {tuple(w.shape)} ({name}).")
    for name, ws in names_ws:
        for k, w in ws.items():
            require_float(k, w)
    return n_layers


def apply_block_merge(model1, model2, layer_ratios, part_ratios):
    """Merge model2 into model1 with one ratio per `layers.N` and per PARTS entry.
    model2's residual stream is brought to model1's scale first (fp16-fixed files).
    Returns (model, merged tensors, layers, quantized side names, model2 residual rescale or None)."""
    m = model1.clone()
    w1s, w2s = model_weights(m), model_weights(model2)
    n_layers = check_compatible([("model1", w1s), ("model2", w2s)])
    if n_layers != len(layer_ratios):
        raise ValueError(f"HaDeS MOSS Merger: got {len(layer_ratios)} layer ratios for a {n_layers}-layer model.")

    quantized = [name for name, ws in (("model1", w1s), ("model2", w2s)) if is_quantized(ws)]
    scale = residual_scale(w1s, w2s)
    merged = 0
    for k, w1 in w1s.items():
        if k not in w2s:
            continue
        w2 = w2s[k]
        slot = key_slot(k)
        ratio = layer_ratios[slot] if isinstance(slot, int) else part_ratios[slot]
        if ratio == 0.0:
            continue
        patch_key = f"diffusion_model.{k}"
        exact = not isinstance(w1, QuantizedTensor) and not isinstance(w2, QuantizedTensor)
        rescale = rescale_for(k, w2, scale) if scale is not None else None
        # equal raw weights are skipped only when model2's weight is not rescaled: rescaled, it differs from model1's (audit 0.9.9 M6)
        if exact and rescale is None and patch_key not in m.patches and patch_key not in model2.patches and same_weight(w1, w2):
            continue
        storage = torch.bfloat16 if isinstance(w1, QuantizedTensor) else w1.dtype
        m.add_patches({patch_key: MossMergeAdapter(set(), (key_patches(m, patch_key), key_patches(model2, patch_key), ratio, storage, rescale))}, 1.0)
        merged += 1
    if quantized:
        logger.warning(f"HaDeS MOSS Merger: {' and '.join(quantized)} quantized; merging their dequantized (rounded) weights.")
    if scale is not None:
        logger.info(f"HaDeS MOSS Merger: model2's residual stream rescaled by {scale:.4g} to match model1.")
    return m, merged, n_layers, quantized, scale
