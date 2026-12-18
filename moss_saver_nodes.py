import datetime
import json
import os
import re

import torch
import folder_paths
import comfy.model_management
import comfy.model_patcher
import comfy.quant_ops
import comfy.samplers
import comfy.utils

from . import moss_hms

from .moss_common import (count_layers, dynamic_compute_dtype, format_info, key_patches, key_patches_float, key_patches_live, key_patches_weight, model_weights,
                          stochastic_round_bf16, reserve_path, reserved, write_atomic)

# The layout of Comfy-Org's moss_image_*_int8_convrot files: the four linears of every layer in int8 with ConvRot,
# int8 attention in every layer, everything else (text_embedder, modulations, embedders, head, norms) in bfloat16.
_INT8_LAYER_LINEAR_RE = re.compile(r"^layers\.\d+\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)\.weight$")
_INT8_QUANT_CONF = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
_INT8_ATTENTION_CONF = {"attention": "comfy_kitchen_int8"}

HMS = "HMS v1 (W4A8 / W6A8, calibrated)"
PRECISIONS = ["bfloat16", "int8 ConvRot (Comfy-Org layout)", "float32", HMS]
_HMS_LINEAR_RE = re.compile(r"^layers\.(\d+)\.proj\.(qkv|o|ffn_up_gate|ffn_down)\.weight$")
ROUNDINGS = ["stochastic", "nearest"]


def _json_tensor(obj):
    return torch.tensor(list(json.dumps(obj).encode("utf-8")), dtype=torch.uint8)


class _LazyQuantPiece:
    """One tensor of a quantized weight (int8 data, scales, configuration), cast with its patches only when the file is written.
    The core's LazyCastingParamPiece is an nn.Parameter, and torch refuses an int8 tensor as a Parameter ("Only Tensors of floating
    point and complex dtype can require gradients"): every int8 ConvRot model failed to save when ComfyUI had not baked its weights
    (GitHub issue #1)."""

    def __init__(self, caster, state_dict_key):
        self.caster, self.state_dict_key = caster, state_dict_key

    def to(self, *args, **kwargs):
        return self.caster.state_dict_tensor(self.state_dict_key)


LAZY_PIECES = (comfy.model_patcher.LazyCastingParamPiece, _LazyQuantPiece)


def lazy_state_dict(model, prefix="diffusion_model."):
    """model_state_dict_for_saving of the core; where it fails on an int8 piece, the same walk with _LazyQuantPiece."""
    dm = model.model.diffusion_model
    try:
        return model.model_state_dict_for_saving(dm, prefix)
    except RuntimeError as e:
        if "require gradients" not in str(e):
            raise
    original = dm.state_dict()
    out = {}
    for k, v in original.items():
        if k in out:
            continue  # a piece of a quantized weight, already wrapped
        module, _, leaf = k.rpartition(".")
        op = None
        if module and leaf in ("weight", "bias"):
            try:
                op = comfy.utils.get_attr(dm, module)
            except AttributeError:
                op = None
        if not op or not hasattr(op, "comfy_cast_weights") or getattr(op, "comfy_patched_weights", False) is True:
            out[k] = v
            continue
        weight = comfy.utils.get_attr(model.model, prefix + k)
        if isinstance(weight, comfy.quant_ops.QuantizedTensor):
            caster = comfy.model_patcher.LazyCastingQuantizedParam(model, prefix + k)
            for group_key in weight.state_dict(k):
                if group_key in original:
                    out[group_key] = _LazyQuantPiece(caster, prefix + group_key)
            continue
        out[k] = comfy.model_patcher.LazyCastingParam(model, prefix + k, weight)
    return out


def model_save_dir():
    """models/diffusion_models (ComfyUI's own, the first path of the folder): the file is listed by the MOSS Loader and the stock
    Load Diffusion Model without being moved (polish 2026-12-10; until 1.0.6 it went to output/)."""
    return os.path.abspath(folder_paths.get_folder_paths("diffusion_models")[0])


def model_prefix(prefix):
    """The prefix inside models/diffusion_models. Workflows saved before wrote 'diffusion_models/...' (then inside output/); that
    leading folder (or 'unet/') is dropped so they save next to the other models, not in diffusion_models/diffusion_models."""
    p = str(prefix).strip().replace("\\", "/").lstrip("/")
    for head in ("diffusion_models/", "unet/"):
        if p.lower().startswith(head):
            p = p[len(head):]
    return p or "MOSS_HaDeS_Merged"


class HaDeSMossModelSaver:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "MOSS_HaDeS_Merged", "tooltip": "File name prefix (and optional subfolder) inside "
                                               "models/diffusion_models, so the MOSS Loader lists the file (press R to refresh the list)."}),
                "precision": (PRECISIONS, {"tooltip": "bfloat16: as the original files. int8 ConvRot: Comfy-Org's *_int8_convrot layout, about half the size. "
                                                      "float32: uncompressed. HMS v1: the Suite's recipe, about 3.96 GB in ComfyUI's native W4A8 / W6A8 formats, "
                                                      "calibrated on the model itself (needs clip, takes minutes; see the hms_* inputs)."}),
                "include_metadata": ("BOOLEAN", {"default": True, "tooltip": "Write ModelSpec title / author and the HaDeS precision and layer count into the safetensors header."}),
            },
            "optional": {
                "custom_author": ("STRING", {"advanced": True, "default": "HaDeS"}),
                "custom_model_title": ("STRING", {"advanced": True, "default": ""}),
                "rounding": (ROUNDINGS, {"advanced": True, "default": ROUNDINGS[0], "tooltip":
                    "Only for bfloat16 output with merge / LoRA patches. stochastic: each weight rounded up or down by distance "
                    "(seeded), so changes smaller than a bfloat16 step survive. nearest: what ComfyUI samples with live. With two "
                    "subtle baked LoRAs, nearest kept about 80-85% of their effect, stochastic all of it (tools/RESULTS.md)."}),
                "recipe": ("STRING", {"default": "", "multiline": True, "tooltip":
                    "Optional notes on how the model was made, written into the file as hades/recipe. Link the info of the Loader, "
                    "Multi-LoRA or a merger (several via the core Concatenate node), or type them. The Metadata Reader shows it."}),
                "clip": ("CLIP", {"tooltip": "HMS v1 only: the MOSS-Image text encoder (the MOSS Loader's CLIP), used to calibrate on "
                                             "seven fixed prompts. Not used by the other precisions."}),
                "hms_steps": ("INT", {"default": 25, "min": 4, "max": 100, "tooltip": "HMS v1 only: sampling steps of the calibration runs. "
                                      "Use the model's own settings: 25 for SFT / Base, 8 for turbo models, 15 for Bulle d'Encre."}),
                "hms_cfg": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 10.0, "step": 0.1, "tooltip": "HMS v1 only: CFG of the "
                                      "calibration runs (2.5 for SFT / Base and Bulle d'Encre, 1 for turbo models)."}),
                "hms_sampler": (comfy.samplers.KSampler.SAMPLERS, {"default": "er_sde", "tooltip": "HMS v1 only: sampler of the "
                                "calibration runs (er_sde for SFT / Base, euler for turbo models and Bulle d'Encre)."}),
                "hms_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple", "tooltip": "HMS v1 only: scheduler of the "
                                  "calibration runs."}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING", "STRING")
    RETURN_NAMES = ("model", "saved_path", "info")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/MOSS/4 Models"
    DESCRIPTION = "Saves a MOSS-Image MODEL with its merge / LoRA patches baked in, loadable by the stock Load Diffusion Model node."

    def save(self, model, filename_prefix, precision, include_metadata, custom_author="HaDeS", custom_model_title="", rounding="stochastic", recipe="",
             clip=None, hms_steps=25, hms_cfg=2.5, hms_sampler="er_sde", hms_scheduler="simple"):
        hms = precision == HMS
        if hms and clip is None:
            raise ValueError("MOSS Model Saver: HMS v1 calibrates on the model itself and needs the MOSS-Image text encoder: connect clip.")
        # the output path first: a bad name fails now, not after minutes of HMS calibration (audit ed91888 M6)
        full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(model_prefix(filename_prefix), model_save_dir())
        os.makedirs(full_output_folder, exist_ok=True)
        hms_out, hms_modules = {}, set()
        if hms:
            # before the lazy state dict below: sampling after it streamed the weights from disk on every call under dynamic VRAM
            hms_out, hms_modules = self._hms(model, clip, comfy.model_management.get_torch_device(), hms_steps, hms_cfg, hms_sampler,
                                             hms_scheduler)

        # Same path as comfy.sd.save_checkpoint: with dynamic VRAM the patches are applied at cast time and never
        # live in the raw state_dict, so the weights go through the lazy patching casters.
        comfy.model_management.load_models_gpu([model])
        lazy_sd = lazy_state_dict(model)

        quant_device = comfy.model_management.get_torch_device()
        int8 = precision.startswith("int8")
        dtype = torch.float32 if precision == "float32" else torch.bfloat16
        # Preserve matching int8 ConvRot pieces; every other quantized layout is converted with its patches.
        quantized = {k[:-len(".weight")] for k, w in model_weights(model).items() if k.endswith(".weight") and isinstance(w, comfy.quant_ops.QuantizedTensor)}
        preserved = set()
        if int8:
            for module in quantized:
                conf_key = f"{module}.comfy_quant"
                if _INT8_LAYER_LINEAR_RE.match(f"{module}.weight") and conf_key in lazy_sd:
                    conf = json.loads(bytes(lazy_sd[conf_key].to("cpu").tolist()))
                    if all(conf.get(k) == v for k, v in _INT8_QUANT_CONF.items()):
                        preserved.add(module)
        stochastic = rounding == "stochastic" and dtype == torch.bfloat16 and not int8 and not hms
        rounding_used = ("HMS v1 (C1 + GPTQ); other weights nearest" if hms else "stochastic" if stochastic
                         else "none (float32)" if dtype == torch.float32 else "nearest")
        # float32 output: patched weights computed in float32 here; the core's lazy saving applies patches in the model's own
        # dtype (bfloat16), which would round them before they reach the float32 file
        exact = dtype == torch.float32
        # bfloat16 nearest: the weights ComfyUI computes when it samples with these patches: whole in VRAM (classic loading), or
        # with Dynamic VRAM loading, which applies them at each forward pass in the compute dtype (the core's lazy saving follows
        # how much of the model is in VRAM and gave a different file inside a busy server, tools/RESULTS.md)
        live = not stochastic and not exact and not int8
        live_dtype = dynamic_compute_dtype(model) if live else None  # Dynamic VRAM applies LoRAs in the compute dtype

        def baked(pk):
            if live:
                return key_patches_live(key_patches(model, pk), quant_device, pk, live_dtype).to(dtype).cpu().contiguous()
            w32 = key_patches_float(key_patches(model, pk), quant_device, pk)
            return (w32 if exact else stochastic_round_bf16(w32, comfy.utils.string_to_seed(pk))).cpu().contiguous()

        def quantize(k, tensor):
            qt = comfy.quant_ops.QuantizedTensor.from_float(tensor.to(quant_device, torch.bfloat16), "TensorWiseINT8Layout",
                                                           is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256)
            return {**{qk: qv.cpu() for qk, qv in qt.state_dict(k).items()},
                    f"{k[:-len('.weight')]}.comfy_quant": _json_tensor(_INT8_QUANT_CONF)}

        sd = dict(hms_out)
        for k, v in lazy_sd.items():
            module = k.rsplit(".", 1)[0]
            pk = f"diffusion_model.{k}"
            if module in hms_modules:
                continue  # written by HMS: weight, scales, codebook and comfy_quant of the native layout
            # a quantized module's bias is a plain tensor: it takes the normal path below (audit ed91888 A1: it was dropped with the
            # scales, so a checkpoint quantizing video_embedder / time_embedding / modulation saved without their biases)
            if module in quantized - preserved and k != f"{module}.bias":
                if k == f"{module}.weight":
                    if int8 and _INT8_LAYER_LINEAR_RE.match(k):
                        sd.update(quantize(k, key_patches_float(key_patches(model, pk), quant_device, pk)))
                    elif (stochastic or exact) and pk in model.patches:
                        sd[k] = baked(pk)
                    else:
                        sd[k] = key_patches_weight(key_patches(model, pk), quant_device, pk).to(dtype).cpu().contiguous()
                continue  # scales and quantization configuration must belong to the output layout
            if k.endswith("comfy_attention.config"):
                continue  # int8 output gets the Comfy-Org setting below; float output keeps no quantized attention
            if module in preserved:
                sd[k] = v.to("cpu").contiguous()
                continue
            if (stochastic or exact or live) and pk in model.patches:
                sd[k] = baked(pk)
                continue
            tensor = v.to("cpu").contiguous()
            if isinstance(v, LAZY_PIECES) or not torch.is_floating_point(tensor):
                sd[k] = tensor
            elif int8 and _INT8_LAYER_LINEAR_RE.match(k):
                sd.update(quantize(k, tensor))
            else:
                sd[k] = tensor.to(dtype)

        n_layers = count_layers(sd.keys())
        if int8:
            for i in range(n_layers):
                sd[f"layers.{i}.comfy_attention.config"] = _json_tensor(_INT8_ATTENTION_CONF)

        metadata = None
        if include_metadata:
            metadata = {
                "format": "pt",
                "modelspec.architecture": "moss_image",
                "modelspec.sai_model_spec": "1.0.0",
                "modelspec.title": custom_model_title or filename,
                "modelspec.author": custom_author or "HaDeS",
                "hades/precision": precision,
                "hades/rounding": rounding_used,
                "hades/layers": str(n_layers),
                "hades/timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            if hms:
                metadata["hades/quantization"] = moss_hms.recipe_metadata(hms_steps, hms_cfg, hms_sampler, hms_scheduler)
            if recipe.strip():
                metadata["hades/recipe"] = recipe.strip()
        # the free name is created with O_EXCL only now, when the weights are ready: another export to the same folder and prefix
        # (a second ComfyUI) gets the next number instead of replacing this file (audit 0.8.1 #3)
        out_path = reserve_path(lambda i: os.path.join(full_output_folder, f"{filename}_{counter + i:05}_.safetensors"))
        with reserved(out_path):
            write_atomic(out_path, lambda tmp: comfy.utils.save_torch_file(sd, tmp, metadata=metadata))

        size_gb = os.path.getsize(out_path) / 1e9  # decimal GB, as the docs
        info = format_info(f"HaDeS MOSS Model Saver | {os.path.basename(out_path)} | {precision}{', stochastic rounding' if stochastic else ''} | "
                           f"{size_gb:.2f} GB | {n_layers} layers" + (" | recipe saved" if metadata and "hades/recipe" in metadata else "")
                           + (" | recipe NOT saved: include_metadata is off" if recipe.strip() and not include_metadata else ""),
                           "model_saver", saved_path=out_path, precision=precision, n_layers=n_layers, rounding=rounding_used,
                           recipe=bool(metadata and "hades/recipe" in metadata))
        return {"ui": {"saved_path": [out_path], "info": [info]}, "result": (model, out_path, info)}

    @staticmethod
    def hms_precheck(model, clip, device, names):
        """Everything HMS v1 needs, checked before a minute of calibration (audit 0.9.6 F11): a MOSS-Image model, the MOSS-Image
        text encoder, a CUDA device with comfy-kitchen's W4A8 / W6A8 functions, and in every layer the four fused projections
        HMS was measured on, each a multiple of the ConvRot group (256) wide."""
        from comfy.ldm.moss_image.model import MOSSImage
        from comfy.text_encoders.moss_image import MOSSImageTEModel
        dm = model.model.diffusion_model
        if not isinstance(dm, MOSSImage):
            raise ValueError(f"MOSS Model Saver: HMS v1 is for MOSS-Image models; this is {type(dm).__name__}.")
        if not isinstance(getattr(clip, "cond_stage_model", None), MOSSImageTEModel):
            raise ValueError("MOSS Model Saver: HMS v1 calibrates with the MOSS-Image text encoder (Qwen3.5-9B, CLIPLoader type "
                             f"moss_image); the clip connected is {type(getattr(clip, 'cond_stage_model', clip)).__name__}.")
        if getattr(device, "type", str(device)) != "cuda":
            raise ValueError(f"MOSS Model Saver: HMS v1 needs a CUDA GPU (its W4A8 / W6A8 kernels); this ComfyUI runs on {device}.")
        moss_hms._kitchen()  # a clear error when this comfy-kitchen lacks the functions HMS v1 uses
        n_layers = len(dm.layers)
        found = {(int(n.split(".")[1]), n.split(".")[3]) for n in names}
        missing = [f"layers.{i}.proj.{f}" for i in range(n_layers) for f in moss_hms.FAMILIES if (i, f) not in found]
        if missing:
            raise ValueError("MOSS Model Saver: HMS v1 needs the fused layout of the MOSS-Image files (proj.qkv, proj.o, ffn_up_gate, "
                             f"ffn_down in every layer); missing {len(missing)}, first {missing[0]}.")
        state = dm.state_dict(keep_vars=True)
        narrow = [n for n in names if state[f"{n}.weight"].shape[-1] % 256]
        if narrow:
            raise ValueError(f"MOSS Model Saver: HMS v1 needs projection widths in multiples of 256 (ConvRot groups); {narrow[0]} is "
                             f"{state[narrow[0] + '.weight'].shape[-1]} wide.")

    @staticmethod
    def _hms(model, clip, device, steps, cfg, sampler_name, scheduler):
        """HMS v1: calibration runs on the model itself, then every layer projection in its native W4A8 / W6A8 layout (C1 + GPTQ)."""
        names = sorted({m.group(0)[:-len(".weight")] for k in model.model.diffusion_model.state_dict(keep_vars=True)
                        for m in [_HMS_LINEAR_RE.match(k)] if m},
                       key=lambda n: (int(n.split(".")[1]), moss_hms.FAMILIES.index(n.split(".")[3])))
        HaDeSMossModelSaver.hms_precheck(model, clip, device, names)
        n_layers = len(model.model.diffusion_model.layers)
        bar = comfy.utils.ProgressBar(2 * len(moss_hms.PROMPTS) + len(names))
        diagonals, counts, rows = moss_hms.capture(model, clip, steps, cfg, sampler_name, scheduler, n_layers, bar)
        out = {}
        for name in names:
            pk = f"diffusion_model.{name}.weight"
            weight = key_patches_float(key_patches(model, pk), device, pk)
            out.update(moss_hms.quantize_projection(name, weight, diagonals, counts, rows.pop(name), device))
            moss_hms.log.info("HMS: %s quantized", name)
            bar.update(1)
        return out, set(names)


NODE_CLASS_MAPPINGS = {"HaDeSMossModelSaver": HaDeSMossModelSaver}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossModelSaver": "MOSS Model Saver"}
