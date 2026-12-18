import json
import math
import os
import time

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
import folder_paths

from .moss_common import file_sig, format_info

DEFAULT = "depth_anything_v2_vitl_hf.safetensors"
# DINOv2 width -> heads, layers, the four layers the head reads (1-based stages), DPT neck channels, fusion channels, name
ARCH = {
    1024: (16, 24, [5, 12, 18, 24], [256, 512, 1024, 1024], 256, "Large"),
    768: (12, 12, [3, 6, 9, 12], [96, 192, 384, 768], 128, "Base"),
    384: (6, 12, [3, 6, 9, 12], [48, 96, 192, 384], 64, "Small"),
}
INPUT_SIZE, MULTIPLE = 518, 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WEIGHTS_HINT = ("MOSS Depth Map reads Depth Anything V2 in safetensors from models/depth_anything: download model.safetensors "
                "(1.34 GB) from the Hugging Face repo depth-anything/Depth-Anything-V2-Large-hf and save it there as "
                f"{DEFAULT} (Base-hf and Small-hf work too). Nothing is downloaded by the node.")
_MODELS = {}  # file name -> (file identity, model); one model per file, kept on the CPU between runs

if "depth_anything" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("depth_anything", os.path.join(folder_paths.models_dir, "depth_anything"))


def ckpt_list():
    names = [n for n in folder_paths.get_filename_list("depth_anything") if n.lower().endswith(".safetensors")]
    return names or [DEFAULT]


def file_identity(path):
    st = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)


V5_ATTENTION = ((".attention.attention.query.", ".attention.q_proj."), (".attention.attention.key.", ".attention.k_proj."),
                (".attention.attention.value.", ".attention.v_proj."), (".attention.output.dense.", ".attention.o_proj."))


def match_names(sd, target_keys):
    """The Hugging Face files name DINOv2's attention as transformers 4 does; transformers 5 renamed it (q_proj ... o_proj). The
    names follow whichever the installed model uses."""
    if "backbone.encoder.layer.0.attention.q_proj.weight" not in target_keys:
        return sd
    out = {}
    for k, v in sd.items():
        for old, new in V5_ATTENTION:
            k = k.replace(old, new)
        out[k] = v
    return out


def build_model(sd, name):
    """transformers' Depth Anything (a dependency of ComfyUI itself) with a Depth-Anything-V2-*-hf safetensors file; its DINOv2 attention
    scales once (the clean map of tools/RESULTS.md). The size comes from the weights; every weight must match: a missing or extra one is
    an error, not a silent default."""
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config

    cls = sd.get("backbone.embeddings.cls_token")
    hidden = int(cls.shape[-1]) if isinstance(cls, torch.Tensor) else None
    if hidden not in ARCH:
        raise RuntimeError(f"MOSS Depth Map: {name} is not a Depth Anything V2 (transformers / -hf) safetensors file. " + WEIGHTS_HINT)
    heads, layers, out_indices, neck, fusion, _ = ARCH[hidden]
    backbone = Dinov2Config(hidden_size=hidden, num_attention_heads=heads, num_hidden_layers=layers, intermediate_size=4 * hidden,
                            patch_size=MULTIPLE, image_size=INPUT_SIZE, layerscale_value=1.0, out_indices=out_indices,
                            apply_layernorm=True, reshape_hidden_states=False,
                            attn_implementation="sdpa")  # DINOv2's memory-efficient attention (the depth head has none)
    # max_depth left at its default: a relative map is rescaled to 0-255 anyway, and newer transformers accept only an int there
    config = DepthAnythingConfig(backbone_config=backbone, reassemble_hidden_size=hidden, patch_size=MULTIPLE, neck_hidden_sizes=neck,
                                 fusion_hidden_size=fusion, head_hidden_size=32, depth_estimation_type="relative")
    model = DepthAnythingForDepthEstimation(config)
    missing, unexpected = model.load_state_dict(match_names(sd, set(model.state_dict())), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"MOSS Depth Map: {name} does not fit Depth Anything V2 {ARCH[hidden][5]} "
                           f"(missing {list(missing)[:4]}, unexpected {list(unexpected)[:4]}). " + WEIGHTS_HINT)
    return model.eval()


def get_model(name, path):
    """The model for this file, reloaded when the file under that name changes and the old one dropped (audit 0.9.9 M4)."""
    ident = file_identity(path)
    cached = _MODELS.get(name)
    if cached is not None and cached[0] == ident:
        return cached[1]
    _MODELS.pop(name, None)
    model = build_model(comfy.utils.load_torch_file(path, safe_load=True), name)
    _MODELS[name] = (ident, model)
    return model


def multiple_of(x, minimum):
    """Depth Anything V2's resize: the nearest multiple of 14, not below `minimum`."""
    y = int(round(x / MULTIPLE) * MULTIPLE)
    return y if y >= minimum else int(math.ceil(x / MULTIPLE) * MULTIPLE)


def depth_map(model, img, resolution, device):
    """One image (H x W x 3, 0-1) -> its depth map (resolution on the shorter side, 3 channels, near is white), with the original
    pipeline's steps: the shorter side to 518 (multiple of 14, bicubic), ImageNet normalisation, depth back to the image size
    (bilinear), min-max to 0-255 in whole steps, then to the requested size (bicubic up, area down)."""
    h, w = int(img.shape[0]), int(img.shape[1])
    scale = max(INPUT_SIZE / h, INPUT_SIZE / w)
    nh, nw = multiple_of(scale * h, INPUT_SIZE), multiple_of(scale * w, INPUT_SIZE)
    x = img[:, :, :3].permute(2, 0, 1)[None].to(device, torch.float32)
    x = (torch.round(x.clamp(0, 1) * 255) / 255)  # the 8-bit image the original reads
    x = F.interpolate(x, (nh, nw), mode="bicubic", align_corners=False)
    x = (x - torch.tensor(MEAN, device=device)[:, None, None]) / torch.tensor(STD, device=device)[:, None, None]
    depth = model(pixel_values=x).predicted_depth
    depth = F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=True)[0, 0]
    if not torch.isfinite(depth).all():
        raise ValueError("HaDeS MOSS Depth Map: the depth model returned values that are not numbers (NaN / inf); check the "
                         "checkpoint and the image")
    span = depth.max() - depth.min()
    # a flat prediction has no near or far: a neutral mid-grey map instead of 0 / 0 (audit 1.0.4 M4)
    depth = torch.full_like(depth, 128.0) if span <= 0 else ((depth - depth.min()) / span * 255.0).floor()
    k = float(resolution) / float(min(h, w))
    th, tw = int(round(h * k)), int(round(w * k))
    if (th, tw) != (h, w):
        mode = {"mode": "bicubic", "align_corners": False} if k > 1 else {"mode": "area"}
        depth = F.interpolate(depth[None, None], (th, tw), **mode)[0, 0]
    depth = torch.round(depth).clamp(0, 255) / 255.0
    return depth[:, :, None].expand(-1, -1, 3).float().cpu()


class HaDeSMossDepthMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The photo or render whose pose you want to keep."}),
                "ckpt_name": (ckpt_list(), {"default": DEFAULT if DEFAULT in ckpt_list() else ckpt_list()[0], "tooltip": "Depth Anything V2 in safetensors, from models/depth_anything: "
                                            "model.safetensors of depth-anything/Depth-Anything-V2-Large-hf (the one measured), saved as "
                                            f"{DEFAULT}. The Base-hf and Small-hf files work too."}),
                "resolution": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 64,
                                       "tooltip": "Size of the map's shorter side. The model itself reads the image at 518 px on its shorter "
                                                  "side whatever this value; 1024 is the measured setting."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("depth_map", "info")
    FUNCTION = "make"
    CATEGORY = "HaDeS/MOSS/2 Fix and Guide"
    DESCRIPTION = ("A depth map for MOSS Control (near is white) with Depth Anything V2, its attention scaled once (comfyui_controlnet_aux "
                   "1.1.6's own node scales it twice and gives a blur with no outline on this install). transformers' model (installed "
                   "with ComfyUI) with the safetensors weights in models/depth_anything; nothing is downloaded.")

    @classmethod
    def IS_CHANGED(cls, ckpt_name=None, **kwargs):
        """The checkpoint's [size, mtime]: a file replaced under the same name makes the map again (audit 1.0.4 M5)."""
        return json.dumps(file_sig("depth_anything", ckpt_name) if isinstance(ckpt_name, str) else None)

    def make(self, image, ckpt_name, resolution):
        path = folder_paths.get_full_path("depth_anything", ckpt_name) if str(ckpt_name).lower().endswith(".safetensors") else None
        if path is None:
            raise RuntimeError(f"MOSS Depth Map: {ckpt_name} not found in models/depth_anything. " + WEIGHTS_HINT)
        device = comfy.model_management.get_torch_device()
        start = time.perf_counter()
        model = get_model(ckpt_name, path)
        # room on the GPU for the weights (float32) and the activations, as ComfyUI's loaders make (audit ed91888 M12)
        need = sum(p.numel() * p.element_size() for p in model.parameters()) * 2 if hasattr(model, "parameters") else 0
        if need:
            comfy.model_management.free_memory(need, device)
        try:
            model.to(device)  # inside: a move that fails half way still sends every weight back to RAM (audit 38b8f4f M5)
            with torch.no_grad():
                maps = [depth_map(model, img, int(resolution), device) for img in image]
        finally:
            model.to("cpu")
            comfy.model_management.soft_empty_cache()
        seconds = time.perf_counter() - start
        out = torch.stack(maps)
        h, w = int(out.shape[1]), int(out.shape[2])
        text = (f"HaDeS MOSS Depth Map | {ckpt_name} | {len(maps)} image(s) | {w} x {h} | {seconds:.1f} s\n"
                "Attention scaled once (comfyui_controlnet_aux's own node scales it twice on this install). Near is white.")
        info = format_info(text, "depth_map", ckpt=ckpt_name, resolution=int(resolution), images=len(maps), width=w, height=h,
                           attention="single scale")
        return (out, info)


NODE_CLASS_MAPPINGS = {"HaDeSMossDepthMap": HaDeSMossDepthMap}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossDepthMap": "MOSS Depth Map"}
