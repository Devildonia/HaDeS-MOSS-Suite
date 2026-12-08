import json
import copy
import logging
import weakref

import torch

import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths
import latent_preview
import nodes
from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple

from .moss_common import file_sig, format_info, parse_info_meta
from .moss_lora_nodes import load_lora_patches

# single block, start / end of the negative-pass skip; "Base template" is SkipLayerGuidanceDiTSimple as the official
# image_moss_image_base_t2i workflow sets it
SLG_MODES = {
    "off": None,
    "block 22, first half (Base template)": ("22", 0.0, 0.5),
    "block 22, all steps": ("22", 0.0, 1.0),
}


# widgets that name the file a model loader reads, and the models folder it is read from
MODEL_FILE_WIDGETS = {"unet_name": "diffusion_models", "ckpt_name": "checkpoints"}


def model_files(prompt, node_id, input_name="model"):
    """The model files feeding a node's MODEL input, found by walking up the workflow (`prompt`, the API graph) through the nodes
    that output MODEL (LoRA nodes, mergers, patches) to the loaders that read a file: [{"file", "folder"}] in graph order, without
    repeats. One entry for a model loaded from one file; several for a merge made in the workflow; [] when it cannot be told."""
    node = (prompt or {}).get(str(node_id))
    if node is None:
        return []
    out, seen, visited = [], set(), set()

    def walk(link, depth):
        if not (isinstance(link, list) and len(link) == 2) or depth > 64:
            return
        # each node output is walked once: mergers that reuse one branch in both inputs no longer double the work at every
        # level (audit 1.0.5 #9)
        if (str(link[0]), link[1]) in visited:
            return
        visited.add((str(link[0]), link[1]))
        src = (prompt or {}).get(str(link[0]))
        if src is None:
            return
        types = getattr(nodes.NODE_CLASS_MAPPINGS.get(src.get("class_type")), "RETURN_TYPES", None)
        if isinstance(types, (tuple, list)) and (not isinstance(link[1], int) or link[1] >= len(types) or types[link[1]] != "MODEL"):
            return  # only what produces the MODEL (a CLIP, a latent or an image from the same node is not the model)
        inputs = src.get("inputs", {})
        for widget, folder in MODEL_FILE_WIDGETS.items():
            if isinstance(inputs.get(widget), str):
                # one source per folder and file: checkpoints/a and diffusion_models/a are two files (audit 1.0.4 M7)
                if (folder, inputs[widget]) not in seen:
                    seen.add((folder, inputs[widget]))
                    sig = file_sig(folder, inputs[widget])
                    out.append({"file": inputs[widget], "folder": folder, **({"sig": sig} if sig else {})})
                return
        for value in inputs.values():
            walk(value, depth + 1)

    walk(node.get("inputs", {}).get(input_name), 0)
    return out


# the signature each file had the first time a sampler saw the loaded model it is part of: ComfyUI keeps a loaded model cached by
# its loader's inputs, so a file replaced under the same name afterwards is not what samples, and the signature read from disk at
# report time would name the replacement (audit 1.0.4 M1). Weak keys: the entry goes with the loaded model.
_LOADED_SIGS = weakref.WeakKeyDictionary()


def anchor_sigs(model, files):
    """files (model_files' entries) with each signature replaced by the one recorded when this loaded model was first sampled; a
    file seen for the first time is recorded now. The Image Saver then finds the file on disk changed and writes no hash."""
    base = getattr(model, "model", None)
    try:
        sigs = _LOADED_SIGS.setdefault(base, {})
    except TypeError:  # not weak-referenceable: nothing to anchor to
        return files
    for f in files:
        key = (f.get("folder"), f.get("file"))
        if key in sigs:
            if sigs[key] is None:
                f.pop("sig", None)
            else:
                f["sig"] = sigs[key]
        else:
            sigs[key] = f.get("sig")
    return files


def _number(value, default):
    """A widget's number from the API graph, or None when it is a link ([node id, output]) whose value is not in the graph."""
    if isinstance(value, list):
        return None
    try:
        return float(default if value is None else value)
    except (TypeError, ValueError):
        return None


def model_loras(prompt, node_id, input_name="model"):
    """The LoRA files applied on the way to a node's MODEL input (Multi-LoRA rows switched on with a strength, LoRA loaders and
    LoRA Block Weight), found by walking up the workflow like model_files: Suite Telemetry pairs a Multi-LoRA's few-step LoRA only
    with the KSampler that sampled it (audit 0.9.9 M2). None when there is no workflow to read."""
    if not prompt or str(node_id) not in prompt:
        return None
    out, seen = [], set()

    def add(name):
        if isinstance(name, str) and name and name not in out:
            out.append(name)

    def walk(link, depth):
        if not (isinstance(link, list) and len(link) == 2) or depth > 64 or (str(link[0]), link[1]) in seen:
            return
        seen.add((str(link[0]), link[1]))
        src = prompt.get(str(link[0]))
        if src is None:
            return
        types = getattr(nodes.NODE_CLASS_MAPPINGS.get(src.get("class_type")), "RETURN_TYPES", None)
        if isinstance(types, (tuple, list)) and (not isinstance(link[1], int) or link[1] >= len(types) or types[link[1]] != "MODEL"):
            return
        inputs = src.get("inputs", {})
        if src.get("class_type") == "HaDeSMossMultiLora" and inputs.get("enabled", True) is not False:
            try:
                rows = json.loads(inputs.get("loras") or "[]")
            except (TypeError, ValueError):
                rows = []
            for r in rows if isinstance(rows, list) else []:
                if isinstance(r, dict) and r.get("on", True) and _number(r.get("strength"), 1.0) != 0.0:
                    add(r.get("name"))
        elif "lora_name" in inputs and _number(inputs.get("strength_model"), 1.0) != 0.0:
            # a strength wired from another node (a link) is unknown here: counted as applied (audit 1.0.4 A1)
            add(inputs.get("lora_name"))
        for value in inputs.values():
            walk(value, depth + 1)

    walk(prompt[str(node_id)].get("inputs", {}).get(input_name), 0)
    return out


EMBEDDER_KEY = "diffusion_model.video_embedder.weight"


def embedder_width(model):
    """Input channels MOSS-Image's video_embedder will have when this model samples: its own weight's, or a control adapter's
    widened weight still pending as a patch (the adapter loads as a LoRA whose set / diff patch replaces the embedder). A patch at
    strength 0 is not applied. None when the model has no video_embedder (not MOSS-Image)."""
    emb = getattr(getattr(getattr(model, "model", None), "diffusion_model", None), "video_embedder", None)
    weight = getattr(emb, "weight", None)
    if weight is None or weight.ndim != 2:
        return None
    width = int(weight.shape[1])
    for patch in getattr(model, "patches", {}).get(EMBEDDER_KEY, []):
        data = patch[1] if len(patch) > 1 else None
        if patch[0] == 0 or not (isinstance(data, tuple) and len(data) > 1 and data[0] in ("set", "diff")):
            continue
        t = data[1][0] if isinstance(data[1], (tuple, list)) and data[1] else None
        if isinstance(t, torch.Tensor) and t.ndim == 2:
            width = max(width, int(t.shape[1]))
    return width


def check_control_adapter(model, positive, negative):
    """MOSS Control adds its maps as concat_latent_image; without the control adapter (a 128-channel video_embedder) ComfyUI's
    MOSS-Image drops them and samples as if there were no control, with no error (audit 0.9.9 M1). Stop with the cause instead."""
    extra = 0
    for c in list(positive or []) + list(negative or []):
        opts = c[1] if isinstance(c, (list, tuple)) and len(c) > 1 and isinstance(c[1], dict) else {}
        if isinstance(opts.get("concat_latent_image"), torch.Tensor):
            extra = max(extra, int(opts["concat_latent_image"].shape[1]))
    width = embedder_width(model)
    if extra and width is not None and width < 128 + extra:
        raise ValueError(f"HaDeS MOSS KSampler: the conditioning carries a control map ({extra} channels, from MOSS Control), but the model's "
                         f"video_embedder takes {width} channels, so the map would be ignored. Load the control adapter "
                         "(e.g. moss-color-depth-control) at strength 1.0 on this model, in a Multi-LoRA or a LoRA loader.")


def with_shift(model, shift):
    """The model with its own sampling object at another shift (multiplier and type kept); unchanged when shift is 0 or equal."""
    ms = model.get_model_object("model_sampling")
    if shift <= 0.0 or abs(float(ms.shift) - shift) < 1e-4:
        return model
    m = model.clone()
    new_ms = copy.deepcopy(ms)
    new_ms.set_parameters(shift=shift, multiplier=float(ms.multiplier))
    m.add_object_patch("model_sampling", new_ms)
    return m


DENOISE_CORE, DENOISE_EXACT = "steps / denoise (core)", "exact"


def core_schedule_steps(steps, denoise):
    """The schedule ComfyUI builds for denoise < 1 (comfy/samplers.py, KSampler.set_steps): int(steps / denoise) steps, of which the
    last `steps` run. At few steps many denoise values give the same schedule, and one that rounds to `steps` starts from pure noise."""
    return steps if denoise > 0.9999 else int(steps / denoise)


def full_sigmas(model_sampling, sampler_name, scheduler, steps):
    """KSampler.calculate_sigmas without a model patcher (some samplers drop the penultimate sigma)."""
    discard = sampler_name in comfy.samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS
    sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps + 1 if discard else steps).cpu()
    return torch.cat([sigmas[:-2], sigmas[-1:]]) if discard else sigmas


def percent_of_sigma(model_sampling, sigma):
    """The inverse of model_sampling.percent_to_sigma (decreasing in percent), by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float(model_sampling.percent_to_sigma(mid)) > sigma:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_sigmas(model_sampling, sampler_name, scheduler, steps, denoise):
    """`steps` steps from the point `denoise` of the model's own noise-time axis (percent_to_sigma(1 - denoise)) down to 0, with the
    scheduler's spacing: its full schedule with every sigma moved from time t to denoise * t. Equals the full schedule at denoise 1 and
    is what the core's int(steps / denoise) tends to as steps grow, but continuous at few steps."""
    sigmas = full_sigmas(model_sampling, sampler_name, scheduler, steps)
    out = [float(model_sampling.percent_to_sigma(1.0 - denoise * (1.0 - percent_of_sigma(model_sampling, float(s))))) if s > 0 else 0.0
           for s in sigmas]
    return torch.tensor(out, dtype=sigmas.dtype)


START_SIGMA_MAX_SCHEDULE = 4096


def core_sigmas(model_sampling, sampler_name, scheduler, steps, denoise):
    """The schedule ComfyUI's KSampler runs at this denoise (KSampler.set_steps: the full schedule's last steps + 1 sigmas, a slice,
    so shorter when the scheduler merged repeated sigmas, as beta does at high step counts); None when the core schedule is too
    large to build a second time for the report (audit 0.9.9 B5)."""
    if core_schedule_steps(steps, denoise) > START_SIGMA_MAX_SCHEDULE:
        return None
    return full_sigmas(model_sampling, sampler_name, scheduler, core_schedule_steps(steps, denoise))[-(steps + 1):]


def run_schedule(model_sampling, sampler_name, scheduler, steps, denoise):
    """(start sigma, steps run) of the core's own schedule: the steps actually run come from that schedule, not from the steps
    asked for (None, steps) when the schedule is not rebuilt."""
    sig = core_sigmas(model_sampling, sampler_name, scheduler, steps, denoise)
    return (None, steps) if sig is None else (float(sig[0]), len(sig) - 1)


def report_safely(fn, fallback, what):
    """fn() for the info report, or fallback with a console warning: the report never throws away an image already sampled
    (audit 1.0.4 A1 / A2)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - any failure of the report, never of the sampling
        logging.warning(f"HaDeS MOSS: {what} could not be recorded in the info ({type(e).__name__}: {e}); the image is kept")
        return fallback


def start_sigma(model_sampling, sampler_name, scheduler, steps, denoise, mode):
    """The first sigma the sampler runs from, in either mode (exact: the first sigma of exact_sigmas, which is below the
    requested point when the scheduler's own schedule starts below sigma max, e.g. ddim_uniform)."""
    if mode == DENOISE_EXACT and 0.0 < denoise < 0.9999:
        return float(exact_sigmas(model_sampling, sampler_name, scheduler, steps, denoise)[0])
    sig = core_sigmas(model_sampling, sampler_name, scheduler, steps, denoise)
    return None if sig is None else float(sig[0])  # the slice, never an index past a shortened schedule (audit 1.0.4 A2)


def ksample_sigmas(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, sigmas):
    """nodes.common_ksampler with an explicit sigma schedule."""
    latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"], latent.get("downscale_ratio_spacial", None),
                                                          latent.get("downscale_ratio_temporal", None))
    noise = comfy.sample.prepare_noise(latent_image, seed, latent.get("batch_index"))
    samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, noise_mask=latent.get("noise_mask"),
                                  sigmas=sigmas, callback=latent_preview.prepare_callback(model, steps),
                                  disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


# the settings the turbo LoRAs were trained and measured at (tools/RESULTS.md, "Our own few-step LoRA"); the node's defaults
TURBO_SETTINGS = {"steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}


class HaDeSMossTurbo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_name": (folder_paths.get_filename_list("loras"), {
                    "tooltip": "A few-step MOSS-Image LoRA, e.g. HaDeS MOSS Turbo, Turbo Diverse or Turbo 8-steps (Hugging Face), measured on SFT "
                               "at CFG 1, euler / simple, strength 1.0. At 4 steps Turbo held text best (layout JSON 6 / 6, 16:9 poster 3 / 3) "
                               "and Turbo Diverse kept SFT's spread of faces on an open prompt; Turbo 8-steps at 8 steps beat akhaliq's 4-step "
                               "LoRA 18 to 5 in blind pairs and matched lodestones' Base / Kromoss 8-step LoRA run on SFT up to 1024 (tools/RESULTS.md)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                                       "tooltip": "1.0 is the only strength measured. 0 applies nothing: the KSampler then uses its own settings."}),
                "steps": ("INT", {"default": TURBO_SETTINGS["steps"], "min": 1, "max": 50,
                                  "tooltip": "4 for Turbo and Turbo Diverse, 8 for Turbo 8-steps: the counts measured. At 1024 Turbo and "
                                             "Turbo Diverse give 6-10% less colour than SFT at 4 steps (6-14% at 2048) and are back near it at 8 (only colour measured "
                                             "at 8 for them). Other counts run, their quality is untested (tools/RESULTS.md)."}),
            },
            "optional": {
                "cfg": ("FLOAT", {"default": TURBO_SETTINGS["cfg"], "min": 1.0, "max": 6.0, "step": 0.05, "round": 0.01,
                                  "tooltip": "1.0 is what the turbo LoRAs were trained at. Above 1 the negative prompt takes part and each step runs "
                                             "the model twice (about 1.9x the time). Measured with one seed per prompt: Turbo 8-steps at 1.5 rendered "
                                             "10 hard prompts on SFT and Base without burning; on a merge with a turbo baked in, 1.25-1.5 brought back "
                                             "prompt details lost at 1.0, saturation rose with every step and 2.5 looked overdone; texture-heavy "
                                             "prompts looked better at 1.0-1.2 (tools/RESULTS.md, \"Turbo LoRAs above CFG 1\"). Up to 6 for LoRAs made for CFG "
                                             "above 1, such as Turbo Faithful (its recipe is CFG 2, the advanced examples use 3); above 3 is untested."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": TURBO_SETTINGS["sampler_name"],
                                                                    "tooltip": "euler: what the turbo LoRAs were trained and measured with; er_sde was used in the CFG runs above."}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": TURBO_SETTINGS["scheduler"],
                                                                   "tooltip": "simple: what the turbo LoRAs were trained and measured with."}),
                # last, so saved workflows keep their widget order
                "enabled": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                                        "tooltip": "off: the KSampler applies no turbo and samples with its own steps, CFG, sampler, scheduler and "
                                                   "SLG, as if the cable were unplugged; this node keeps its settings for when it is switched back on. "
                                                   "Strength 0 does the same."}),
            },
        }

    RETURN_TYPES = ("MOSS_TURBO", "STRING")
    RETURN_NAMES = ("turbo", "info")
    FUNCTION = "pick"
    CATEGORY = "HaDeS/MOSS Samplers"
    DESCRIPTION = ("Few-step LoRA for the MOSS KSampler's turbo input: the KSampler applies it to its model and samples at this node's "
                   "steps, CFG, sampler and scheduler (by default the settings the LoRAs were trained at: 4 steps, CFG 1, euler / simple), "
                   "whatever its own widgets say. Switched off (enabled), the KSampler uses its own settings.")

    @classmethod
    def IS_CHANGED(cls, lora_name=None, **kwargs):
        """The LoRA file's [size, mtime]: a turbo replaced under the same name makes the KSampler sample again (audit 1.0.4 M5)."""
        return json.dumps(file_sig("loras", lora_name) if isinstance(lora_name, str) else None)

    def pick(self, lora_name, strength, steps=TURBO_SETTINGS["steps"], cfg=TURBO_SETTINGS["cfg"], sampler_name=TURBO_SETTINGS["sampler_name"],
             scheduler=TURBO_SETTINGS["scheduler"], enabled=True):
        state = "" if enabled else " | off: the KSampler uses its own settings"
        info = format_info(f"HaDeS MOSS Turbo LoRA | {lora_name} | strength {float(strength):g} | {int(steps)} steps, CFG {float(cfg):g}, "
                           f"{sampler_name} / {scheduler}{state}", "turbo", lora=lora_name, strength=float(strength), steps=int(steps),
                           cfg=float(cfg), sampler=sampler_name, scheduler=scheduler, enabled=bool(enabled))
        return ({"lora_name": lora_name, "strength": float(strength), "steps": int(steps), "cfg": float(cfg), "sampler_name": sampler_name,
                 "scheduler": scheduler, "enabled": bool(enabled)}, info)


class HaDeSMossKSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 200,
                                  "tooltip": "25 as in the official templates. Measured with euler, 25 steps render nearly the 60-step image with any scheduler, "
                                             "and euler / beta does so at 15 (tools/RESULTS.md)."}),
                "cfg": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 20.0, "step": 0.1, "round": 0.01, "tooltip": "2.5 as in the official templates."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "er_sde",
                                                                    "tooltip": "er_sde as in the official templates. It is stochastic: the same seed gives another image than euler, "
                                                                               "equally clean in tests; which looks better is not measured."}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Below 1, how much of the input latent is redrawn. With denoise_mode steps / denoise (core) ComfyUI "
                                                 "builds int(steps / denoise) steps and runs the last ones, so at few steps it moves in jumps: at 4 "
                                                 "steps 0.7 and 0.8 give the same image and 0.9 starts from pure noise (the input is ignored). info "
                                                 "and Suite Telemetry show the start sigma actually used."}),
                "flow_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                         "tooltip": "0 keeps the model's own shift (5.0). Measured from 768 to 2048 px, 5.0 stays clean at every size and raising it "
                                                    "changes the image less than a new seed (tools/RESULTS.md)."}),
                "slg": (list(SLG_MODES), {"default": "off",
                                          "tooltip": "Skip-layer guidance on the negative pass. Measured on SFT and Base, block 22 did not change text accuracy "
                                                     "(both models spelled every test string right without it); on photos it changed details, "
                                                     "and on Base one face entirely (tools/RESULTS.md)."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Optional: also decode the result. Needed when the image output is connected."}),
                "denoise_mode": ([DENOISE_CORE, DENOISE_EXACT], {"default": DENOISE_CORE, "tooltip":
                    "steps / denoise (core): the stock KSampler's schedule. exact: denoise is a point on the model's noise-time axis and every "
                    "step runs from there (start sigma = percent_to_sigma(1 - denoise), the scheduler's spacing kept), so it is continuous at few "
                    "steps; at denoise 1 both are the same. Measured on img2img with Turbo v1.0 at 4 and 8 steps (four inputs, tools/RESULTS.md): "
                    "up to 0.5 both modes give the same image; above it exact rose smoothly with every 0.1, where core repeated 0.7 at 0.8 "
                    "(4 steps) and ignored the input at 0.9 (4 and 8 steps); exact 0.9 (sigma 0.978) kept a poster's layout and text, "
                    "photographs became new scenes."}),
                "turbo": ("MOSS_TURBO", {"tooltip": "Optional: a MOSS Turbo LoRA. When connected, the LoRA is applied to the model and the KSampler "
                                                    "samples with SLG off and the turbo node's steps, CFG, sampler and scheduler (4, 1, euler / simple "
                                                    "by default), ignoring those widgets (unless the turbo node is switched off or at strength 0); "
                                                    "seed, denoise and flow_shift still apply. Measured at 4 or 8 steps, denoise 1.0 (Turbo 8-steps also at "
                                                    "0.25 / 0.40 on a 2x-upscaled image) and the model's shift 5.0 (tools/RESULTS.md)."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "STRING")
    RETURN_NAMES = ("latent", "image", "info")
    FUNCTION = "sample"
    CATEGORY = "HaDeS/MOSS Samplers"
    DESCRIPTION = "KSampler with the official MOSS-Image settings as defaults, optional shift and SLG, optional decode, and the settings used in info."

    def sample(self, model, positive, negative, latent_image, seed, steps, cfg, sampler_name, scheduler, denoise, flow_shift, slg, vae=None,
               turbo=None, prompt=None, unique_id=None, denoise_mode=DENOISE_CORE):
        # the image output connected without a VAE would reach the next node as None; say so here instead
        if vae is None and any(v == [str(unique_id), 1] for node in (prompt or {}).values() for v in node.get("inputs", {}).values()):
            raise ValueError("HaDeS MOSS KSampler: the image output is connected but no VAE is; connect the VAE input to decode.")
        if turbo is not None and (turbo["strength"] == 0.0 or not turbo.get("enabled", True)):
            turbo = None  # switched off or strength 0 applies nothing: sample with this node's own settings and record no turbo
        if turbo is not None:  # the stock LoraLoaderModelOnly path, then the settings the LoRA was trained at
            # the core loads a LoRA for another model as nothing, with only a console warning; the few-step settings would then
            # run on the untouched model and the metadata would name a turbo that was never applied
            load_lora_patches(turbo["lora_name"], model)
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, turbo["lora_name"], turbo["strength"])[0]
            steps, cfg, sampler_name, scheduler, slg = turbo["steps"], turbo["cfg"], turbo["sampler_name"], turbo["scheduler"], "off"
        check_control_adapter(model, positive, negative)
        m = with_shift(model, flow_shift)
        if SLG_MODES[slg] is not None:
            layers, start, end = SLG_MODES[slg]
            m = SkipLayerGuidanceDiTSimple.execute(m, start, end, double_layers="", single_layers=layers).args[0]
        ms = m.get_model_object("model_sampling")
        exact = denoise_mode == DENOISE_EXACT and 0.0 < denoise < 0.9999
        if exact:
            # the reported start sigma and step count come from the schedule actually handed to the sampler
            sig = exact_sigmas(ms, sampler_name, scheduler, steps, denoise)
            out = ksample_sigmas(m, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, sig)
            sigma0, ran = float(sig[0]), len(sig) - 1
        else:
            out = nodes.common_ksampler(m, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=denoise)[0]
            sigma0, ran = (0.0, 0) if denoise <= 0.0 else report_safely(lambda: run_schedule(ms, sampler_name, scheduler, steps, denoise),
                                                                         (None, steps), "the start sigma")
        image = vae.decode(out["samples"]) if vae is not None else None
        if image is not None and image.ndim == 5:  # video-shaped VAE output
            image = image.reshape(-1, *image.shape[-3:])
        shift = float(ms.shift)
        h, w = out["samples"].shape[-2] * 16, out["samples"].shape[-1] * 16
        text = (f"HaDeS MOSS KSampler | {w}x{h} | {sampler_name} / {scheduler} | {steps} steps | CFG {cfg:.2f} | shift {shift:g} | "
                f"denoise {denoise:.2f}{' exact' if exact else ''} (start sigma {'not computed' if sigma0 is None else f'{sigma0:.3f}'}) | SLG {slg} | seed {seed}")
        extra = {"denoise_mode": "exact" if exact else "core", "start_sigma": None if sigma0 is None else round(sigma0, 4)}
        if ran != steps:
            extra["steps_run"] = ran  # e.g. a scheduler that merges duplicate sigmas, or denoise 0 (the latent passes through)
        if not exact and 0.0 < denoise < 0.9999:
            extra["schedule_steps"] = core_schedule_steps(steps, denoise)
        if turbo is not None:
            text += f" | turbo {turbo['lora_name']} x {turbo['strength']:g}"
            extra.update(turbo=turbo["lora_name"], turbo_strength=turbo["strength"], turbo_sig=file_sig("loras", turbo["lora_name"]))
        files = report_safely(lambda: anchor_sigs(model, model_files(prompt, unique_id)), [], "the model files")
        if files:  # the files this model comes from, for the Image Saver's Model field (a merge made here lists its sources)
            extra["model_files"] = files
            text += " | model " + " + ".join(f["file"] for f in files)
        used = report_safely(lambda: model_loras(prompt, unique_id), None, "the LoRAs")
        if used is not None:  # the LoRAs this KSampler's model carries, so Telemetry checks each stage against its own LoRAs
            extra["model_loras"] = used
        return (out, image, format_info(text, "ksampler", width=w, height=h, steps=int(steps), cfg=float(cfg), flow_shift=shift,
                                        sampler=sampler_name, scheduler=scheduler, seed=int(seed), denoise=float(denoise), slg=slg, **extra))


class HaDeSMossSamplerMetadata:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"info": ("STRING", {"forceInput": True, "tooltip": "info output of a MOSS KSampler."})}}

    RETURN_TYPES = ("INT", "INT", "FLOAT", "STRING", "STRING", "FLOAT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "flow_shift", "turbo", "info")
    OUTPUT_TOOLTIPS = ("", "", "", "", "", "", "", "The turbo LoRA file and strength when the KSampler had one (e.g. "
                                                                 "\"HaDeS-MOSS-Turbo-v0.6.safetensors:1\"), empty otherwise.",
                       "The values read, for Suite Telemetry.")
    FUNCTION = "read"
    CATEGORY = "HaDeS/MOSS Samplers"
    DESCRIPTION = "The settings a MOSS KSampler actually sampled with, read from its info output, for image-saver metadata (turbo LoRA included)."

    def read(self, info):
        meta = parse_info_meta(info)
        if meta is None or meta.get("node") != "ksampler":
            raise ValueError("HaDeS MOSS Sampler Metadata needs the info output of a MOSS KSampler.")
        turbo = f"{meta['turbo']}:{meta.get('turbo_strength', 1.0):g}" if meta.get("turbo") else ""
        values = (meta["seed"], meta["steps"], meta["cfg"], meta["sampler"], meta["scheduler"], meta["denoise"], meta["flow_shift"], turbo)
        info = format_info(f"HaDeS MOSS Sampler Metadata | seed {values[0]} | {values[1]} steps, CFG {values[2]:g}, {values[3]} / {values[4]}"
                           + (f" | turbo {turbo}" if turbo else ""), "sampler_metadata",
                           **dict(zip(("seed", "steps", "cfg", "sampler", "scheduler", "denoise", "flow_shift", "turbo"), values)))
        return {"ui": {"settings": [list(values)]}, "result": values + (info,)}


# MOSS Draft Preview: the drafts measured against each kind of final (tools/RESULTS.md, "Draft preview")
FAITHFUL_FILE = "HaDeS-MOSS-Turbo-Faithful-8steps-v0.1.safetensors"
FAITHFUL_URL = "https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo"
DRAFT_AUTO = "auto (Turbo Faithful v0.1)"
FINAL_25, FINAL_TURBO = "25-step final (Base / SFT)", "turbo final"
DRAFT_SETTINGS = {FINAL_25: {"cfg": 2.0, "shift": 9.0}, FINAL_TURBO: {"cfg": 1.0, "shift": 0.0}}


def find_faithful(names):
    """The Turbo Faithful file in models/loras, in any subfolder; None when it is not there."""
    for n in names:
        if n.replace("\\", "/").rsplit("/", 1)[-1] == FAITHFUL_FILE:
            return n
    return None


class HaDeSMossDraftPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model the final image is sampled with (the same cable as the KSampler's)."}),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT", {"tooltip": "The final's latent (e.g. from MOSS Latent): the draft is drawn at the final's size. "
                                                       "A 512 draft of a 1024 final was another picture, even with the same seed (tools/RESULTS.md)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                                 "tooltip": "Use the final KSampler's seed (convert both to inputs and link one seed): the draft predicts "
                                            "the final for that seed."}),
                "final": ([FINAL_25, FINAL_TURBO], {"default": FINAL_25, "tooltip":
                    "How the final is made. 25-step final (Base / SFT): the model alone at 25 steps; the draft applies Turbo Faithful v0.1 "
                    "inside this node only, CFG 2, shift 9. Measured on Base and SFT (12 prompts x 2 seeds, 1024): at 4 steps it kept the "
                    "final's composition best of the drafts tried, about 4-6 times faster than the final on an RTX 5090. "
                    "turbo final: the model already carries a turbo (a turbo LoRA or a merge with one baked in); the draft is that model at "
                    "CFG 1 and its own shift. Measured with Turbo 8-steps v1.0 on Base: 4 steps kept the 8-step final's composition "
                    "(tools/RESULTS.md, \"Draft preview\")."}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 8, "tooltip":
                    "4: the measured best for both kinds of final. 2-3 are faster and further from the final."}),
            },
            "optional": {
                "draft_lora": ([DRAFT_AUTO] + folder_paths.get_filename_list("loras"), {"default": DRAFT_AUTO, "tooltip":
                    "25-step final only: the LoRA the draft applies. auto finds HaDeS-MOSS-Turbo-Faithful-8steps-v0.1 in models/loras "
                    f"(download it from {FAITHFUL_URL}). Another LoRA runs at the same settings; it is not measured."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "draft"
    CATEGORY = "HaDeS/MOSS Samplers"
    DESCRIPTION = ("A rough, fast preview of the final image, drawn at the final's size with the final's seed and conditioning: blurrier "
                   "and darker, with the final's framing, people, objects and lettering in place. Connect its image to a Preview Image; it "
                   "does not change the model the final is sampled with.")

    @classmethod
    def IS_CHANGED(cls, final=None, draft_lora=DRAFT_AUTO, **kwargs):
        """The draft LoRA this run would use (auto resolved now) and its [size, mtime] (audit 1.0.4 M5)."""
        if final != FINAL_25:
            return ""
        lora = find_faithful(folder_paths.get_filename_list("loras")) if draft_lora == DRAFT_AUTO else draft_lora
        return json.dumps([lora, file_sig("loras", lora) if isinstance(lora, str) else None])

    def draft(self, model, vae, positive, negative, latent_image, seed, final, steps, draft_lora=DRAFT_AUTO):
        settings = DRAFT_SETTINGS[final]
        lora = None
        if final == FINAL_25:
            lora = find_faithful(folder_paths.get_filename_list("loras")) if draft_lora == DRAFT_AUTO else draft_lora
            if lora is None:
                raise ValueError(f"HaDeS MOSS Draft Preview: {FAITHFUL_FILE} is not in models/loras. Download it from {FAITHFUL_URL} "
                                 "(the draft for a 25-step final needs it), or set final to 'turbo final' if your model already carries a turbo.")
            load_lora_patches(lora, model)  # a LoRA for another model is an error here, not a silent no-op
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora, 1.0)[0]
        check_control_adapter(model, positive, negative)
        m = with_shift(model, settings["shift"])
        out = nodes.common_ksampler(m, seed, steps, settings["cfg"], "euler", "simple", positive, negative, latent_image, denoise=1.0)[0]
        image = vae.decode(out["samples"])
        if image.ndim == 5:
            image = image.reshape(-1, *image.shape[-3:])
        shift = float(m.get_model_object("model_sampling").shift)
        h, w = out["samples"].shape[-2] * 16, out["samples"].shape[-1] * 16
        text = (f"HaDeS MOSS Draft Preview | {final} | {w}x{h} | euler / simple | {steps} steps | CFG {settings['cfg']:g} | shift {shift:g} | "
                f"seed {seed}" + (f" | draft LoRA {lora}" if lora else ""))
        return (image, format_info(text, "draft_preview", final=final, width=w, height=h, steps=int(steps), cfg=settings["cfg"],
                                   flow_shift=shift, seed=int(seed), draft_lora=lora))


NODE_CLASS_MAPPINGS = {"HaDeSMossKSampler": HaDeSMossKSampler, "HaDeSMossTurbo": HaDeSMossTurbo, "HaDeSMossSamplerMetadata": HaDeSMossSamplerMetadata,
                       "HaDeSMossDraftPreview": HaDeSMossDraftPreview}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossKSampler": "MOSS KSampler", "HaDeSMossTurbo": "MOSS Turbo LoRA", "HaDeSMossSamplerMetadata": "MOSS Sampler Metadata",
                              "HaDeSMossDraftPreview": "MOSS Draft Preview"}
