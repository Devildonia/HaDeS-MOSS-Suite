"""Builds the example workflows in examples/, examples/advanced/ and examples/dev/ (ComfyUI editor format) from compact graph definitions.

Widget order, optional inputs and seed controls are read from a running ComfyUI's /object_info, so the files match the
installed nodes. --run also queues every example (muted nodes left out) with the model names mapped to local files.

Example:
  python tools/make_examples.py --run --map moss_image_sft_bf16.safetensors=mossImage_sft_bf16.safetensors
"""
import argparse
import json
import os
import time
import urllib.request
import uuid

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
SCALAR_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
MUTED = 2  # LiteGraph node mode: never executed until the user unmutes it

# Official file names (Comfy-Org/MOSS-Image and the ComfyUI templates)
SFT, BASE = "moss_image_sft_bf16.safetensors", "moss_image_base_bf16.safetensors"
TE, VAE = "qwen3.5_9b_int8_convrot.safetensors", "flux2-vae.safetensors"
NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
# Download links the editor offers for missing models (fetched only when the user asks), as in the official templates
HF = "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main"
TURBO, TURBO_DIVERSE = "HaDeS-MOSS-Turbo-v0.6.safetensors", "HaDeS-MOSS-Turbo-Diverse-v0.6.safetensors"
TURBO_8STEPS = "HaDeS-MOSS-Turbo-8steps-v0.7.safetensors"
TURBO_V10 = "HaDeS-MOSS-Turbo-8steps-v1.0.safetensors"  # for Base
TURBO_V20 = "HaDeS-MOSS-Turbo-8steps-v2.0.safetensors"  # for Base, the newest
FAITHFUL = "HaDeS-MOSS-Turbo-Faithful-8steps-v0.1.safetensors"  # MOSS Draft Preview's draft LoRA (Base and SFT)
UPSCALER = "RealESRGAN_x2plus.pth"
BULLE = "HaDeS_MOSS_preview_beta.safetensors"  # Bulle d'Encre, the fourth video tutorial's model
HADES_V10 = "HaDeS_MOSS_v1.0_Turbo.safetensors"  # Base with Turbo 8-steps v1.0 and QwenLook baked in (8 steps, CFG 1)
HF_TURBO = "https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo/resolve/main"
TE_W4A8 = "qwen3.5_9b_w4a8_gptq.safetensors"  # the smaller text encoder (7.3 GB)
HMS_BASE = "MOSS-Image_Base_HMS_v1.safetensors"  # Base in HMS v1 (3.96 GB), DeVilDoNia/MOSS-Image-HMS
SAKUGA8 = "HaDeS_MOSS_Sakuga8_v1.0.safetensors"  # MossYume (duongve) + Turbo Faithful v0.1 + QwenLook, 8 steps, CFG 3.5, shift 9
DEPTH = "depth_anything_v2_vitl_hf.safetensors"  # model.safetensors of depth-anything/Depth-Anything-V2-Large-hf (1.34 GB)
# file -> (models folder, download URL)
MODEL_FILES = {SFT: ("diffusion_models", f"{HF}/diffusion_models/{SFT}"), BASE: ("diffusion_models", f"{HF}/diffusion_models/{BASE}"),
               TE: ("text_encoders", f"{HF}/text_encoders/{TE}"), VAE: ("vae", f"{HF}/vae/{VAE}"),
               TURBO: ("loras", f"{HF_TURBO}/{TURBO}"), TURBO_DIVERSE: ("loras", f"{HF_TURBO}/{TURBO_DIVERSE}"),
               TURBO_8STEPS: ("loras", f"{HF_TURBO}/{TURBO_8STEPS}"), TURBO_V10: ("loras", f"{HF_TURBO}/{TURBO_V10}"),
               TURBO_V20: ("loras", f"{HF_TURBO}/{TURBO_V20}"),
               FAITHFUL: ("loras", f"{HF_TURBO}/{FAITHFUL}"),
               UPSCALER: ("upscale_models", f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/{UPSCALER}"),
               BULLE: ("diffusion_models", f"https://huggingface.co/DeVilDoNia/Bulle-d-Encre/resolve/main/{BULLE}"),
               HADES_V10: ("diffusion_models", f"https://huggingface.co/DeVilDoNia/HaDeS-MOSS-v1.0-Turbo/resolve/main/{HADES_V10}"),
               TE_W4A8: ("text_encoders", f"{HF}/text_encoders/{TE_W4A8}"),
               HMS_BASE: ("diffusion_models", f"https://huggingface.co/DeVilDoNia/MOSS-Image-HMS/resolve/main/{HMS_BASE}"),
               SAKUGA8: ("diffusion_models", f"https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Sakuga8/resolve/main/{SAKUGA8}"),
               DEPTH: ("depth_anything", "https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/resolve/main/model.safetensors")}
LORA = "moss_lora.safetensors"
CONTROL_ADAPTER = "moss-color-depth-control.safetensors"  # darask0/MOSS-Image-color-depth-control (Hugging Face), trained on Base


def loader(unet=SFT):
    """MOSS Loader: MODEL 0, CLIP 1, VAE 2, info 3."""
    return {"load": ("HaDeSMossLoader", {"unet_name": unet, "clip_name": TE, "vae_name": VAE, "weight_dtype": "default", "clip_device": "default"})}


def prompt(text, mode="as written", seed=1, **extra):
    """MOSS Prompt Enhancer: positive 0, negative 1, prompt 2, draft 3, width 4, height 5, info 6. "as written" encodes `text` as typed
    (CLIPTextEncode for both prompts); an empty negative is the official template's. `text` may be a link, e.g. a compiler's prompt."""
    return ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "idea": text, "mode": mode, "width": 1024, "height": 1024, "temperature": 0.7,
                                        "seed": seed, "max_tokens": 1024, "negative": "", **extra})


def latent(seed=1000):
    """MOSS Latent: latent 0, width 1, height 2, info 3, seed 4 (the seed shared with the samplers)."""
    return ("HaDeSMossLatent", {"aspect_ratio": "1:1", "megapixels": 1.0, "custom_width": 1024, "custom_height": 1024, "batch_size": 1, "seed": seed})


def ksampler(model, latent_image, seed=1000, enh="enh"):
    """seed: a number, or a link such as ("latent", 4), the MOSS Latent's shared seed."""
    return ("HaDeSMossKSampler", {"model": model, "positive": (enh, 0), "negative": (enh, 1), "latent_image": latent_image, "seed": seed,
                                  "steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0, "flow_shift": 0.0,
                                  "slg": "off", "vae": ("load", 2)})


def with_turbo(ks, **extra):
    cls, inputs, *mode = ks
    return (cls, {**inputs, "turbo": ("turbo", 0), **extra}, *mode)


def telemetry(*infos):
    return {"tel": ("HaDeSMossSuiteTelemetry", {"report_title": "HaDeS MOSS Suite Telemetry", **{f"info_{i + 1}": src for i, src in enumerate(infos)}}),
            "report": ("PreviewAny", {"source": ("tel", 0)})}


def synthetic_info(node, **fields):
    """A model-free info trailer for exercising provenance wiring in a Dev example."""
    return "UI stage validation\nHADES_META " + json.dumps({"node": node, **fields}, separators=(",", ":"))


EXAMPLES = {
    "HaDeS MOSS Suite - Dev Tools": {
        "reference": ("EmptyImage", {"width": 256, "height": 256, "batch_size": 1, "color": 0x304050}),
        "patch": ("EmptyImage", {"width": 256, "height": 256, "batch_size": 1, "color": 0xB04050}),
        "editor": ("HaDeSMossLayoutEditor", {"draft": json.dumps({"width": 256, "height": 256, "bbox_coord_space": "abs", "bbox_format": "xyxy",
            "summary": {"caption": "Known red-channel change in one rectangle"},
            "items": [{"label": "object", "caption": "test region", "bbox": [32, 64, 128, 192]}]}), "image": ("reference", 0)}),
        "regions": ("HaDeSMossLayoutRegions", {"draft": ("editor", 0), "selection": "1", "padding": 0}),
        "candidate": ("ImageCompositeMasked", {"destination": ("reference", 0), "source": ("patch", 0), "x": 0, "y": 0,
                                                 "resize_source": False, "mask": ("regions", 0)}),
        "audit": ("HaDeSMossImageAudit", {"reference": ("reference", 0), "candidate": ("candidate", 0), "region_mask": ("regions", 0),
            "change_threshold": 2.0, "difference_gain": 1.0, "reference_label": "RGB 48,64,80", "candidate_label": "red +128 inside region"}),
        "mask_preview": ("PreviewImage", {"images": ("regions", 1)}),
        "candidate_preview": ("PreviewImage", {"images": ("candidate", 0)}),
        "difference_preview": ("PreviewImage", {"images": ("audit", 0)}),
        "note": ("Note", {"text": "DEV TOOLS — no models required. Queue this workflow to verify the nodes.\n\n"
            "Layout Editor -> Layout Regions produces the selected box mask. Native composition changes only its red channel by 128/255.\n\n"
            "Expected (float32 tolerance): region 12,288 pixels (18.75%); inside MAE about 42.6667/255, outside MAE 0; global MAE 8/255 and changed 18.75%.\n\n"
            "Move the box or change padding and rerun: measurements follow the actual union. No automatic resizing or alignment.\n\n"
            "For real experiments replace the two Image Audit inputs with matched-size reference/candidate images. Put the reference in the Layout Editor background and match its canvas. Select boxes by 1-based draft order.\n\n"
            "White = inside, not semantic segmentation. Differences do not establish edit success or quality. Per-pair metrics are in metrics_json; report can feed Suite Telemetry. Preview images are temporary."}),
        "_layout": {"reference": (0, 0), "patch": (0, 230), "editor": (420, 0), "regions": (1020, 0), "candidate": (1460, 0),
                    "audit": (1900, 0), "mask_preview": (1020, 600), "candidate_preview": (1460, 350), "difference_preview": (1900, 650), "note": (0, 850)},
    },
    "HaDeS MOSS Suite - Stage Metadata (Dev)": {
        "image": ("EmptyImage", {"width": 64, "height": 64, "batch_size": 1, "color": 0x3399ff}),
        "base_loader": ("PrimitiveStringMultiline", {"value": synthetic_info("loader", model="base_ui", model_file="base_ui.safetensors",
            precision="bfloat16", vae="flux2-vae.safetensors", text_encoder="qwen.safetensors")}),
        "base_prompt": ("PrimitiveStringMultiline", {"value": synthetic_info("prompt_enhancer", prompt="Base scene.", negative="blurry")}),
        "base_ks": ("PrimitiveStringMultiline", {"value": synthetic_info("ksampler", width=64, height=64, steps=8, cfg=1.0,
            flow_shift=5.0, sampler="euler", scheduler="simple", seed=11, denoise=1.0, slg="off")}),
        "refine_loader": ("PrimitiveStringMultiline", {"value": synthetic_info("loader", model="refine_ui", model_file="refine_ui.safetensors",
            precision="bfloat16", vae="flux2-vae.safetensors", text_encoder="qwen.safetensors")}),
        "refine_prompt": ("PrimitiveStringMultiline", {"value": synthetic_info("prompt_enhancer", prompt="Refine scene.", negative="blurry")}),
        "refine_ks": ("PrimitiveStringMultiline", {"value": synthetic_info("ksampler", width=64, height=64, steps=12, cfg=1.0,
            flow_shift=5.0, sampler="euler", scheduler="simple", seed=22, denoise=1.0, slg="off")}),
        "full": ("HaDeSMossSuiteTelemetry", {"report_title": "Complete pipeline", "info_1": ("base_loader", 0),
            "info_2": ("base_prompt", 0), "info_3": ("base_ks", 0), "info_4": ("refine_loader", 0),
            "info_5": ("refine_prompt", 0), "info_6": ("refine_ks", 0)}),
        "stage": ("HaDeSMossSuiteTelemetry", {"report_title": "Selected refine stage", "info_1": ("refine_loader", 0),
            "info_2": ("refine_prompt", 0), "info_3": ("refine_ks", 0)}),
        "saver": ("HaDeSMossImageSaver", {"images": ("image", 0), "filename_prefix": "stage_ui_%model%_%seed%_%steps%",
            "hashes": False, "embed_workflow": True, "metadata": ("full", 1), "primary_stage_metadata": ("stage", 1)}),
        "_layout": {"image": (0, 0), "base_loader": (0, 350), "base_prompt": (0, 750), "base_ks": (0, 1150),
                    "refine_loader": (450, 350), "refine_prompt": (450, 750), "refine_ks": (450, 1150),
                    "full": (900, 350), "stage": (900, 850), "saver": (1400, 350)},
    },
    "HaDeS MOSS Suite - Merge, Save and Telemetry": {
        # the sixth video tutorial (tools/moss_video.py merge_save): a TEST recipe made for the video, not a recommendation (SFT with half
        # of Base in layers 18-35); measurements in tools/RESULTS.md, "Merge, save and telemetry: a test recipe"
        **loader(),  # SFT, its text encoder and VAE
        "base": ("UNETLoader", {"unet_name": BASE, "weight_dtype": "default"}),
        "merge": ("HaDeSMossModelBlockMerger", {"model1": ("load", 0), "model2": ("base", 0), "layers_00_05": 0.0, "layers_06_11": 0.0, "layers_12_17": 0.0,
                                                "layers_18_23": 0.5, "layers_24_29": 0.5, "layers_30_35": 0.5, "layers_36_41": 0.0, "text_embedder": 0.0,
                                                "time_modulation": 0.0, "io": 0.0, "recipe_override": ""}),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                      "hands in view, thick wool sweater, seagulls in the background."),
        "latent": latent(seed=1013),
        "ks": ksampler(("merge", 0), ("latent", 0), seed=("latent", 4)),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_merge_%seed%", "hashes": True, "embed_workflow": True}),
        # unmute to save the merge with its recipe (into models/diffusion_models, listed by the MOSS Loader)
        "saver": ("HaDeSMossModelSaver", {"model": ("merge", 0), "recipe": ("merge", 1), "filename_prefix": "MOSS_my_merge",
                                          "precision": "bfloat16", "include_metadata": True, "custom_author": "HaDeS", "custom_model_title": "",
                                          "rounding": "stochastic"}, MUTED),
        # unmute and pick the saved file: its size, precision and recipe (both models, every layer's ratio)
        "meta": ("HaDeSMossMetadataReader", {"lora_name": "(none)", "model_name": "(none)", "sha256": False}, MUTED),
        "meta_text": ("PreviewAny", {"source": ("meta", 0)}, MUTED),
        "multi": ("HaDeSMossMultiModelMerger", {"model_1": ("load", 0), "model_2": ("base", 0), "method": "SLERP", "density": 0.5, "scale": 1.0, "seed": 0,
                                                "weight_1": 1.0, "weight_2": 1.0}, MUTED),
        **telemetry(("load", 3), ("enh", 6), ("merge", 1), ("latent", 3), ("ks", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Merge, Save and Telemetry (the sixth video tutorial)\n\n"
                                  "TEST RECIPE, made for the video, not a recommendation: SFT (model1) with half of Base (model2) in\n"
                                  "layers 18-35. Each Block Merger slider is a group of 6 layers: 0 keeps model1, 1 takes model2.\n"
                                  "Layers 24-35 carry most of the SFT -> Base change (the tooltips give the measured shares).\n"
                                  "recipe_override: one ratio per layer (42) plus text_embedder, time_modulation, io.\n\n"
                                  "Measured on this recipe (25 steps, CFG 2.5, er_sde / simple, seed 1013):\n"
                                  "  - between SFT and Base: SFT's finish with some of Base's variety; the same time as SFT alone\n"
                                  "  - 'a woman sitting in a cafe', 16 seeds, East Asian faces: SFT 10, this recipe ~3, Base ~1-2;\n"
                                  "    a studio fisherman portrait: SFT 16, this recipe ~13-14, Base ~6. Name who you want in the prompt.\n\n"
                                  "MOSS Model Saver (muted): bfloat16 10.2 GB (stochastic rounding keeps the smallest changes; the same\n"
                                  "image as the live merge), int8 ConvRot 5.4 GB (faster, small changes). The merger's info goes into\n"
                                  "recipe. The file lands in models/diffusion_models: press R and the MOSS Loader lists it.\n"
                                  "MOSS Metadata Reader (muted): pick the saved file to read its recipe back.\n"
                                  "Multi-Model Merger (muted): TIES, DARE, Task Arithmetic, Model Stock or SLERP for 2-4 models;\n"
                                  "SLERP 0.5 gave about the same image as the Block Merger with every group at 0.5.\n"
                                  "Telemetry reads the merger; the PNG says Model: merge: mossImage_sft_bf16 + mossImage_base_bf16."}),
    },
    "HaDeS MOSS Suite - Prompt Enhancer": {
        # the third video tutorial (tools/moss_video.py prompt_enhancer): every mode on the first video's fisherman, Base + Turbo
        # 8-steps v1.0; texts, word counts and times in tools/RESULTS.md, "Every mode on one short idea"
        **loader(BASE),
        "enh": prompt("a photograph of an old fisherman on a dock", mode="detailed", seed=1, image=("img", 0)),
        "img": ("LoadImage", {"image": "example.png", "upload": "image"}, MUTED),
        "latent": latent(seed=1013),
        "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8}),
        "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler"),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_enhancer_%seed%", "hashes": True, "embed_workflow": True}),
        "text": ("PreviewAny", {"source": ("enh", 2)}),
        **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("ks", 2), ("turbo", 1)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Prompt Enhancer (the third video tutorial)\n\n"
                                  "MOSS Prompt Enhancer: a prompt box that can also write the prompt, with MOSS-Image's own text\n"
                                  "encoder (Qwen3.5); no other model is loaded. The text preview shows what it wrote.\n"
                                  "  - as written: the idea is encoded as typed (what the first two videos used)\n"
                                  "  - caption: a paragraph that keeps to the idea (56-118 words in the video's tests)\n"
                                  "  - detailed: a photographer's or illustrator's brief (168-238 words). With no medium in the idea it\n"
                                  "    picks one: 8 of 9 tries chose an oil painting for this fisherman; write 'a photograph of' for a photo\n"
                                  "  - corrections: paste the detailed prompt back as the idea and add 'Corrections: ...' at the end (any\n"
                                  "    language). A hat and a cat: 6 of 6, the rest kept. Name what contradicts the change too: 'a young man'\n"
                                  "    kept the white beard; 'a young man with a short dark beard' worked 6 of 6\n"
                                  "  - detailed with an empty idea: a random prompt (the seed draws a medium, a subject and a place / time)\n"
                                  "  - layout: boxes for every element (see the Layout examples)\n"
                                  "  - tags (1boy, white beard, ...) are rewritten as prose; count tags are written as adults\n"
                                  "The enhancer's own seed and temperature decide the text: same seed, same text; temperature 0 always\n"
                                  "gives the same answer. MOSS Latent's seed 1013 is the image seed of the videos.\n\n"
                                  "Negative: empty uses the official MOSS-Image negative. What you write is also told to the enhancer:\n"
                                  "with 'hat', the six test captions said 'no hat' and no image had one (5 of 6 had one without it).\n"
                                  "At CFG 1 (the turbo) the sampler does not use the negative itself.\n\n"
                                  "Optional (muted): Load Image. Unmute it (right-click > Mode > Always) to have the prompt written\n"
                                  "from the picture: with an empty idea the picture is the whole brief, otherwise the starting point.\n\n"
                                  "About 2 s per answer on an RTX 5090. Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
        "_layout": {"note": (0, -640), "load": (0, 0), "img": (0, 420), "enh": (440, 0), "latent": (940, 0), "ks": (1380, 0),
                    "save": (1820, 0), "turbo": (940, 450), "text": (440, 720), "tel": (1380, 640), "report": (1820, 640)},
    },
    "HaDeS MOSS Suite - Draft Preview": {
        # MOSS Draft Preview: a quick look at the 25-step final (tools/RESULTS.md, "Draft preview without a turbo final")
        **loader(BASE),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, seagulls in the background."),
        "latent": latent(seed=1001),
        "draft": ("HaDeSMossDraftPreview", {"model": ("load", 0), "vae": ("load", 2), "positive": ("enh", 0), "negative": ("enh", 1),
                                            "latent_image": ("latent", 0), "seed": ("latent", 4), "final": "25-step final (Base / SFT)",
                                            "steps": 4, "draft_lora": FAITHFUL}),
        "preview": ("PreviewImage", {"images": ("draft", 0)}),
        "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "sampler_name": "euler"}),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_%seed%", "hashes": True, "embed_workflow": True}),
        **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("draft", 1), ("ks", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Draft Preview\n\n"
                                  "MOSS Draft Preview draws a rough version of the final image in a few steps: the same size, seed and prompt,\n"
                                  "blurrier and darker, with the framing, people, objects and lettering where the final puts them.\n"
                                  "Use it to try prompts and seeds; mute the final KSampler and the Image Saver (select, Ctrl+M) while you try.\n\n"
                                  "  - final '25-step final (Base / SFT)': the final is the model alone at 25 steps (euler / simple, CFG 2.5, as\n"
                                  "    here). The draft applies Turbo Faithful v0.1 inside the node only (4 steps, CFG 2, shift 9); the model the\n"
                                  "    final uses is untouched. Download the LoRA from huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo into models/loras.\n"
                                  "  - final 'turbo final': the model already carries a turbo LoRA (or a merge with one baked in); the draft is\n"
                                  "    that model at 4 steps, CFG 1.\n"
                                  "The draft predicts the euler final: er_sde (the KSampler's default) is stochastic and draws another image.\n\n"
                                  "Measured on an RTX 5090 (12 prompts x 2 seeds, 1024): Base final 14.7 s, draft 3.6 s; SFT 14.0 s and 2.4 s.\n"
                                  "A 512 draft of a 1024 final is another picture, so the draft always uses the final's latent.\n"
                                  "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
        "_layout": {"note": (0, -560), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "draft": (1380, 0), "preview": (1820, 0),
                    "ks": (1380, 520), "save": (1820, 520), "tel": (940, 640), "report": (940, 900)},
    },
    "HaDeS MOSS Suite - Layout Poster": {
        **loader(),
        "layout": ("HaDeSMossLayoutCompiler", {"draft": None, "batch_size": 1}),  # None = the node's own default draft
        "enh": prompt(("layout", 0)),
        "ks": ksampler(("load", 0), ("layout", 1)),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_layout_%seed%", "hashes": True, "embed_workflow": True}),
        **telemetry(("load", 3), ("enh", 6), ("layout", 4), ("ks", 2)),
    },
    "HaDeS MOSS Suite - Layout Editor": {
        **loader(),
        # 1. optional: the Prompt Enhancer writes a layout draft from an idea (and / or an image); the editor offers it with IMPORT
        "draft": ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "idea": "A travel poster for a mountain lake at sunrise, with the title "
                                                                           "\"LAKE ALMA\" at the top and a small line \"summer 2027\" at the bottom.",
                                              "mode": "layout", "width": 1024, "height": 1536, "temperature": 0.7, "seed": 1, "max_tokens": 1024,
                                              "negative": ""}, MUTED),
        "img": ("LoadImage", {"image": "example.png", "upload": "image"}),
        # 2. the editor: boxes on the canvas; its draft goes to the compiler, which outputs the prompt and the latent of the same size
        "editor": ("HaDeSMossLayoutEditor", {"draft": None, "draft_in": ("draft", 3), "image": ("img", 0)}),
        "layout": ("HaDeSMossLayoutCompiler", {"draft": ("editor", 0), "batch_size": 1}),
        "enh": prompt(("layout", 0)),
        "ks": ksampler(("load", 0), ("layout", 1)),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_layout_editor_%seed%", "hashes": True, "embed_workflow": True}),
        **telemetry(("load", 3), ("enh", 6), ("editor", 3), ("layout", 4), ("ks", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Layout Editor\n\n"
                                  "Layout Editor: the boxes of the layout draft on a canvas of its size.\n"
                                  "  - pick OBJECT / CHARACTER / TEXT in the toolbar, then drag on an empty part of the canvas to draw a box\n"
                                  "  - drag a box to move it, drag its corners to resize it (16 px grid)\n"
                                  "  - with a box selected, the rows below edit its label, caption, text and pixels;\n"
                                  "    with none selected, the caption of the whole image\n"
                                  "  - click the size (1024 x 1024) to change the canvas; the boxes scale with it\n"
                                  "  - boxes outlined in red still need a caption (text boxes also their text)\n"
                                  "Its draft goes to the Layout Compiler, which writes the prompt and the latent of the same size;\n"
                                  "the Prompt Enhancer on the right encodes that prompt as written.\n\n"
                                  "Background: the Load Image wired to the editor's image input shows behind the boxes at once.\n"
                                  "Pick your picture in the Load Image node (the editor has no upload button of its own);\n"
                                  "BG ON / OFF hides it, MATCH IMAGE sets the canvas to its proportions. Only a guide: the model never sees it.\n\n"
                                  "Optional (muted, right-click > Mode > Always to use):\n"
                                  "  - the Prompt Enhancer on the left, in layout mode, writes a draft from the idea, and from the picture through\n"
                                  "    its image input. Press DRAFT LAYOUT under the canvas: only the nodes up to the editor run\n"
                                  "    (no sampling) and its boxes replace the canvas. Move, resize or delete them, then press GENERATE\n"
                                  "    (the same as Run). A normal Run never replaces your boxes: it only offers the new draft with IMPORT."}),
        "_layout": {"note": (0, -620), "load": (0, 0), "img": (0, 380), "draft": (450, 0), "editor": (950, 0), "layout": (1550, 0),
                    "enh": (1550, 600), "ks": (2050, 0), "save": (2500, 0), "tel": (2500, 480), "report": (2950, 480)},
    },
    "HaDeS MOSS Suite - Layout from a Sentence": {
        # the eighth video tutorial (tools/moss_video.py layout_text): the fisherman poster on HaDeS MOSS v1.0 Turbo; measurements in
        # tools/RESULTS.md, "Layout and Text Check on a poster"
        **loader(HADES_V10),
        # 1. the idea in plain words, saying where each thing goes; the Prompt Enhancer in layout mode turns it into boxes
        "draft": ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "idea": "A poster: an old fisherman with a grey beard mending a net on the "
                                                                           "left side, the sun rising over the sea in the upper right with "
                                                                           "seagulls, the title \"NORTH SEA\" at the top, and the signature "
                                                                           "\"HaDeS\" in the lower right corner.",
                                              "mode": "layout", "width": 1024, "height": 1536, "temperature": 0.7, "seed": 2, "max_tokens": 1024,
                                              "negative": ""}),
        # 2. DRAFT LAYOUT brings the boxes onto the canvas; move them, then GENERATE
        "editor": ("HaDeSMossLayoutEditor", {"draft": None, "draft_in": ("draft", 3)}),
        "layout": ("HaDeSMossLayoutCompiler", {"draft": ("editor", 0), "batch_size": 1}),
        "enh": prompt(("layout", 0)),
        "ks": ("HaDeSMossKSampler", {"model": ("load", 0), "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("layout", 1),
                                     "seed": 1013, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                                     "flow_shift": 0.0, "slg": "off", "vae": ("load", 2)}),
        # 3. the text boxes read back from the image
        "check": ("HaDeSMossTextCheck", {"image": ("ks", 1), "clip": ("load", 1), "layout": ("editor", 0), "expected_text": "", "max_tokens": 96}),
        "check_report": ("PreviewAny", {"source": ("check", 0)}),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_layout_%seed%", "hashes": True, "embed_workflow": True}),
        # not the draft writer: the editor holds the canvas actually used
        **telemetry(("load", 3), ("editor", 3), ("layout", 4), ("enh", 6), ("ks", 2), ("check", 3)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Layout from a Sentence (the eighth video tutorial)\n\n"
                                  "1. Write the idea in the Prompt Enhancer on the left (layout mode), saying where each thing goes:\n"
                                  "   left / right, upper / lower, at the top. Give the exact words of any text in quotes, or it may invent them.\n"
                                  "2. Press DRAFT LAYOUT under the Layout Editor's canvas: only the enhancer runs (no image) and its boxes appear:\n"
                                  "   characters orange, objects blue, text purple. Check them: over 6 enhancer seeds the title, the fisherman\n"
                                  "   and the signature were always in place, the sun got its own box in 3 (this is seed 2).\n"
                                  "3. Move, resize, draw or delete boxes. Your boxes are never replaced by a normal run (IMPORT offers a new draft).\n"
                                  "4. GENERATE (the same as Run). HaDeS MOSS v1.0 Turbo, 8 steps, CFG 1, no turbo LoRA: it is baked in.\n"
                                  "   Over 8 image seeds: title, sun and signature in their boxes 8 / 8; the fisherman on the left 8 / 8,\n"
                                  "   his net and legs past his narrow box (a box is a strong hint, not a cage). The sun moved down to the\n"
                                  "   horizon followed its box 8 / 8.\n"
                                  "5. MOSS Text Check reads each text box: exact / close / missing / outside its box. Both texts exact 8 / 8,\n"
                                  "   about 1 s. One wrong letter is close. failed_mask marks the boxes that did not pass."}),
        "_layout": {"note": (0, -620), "load": (0, 0), "draft": (450, 0), "editor": (950, 0), "layout": (1550, 0),
                    "enh": (1550, 600), "ks": (2050, 0), "check": (2050, 600), "check_report": (2500, 600), "save": (2500, 0),
                    "tel": (2950, 0), "report": (3400, 0)},
    },
    "HaDeS MOSS Suite - Compare Models": {
        # the seventh video tutorial (tools/moss_video.py compare): four models on one sheet, a LoRA at four strengths, blind mode, the
        # Compare Sheet; measurements in tools/RESULTS.md, "Compare models and LoRAs"
        **loader(),  # SFT, its text encoder and VAE
        "base": ("UNETLoader", {"unet_name": BASE, "weight_dtype": "default"}),
        "bulle": ("UNETLoader", {"unet_name": BULLE, "weight_dtype": "default"}),
        # the sixth video's TEST recipe (not a recommendation): SFT with half of Base in layers 18-35
        "rec": ("HaDeSMossModelBlockMerger", {"model1": ("load", 0), "model2": ("base", 0), "layers_00_05": 0.0, "layers_06_11": 0.0, "layers_12_17": 0.0,
                                              "layers_18_23": 0.5, "layers_24_29": 0.5, "layers_30_35": 0.5, "layers_36_41": 0.0, "text_embedder": 0.0,
                                              "time_modulation": 0.0, "io": 0.0, "recipe_override": ""}),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                      "hands in view, thick wool sweater, seagulls in the background."),
        "latent": latent(seed=1013),
        # 1. four models, the same prompt, latent, seed and settings, one labelled sheet
        "cmp": ("HaDeSMossCompareSampler", {"model_A": ("load", 0), "model_B": ("base", 0), "model_C": ("rec", 0), "model_D": ("bulle", 0),
                                            "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("latent", 0), "vae": ("load", 2),
                                            "seed": ("latent", 4), "steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple",
                                            "filename_prefix": "MOSS/compare/HaDeS_MOSS_models", "save": True, "embed_workflow": True,
                                            "prompt_info": ("enh", 6), "blind": False, "blind_seed": 0}),
        # 2. (muted) one LoRA at four strengths: Bulle d'Encre's LoRA, extracted as in the LoRA Toolkit example, on its base
        "bb": ("HaDeSMossModelBlockMerger", {"model1": ("load", 0), "model2": ("base", 0), "layers_00_05": 0.0, "layers_06_11": 0.0, "layers_12_17": 0.0,
                                             "layers_18_23": 0.0, "layers_24_29": 0.3, "layers_30_35": 0.0, "layers_36_41": 0.0, "text_embedder": 0.0,
                                             "time_modulation": 0.0, "io": 0.0, "recipe_override": ""}, MUTED),
        **{f"ml{i}": ("HaDeSMossMultiLora", {"model": ("bb", 0), "enabled": st is not None, "loras": json.dumps(
            [{"name": "bulle_extracted.safetensors", "on": True, "strength": st if st is not None else 1.0}])}, MUTED)
           for i, st in enumerate((None, 0.5, 0.8, 1.0))},
        "cmp2": ("HaDeSMossCompareSampler", {"model_A": ("ml0", 0), "model_B": ("ml1", 0), "model_C": ("ml2", 0), "model_D": ("ml3", 0),
                                             "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("latent", 0), "vae": ("load", 2),
                                             "seed": ("latent", 4), "steps": 15, "cfg": 2.5, "sampler_name": "euler", "scheduler": "simple",
                                             "filename_prefix": "MOSS/compare/HaDeS_MOSS_loras", "save": True, "embed_workflow": True,
                                             "prompt_info": ("enh", 6), "blind": False, "blind_seed": 0}, MUTED),
        "cmp2_info": ("PreviewAny", {"source": ("cmp2", 2)}, MUTED),
        # 3. (muted) MOSS Compare Sheet: any images side by side, here two seeds of Base, labelled from each KSampler's info
        "ks_a": ksampler(("base", 0), ("latent", 0), seed=1013) + (MUTED,),
        "ks_b": ksampler(("base", 0), ("latent", 0), seed=1014) + (MUTED,),
        "sheet": ("HaDeSMossCompareSheet", {"image_A": ("ks_a", 1), "image_B": ("ks_b", 1), "info_A": ("ks_a", 2), "info_B": ("ks_b", 2),
                                            "label_A": "", "label_B": "", "filename_prefix": "MOSS/compare/HaDeS_MOSS_sheet",
                                            "save": True, "embed_workflow": True, "blind": False, "blind_seed": 0}, MUTED),
        **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("cmp", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Compare Models (the seventh video tutorial)\n\n"
                                  "1. MOSS Compare Sampler: SFT, Base, the sixth video's TEST recipe and Bulle d'Encre with the same prompt,\n"
                                  "   latent, seed and settings, on one sheet. Labels come from what each model carries (its file, a merge, its\n"
                                  "   LoRAs), the footer from what they share. Each column is the MOSS KSampler's image of that model; it is not\n"
                                  "   faster than four KSamplers and needs no more memory (RESULTS: 66-68 s for the four, ~31.7 GB VRAM).\n"
                                  "   A MOSS Turbo LoRA on the turbo input applies to every column.\n\n"
                                  "2. (muted) A LoRA at four strengths: Bulle d'Encre's LoRA (extract it first: LoRA Toolkit example, rank 64,\n"
                                  "   export_filename bulle_extracted) on its base, off / 0.5 / 0.8 / 1.0, 15 steps, euler. Against Bulle d'Encre\n"
                                  "   itself (1 = another seed): off 0.86, 0.5 0.74, 0.8 0.59, 1.0 0.26: strength is not linear.\n"
                                  "   blind: panels shuffled and numbered; the key is in info and in the PNG, never on the sheet;\n"
                                  "   blind_seed gives a new order of the same images.\n\n"
                                  "3. (muted) MOSS Compare Sheet: any images side by side, here two seeds of Base, labelled from each\n"
                                  "   KSampler's info. To use a muted group: select it, Ctrl+M."}),
        "_layout": {"note": (0, -620), "load": (0, 0), "base": (0, 380), "bulle": (0, 520), "rec": (450, 380), "enh": (450, -40),
                    "latent": (950, 0), "cmp": (1400, 0), "tel": (1850, 0), "report": (2300, 0),
                    "bb": (0, 1000), "ml0": (450, 1000), "ml1": (450, 1320), "ml2": (900, 1000), "ml3": (900, 1320), "cmp2": (1400, 1000),
                    "cmp2_info": (1850, 1000), "ks_a": (950, 1900), "ks_b": (1400, 1900), "sheet": (1850, 1900)},
        "_groups": [("1. Four models", ["load", "base", "bulle", "rec", "enh", "latent", "cmp", "tel", "report"], "#335533"),
                    ("2. One LoRA at four strengths (muted)", ["bb", "ml0", "ml1", "ml2", "ml3", "cmp2", "cmp2_info"], "#553355"),
                    ("3. Compare Sheet (muted)", ["ks_a", "ks_b", "sheet"], "#335555")],
    },
    "HaDeS MOSS Suite - Turbo": {
        **loader(),
        # the turbo LoRA and the settings it was trained at (4 steps, CFG 1, euler / simple), applied by the KSampler
        "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO, "strength": 1.0, "steps": 4}),
        "enh": prompt("Photograph of a hand-painted wooden sign outside a bakery that reads \"FRESH BREAD DAILY\" "
                      "in large white letters and \"open 7am - 3pm\" in smaller letters below, morning light."),
        "latent": latent(),
        "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4))),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_turbo_%seed%", "hashes": True, "embed_workflow": True}),
        # the settings the KSampler actually sampled with (the turbo's, not its own widgets), for other image savers
        "used": ("HaDeSMossSamplerMetadata", {"info": ("ks", 2)}),
        "used_text": ("PreviewAny", {"source": ("used", 8)}),
        **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("ks", 2)),
    },
    "HaDeS MOSS Suite - Turbo 8 steps + Upscale x2": {
        # the second video tutorial (tools/moss_video.py upscale_telemetry): the first video's fisherman, then two ways to 2048.
        # Base + Turbo 8-steps v1.0; times and 100 % crops in tools/RESULTS.md, "The same pass on Base with Turbo 8-steps v1.0"
        **loader(BASE),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                      "hands in view, thick wool sweater, seagulls in the background."),
        "latent": latent(seed=1013),
        "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8}),
        "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler"),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_1024_%seed%", "hashes": True, "embed_workflow": True}),
        # 2. upscale x2 with a model: pixels only, nothing redrawn (about 1 s at 2048)
        "upmodel": ("UpscaleModelLoader", {"model_name": UPSCALER}),
        "up": ("ImageUpscaleWithModel", {"upscale_model": ("upmodel", 0), "image": ("ks", 1)}),
        "save_up": ("HaDeSMossImageSaver", {"images": ("up", 0), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_x2_%seed%", "hashes": True, "embed_workflow": True}),
        # 3. the MOSS pass on the upscaled image: the same turbo at denoise 0.25 redraws skin pores, beard hairs and the net's threads
        #    the upscaler smooths, about 11 s at 2048 (SFT + Turbo v0.7 measured earlier: the same by eye as SFT at 25 steps, 75 s)
        "enc": ("VAEEncode", {"pixels": ("up", 0), "vae": ("load", 2)}),
        "ks2": with_turbo(ksampler(("load", 0), ("enc", 0), seed=("latent", 4)), sampler_name="euler", denoise=0.25),
        "save_ref": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_x2_refined_%seed%", "hashes": True, "embed_workflow": True}),
        **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("ks", 2), ("turbo", 1), ("ks2", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Turbo 8 steps + Upscale x2 (the second video tutorial)\n\n"
                                  "1. Generate: MOSS-Image Base with HaDeS Turbo 8-steps v1.0, 8 steps, CFG 1, euler / simple, 1024 px.\n"
                                  "   The first video's fisherman (seed 1013). The MOSS Latent's seed feeds both samplers\n"
                                  "   (fixed: set its after run to randomize for new images).\n\n"
                                  "2. Upscale x2: RealESRGAN x2 doubles the image to 2048 in about a second. Nothing is redrawn.\n\n"
                                  "3. Upscale x2 + MOSS pass: VAE Encode and a second MOSS KSampler with the same turbo at denoise 0.25\n"
                                  "   redraw the fine detail the upscaler smooths (skin pores, beard hairs), about 11 s at 2048 on an RTX 5090.\n"
                                  "   Denoise 0.40 adds a little more and changes the image a little more.\n"
                                  "   To skip it: right-click the group > Set Group Nodes to Never.\n\n"
                                  "Suite Telemetry reads every info output, checks the settings against the measurements and feeds the\n"
                                  "   Image Savers' metadata. With two samplers, the PNGs' A1111 parameters are the first sampler's\n"
                                  "   (the 1024 image); connect a second Telemetry to primary_stage_metadata to pick another stage.\n\n"
                                  "Models: RealESRGAN_x2plus.pth in models/upscale_models, the turbo LoRA in models/loras.\n"
                                  "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
        "_layout": {"note": (0, -620), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "ks": (1380, 0), "save": (1820, 0),
                    "turbo": (940, 450), "tel": (1380, 640), "report": (1820, 640),
                    "upmodel": (2300, 0), "up": (2300, 150), "save_up": (2620, 0),
                    "enc": (2300, 640), "ks2": (2500, 640), "save_ref": (2940, 640)},
        "_groups": [("1. Generate (Turbo 8 steps)", ["load", "turbo", "enh", "latent", "ks", "save", "tel", "report"], "#335533"),
                    ("2. Upscale x2 (model)", ["upmodel", "up", "save_up"], "#334466"),
                    ("3. Upscale x2 + MOSS pass", ["enc", "ks2", "save_ref"], "#553355")],
    },
    "HaDeS MOSS Suite - Basic Generation": {
        # the first video tutorial, built node by node: Base at 25 steps, then Turbo 8-steps v1.0 at 8 (tools/moss_video.py basic_generation)
        **loader(BASE),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                      "hands in view, thick wool sweater, seagulls in the background."),
        "latent": latent(seed=1013),
        "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8, "cfg": 1.0}),
        "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler"),
        # 1.0.7: the Saver reads the settings from the nodes above, no Suite Telemetry (the PNG's parameters text is the same)
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "filename_prefix": "MOSS/HaDeS_MOSS_%seed%", "hashes": True, "embed_workflow": True}),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Basic Generation (the first video tutorial)\n\n"
                                  "MOSS Loader: MOSS-Image Base, the Qwen3.5 9B int8 text encoder and the FLUX.2 VAE.\n"
                                  "MOSS Prompt Enhancer, 'as written': your sentence is the prompt.\n"
                                  "MOSS KSampler: 25 steps, CFG 2.5, euler / simple when the turbo input is empty.\n"
                                  "MOSS Turbo LoRA (Turbo 8-steps v1.0, trained for Base): 8 steps, CFG 1, euler / simple.\n"
                                  "   For 25 steps again: switch the turbo node off or unplug its wire.\n"
                                  "   With HaDeS MOSS v1.0 Turbo as the model, leave the turbo input empty: it is baked in.\n\n"
                                  "MOSS Image Saver reads the nodes above: the PNG gets the prompt, the settings and\n"
                                  "   the model / LoRA hashes as A1111 parameters, with no extra node.\n\n"
                                  "Models: the turbo LoRA in models/loras (huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo).\n"
                                  "Seed 1013 in MOSS Latent is the video's; set its after run to randomize for new images."}),
        "_layout": {"load": (0, 0), "enh": (440, 0), "latent": (940, 0), "ks": (1380, 0), "save": (1820, 0), "turbo": (940, 450),
                    "note": (0, 360)},
    },
    "HaDeS MOSS Suite - Control (color, depth)": {
        # the ControlNet video tutorial (tools/moss_video.py controlnet): Base + moss-color-depth-control + Turbo 8-steps v1.0,
        # Depth Anything V2, and Suite Telemetry; measurements in tools/RESULTS.md
        **loader(BASE),
        # the control adapter loads as a LoRA; ComfyUI replaces its widened video_embedder at full strength whatever this value,
        # so keep it at 1.0 and set the control's strength on the MOSS Control node
        "loras": ("HaDeSMossMultiLora", {"model": ("load", 0), "enabled": True,
                                         "loras": json.dumps([{"name": CONTROL_ADAPTER, "on": True, "strength": 1.0}])}),
        "depth": ("LoadImage", {"image": "depth_map.png"}),
        "enh": prompt("Oil painting of a medieval knight in weathered steel armor mending a chainmail cloak on a stone castle parapet at sunset, warm torches, sea in the background.",
                      negative="worst quality, low quality"),
        "latent": latent(1013),
        "ctrl": ("HaDeSMossControl", {"positive": ("enh", 0), "negative": ("enh", 1), "vae": ("load", 2), "latent": ("latent", 0),
                                      "depth_map": ("depth", 0), "color_mode": "off (depth only)", "colors": 8, "blur": 4.0,
                                      "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}),
        "maps": ("PreviewImage", {"images": ("ctrl", 2)}),
        "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}),
        "ks": ("HaDeSMossKSampler", {"model": ("loras", 0), "positive": ("ctrl", 0), "negative": ("ctrl", 1), "latent_image": ("latent", 0),
                                     "vae": ("load", 2), "turbo": ("turbo", 0), "seed": ("latent", 4), "steps": 8, "cfg": 1.0,
                                     "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "flow_shift": 0.0, "slg": "off"}),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_control_%seed%",
                                         "hashes": True, "embed_workflow": True}),
        **telemetry(("load", 3), ("loras", 1), ("enh", 6), ("latent", 3), ("ctrl", 3), ("ks", 2)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - Control (color / depth)\n\n"
                                  "1. Load a control adapter in MOSS Multi-LoRA (e.g. moss-color-depth-control from\n"
                                  "   darask0/MOSS-Image-color-depth-control, trained on MOSS-Image Base). Keep it at 1.0:\n"
                                  "   ComfyUI replaces its widened video_embedder at full strength anyway.\n"
                                  "2. Load a depth map (near is white), or make it from a photo with MOSS Depth Map\n"
                                  "   (Load Image -> MOSS Depth Map). MOSS Control resizes the maps in pixels to the latent.\n"
                                  "   Look at the map first: it must show the silhouette. A blur with no outline is a faulty\n"
                                  "   preprocessor (measured with comfyui_controlnet_aux 1.1.6, tools/RESULTS.md, Fixed pose);\n"
                                  "   the control then follows only the rough layout.\n"
                                  "3. color_mode: off = depth only (clothes and colors from the prompt);\n"
                                  "   flat regions = connect a photo to color_map, blurred and reduced to a few flat colors;\n"
                                  "   as given = a real segmentation map (a photo there makes the adapter copy its texture).\n"
                                  "4. Measured on RTX 5090 (tools/RESULTS.md): Base or SFT at 25 steps takes ~14.1-14.2 s;\n"
                                  "   with Turbo 8-steps v1.0 (8 steps, CFG 1), ~3.3 s (4.3x faster), keeping pose fidelity.\n"
                                  "5. Lower strength (< 1.0) or end_percent (e.g. 0.75) to give the final steps more freedom."}),
        "_layout": {"note": (0, -560), "load": (0, 0), "loras": (0, 380), "enh": (450, 0), "latent": (950, 0), "depth": (950, 420),
                    "ctrl": (1400, 0), "maps": (1400, 620), "ks": (1860, 0), "save": (2320, 0), "turbo": (1860, 580),
                    "tel": (2320, 580), "report": (2760, 580)},
    },
    "HaDeS MOSS Suite - LoRA Toolkit": {
        # the fourth video tutorial (tools/moss_video.py lora_toolkit): Bulle d'Encre's two LoRAs extracted, stacked, split by layers,
        # merged, resized and read; measurements in tools/RESULTS.md, "The LoRA toolkit on Bulle d'Encre"
        **loader(BASE),
        # what a file says about itself (header only): Bulle d'Encre's recipe; later, the recipe of the LoRAs made here
        "meta": ("HaDeSMossMetadataReader", {"lora_name": "(none)", "model_name": BULLE, "sha256": False}),
        "meta_text": ("PreviewAny", {"source": ("meta", 0)}),
        # Bulle d'Encre's base, rebuilt: SFT with 30 % of Base in layers 24-29 only
        "sft": ("UNETLoader", {"unet_name": SFT, "weight_dtype": "default"}),
        "base": ("UNETLoader", {"unet_name": BASE, "weight_dtype": "default"}),
        "bm": ("HaDeSMossModelBlockMerger", {"model1": ("sft", 0), "model2": ("base", 0), "layers_00_05": 0.0, "layers_06_11": 0.0,
                                             "layers_12_17": 0.0, "layers_18_23": 0.0, "layers_24_29": 0.3, "layers_30_35": 0.0,
                                             "layers_36_41": 0.0, "text_embedder": 0.0, "time_modulation": 0.0, "io": 0.0}),
        # 1. (muted) Bulle d'Encre minus its base, saved as models/loras/bulle_extracted.safetensors (252 MB, about 100 s)
        "bulle": ("UNETLoader", {"unet_name": BULLE, "weight_dtype": "default"}, MUTED),
        "extract": ("HaDeSMossLoraExtractor", {"model_tuned": ("bulle", 0), "model_base": ("bm", 0), "rank": 64,
                                               "export_filename": "bulle_extracted", "overwrite_existing": False, "tuned_name": "Bulle d'Encre",
                                               "base_name": "SFT + 30% Base in layers 24-29 (Block Merger)"}, MUTED),
        "extract_text": ("PreviewAny", {"source": ("extract", 1)}, MUTED),
        # 2. the base + the extracted LoRA (switch the Multi-LoRA on once the file exists); the Turbo row at 0.5 for 8 steps / CFG 1
        "loras": ("HaDeSMossMultiLora", {"model": ("bm", 0), "enabled": False, "loras": json.dumps(
            [{"name": "bulle_extracted.safetensors", "on": True, "strength": 1.0}, {"name": TURBO_V10, "on": False, "strength": 0.5}])}),
        "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                      "hands in view, thick wool sweater, seagulls in the background."),
        "latent": latent(seed=1013),
        "ks": (lambda k: (k[0], {**k[1], "steps": 15, "sampler_name": "euler"}))(ksampler(("loras", 0), ("latent", 0), seed=("latent", 4))),
        "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_lora_%seed%", "hashes": True, "embed_workflow": True}),
        # 3. (muted) the two rows in one file, then a smaller copy
        "lmerge": ("HaDeSMossLoraMerger", {"model": ("bm", 0), "lora_a": "bulle_extracted.safetensors", "weight_a": 1.0, "lora_b": TURBO_V10,
                                           "weight_b": 0.5, "rank": 72, "export_filename": "bulle_turbo_merged", "dynamic_energy": 0.0,
                                           "overwrite_existing": False}, MUTED),
        "resize": ("HaDeSMossLoraResize", {"model": ("bm", 0), "lora_name": "bulle_turbo_merged.safetensors", "target_rank": 32,
                                           "export_filename": "bulle_turbo_r32", "dynamic_energy": 0.0, "overwrite_existing": False}, MUTED),
        # one LoRA with a strength per group of 6 layers (muted: the Multi-LoRA rows do the same, folded under each row)
        "lbw": ("HaDeSMossLoraBlockWeight", {"model": ("bm", 0), "lora_name": TURBO_V10, "strength_model": 0.5}, MUTED),
        **telemetry(("load", 3), ("enh", 6), ("loras", 1), ("latent", 3), ("ks", 2), ("bm", 1)),
        "note": ("Note", {"text": "HaDeS MOSS Suite - LoRA Toolkit (the fourth video tutorial)\n\n"
                                  "Bulle d'Encre (huggingface.co/DeVilDoNia/Bulle-d-Encre) is SFT with 30% of Base in layers 24-29, plus\n"
                                  "Turbo 8-steps v1.0 at 0.5 and the author's style LoRA at 0.8. Its recipe shows in the Metadata Reader.\n\n"
                                  "As it opens, a run gives the rebuilt base alone (the Block Merger) at 15 steps, CFG 2.5, euler / simple.\n"
                                  "1. Unmute the Load Diffusion Model (Bulle d'Encre), the LoRA Extractor and its text preview (Ctrl+M)\n"
                                  "   and run: models/loras/bulle_extracted.safetensors, rank 64, 252 MB, 97% of the difference, about 100 s.\n"
                                  "   Then mute them again and press R so the lists see the new file.\n"
                                  "2. Switch the Multi-LoRA on: the base + the extracted LoRA gives Bulle d'Encre's look back.\n"
                                  "   Turn the Turbo row on (0.5) and set the KSampler to 8 steps, CFG 1: the same scene and look.\n"
                                  "   Each row folds out a weight per group of 6 layers: here layers 24-35 carry most of the style.\n"
                                  "3. Unmute the LoRA Merger and run: one file, 255 MB, the same maths as the two rows within 0.24%.\n"
                                  "   Then the LoRA Resize at rank 32: 126 MB, within the noise of the merged file's images.\n"
                                  "4. Pick bulle_turbo_r32 in the Metadata Reader: the whole chain back to Bulle d'Encre.\n\n"
                                  "Files are saved at the root of models/loras. Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
        "_layout": {"note": (0, -700), "meta": (0, 0), "meta_text": (420, 0), "sft": (0, 520), "base": (0, 660), "bm": (320, 520),
                    "extract": (760, 520), "bulle": (760, 820), "extract_text": (1180, 520), "load": (0, 1160), "enh": (440, 1160),
                    "latent": (940, 1160), "loras": (1380, 1160), "ks": (1820, 1160), "save": (2260, 1160), "tel": (1820, 1700),
                    "report": (2260, 1700), "lmerge": (0, 1900), "resize": (440, 1900), "lbw": (880, 1900)},
        "_groups": [("1. Extract (muted)", ["bulle", "extract", "extract_text"], "#553355"),
                    ("2. Generate with the LoRAs", ["load", "enh", "latent", "loras", "ks", "save"], "#335533"),
                    ("3. Merge and resize (muted)", ["lmerge", "resize"], "#334466")],
    },
}

# the fifth video tutorial (tools/moss_video.py metadata): the second video's workflow, the refined image's Saver told which stage
# made it through a second Telemetry on primary_stage_metadata; measurements in tools/RESULTS.md, "What the MOSS Image Saver writes"
_upscale = EXAMPLES["HaDeS MOSS Suite - Turbo 8 steps + Upscale x2"]
EXAMPLES["HaDeS MOSS Suite - Metadata"] = {
    **{k: v for k, v in _upscale.items() if k not in ("note", "_layout", "_groups")},
    # the refine stage alone: its Loader, Prompt Enhancer, KSampler and Turbo
    "tel2": ("HaDeSMossSuiteTelemetry", {"report_title": "Refine stage", "info_1": ("load", 3), "info_2": ("enh", 6), "info_3": ("ks2", 2),
                                         "info_4": ("turbo", 1)}),
    "save_ref": (_upscale["save_ref"][0], {**_upscale["save_ref"][1], "primary_stage_metadata": ("tel2", 1)}),
    # the generation stage alone, for the 1024 image and its plain x2 upscale
    "tel1": ("HaDeSMossSuiteTelemetry", {"report_title": "Generate stage", "info_1": ("load", 3), "info_2": ("enh", 6), "info_3": ("latent", 3),
                                         "info_4": ("ks", 2), "info_5": ("turbo", 1)}),
    "save": (_upscale["save"][0], {**_upscale["save"][1], "primary_stage_metadata": ("tel1", 1)}),
    "save_up": (_upscale["save_up"][0], {**_upscale["save_up"][1], "primary_stage_metadata": ("tel1", 1)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Metadata (the fifth video tutorial)\n\n"
                              "Every MOSS Image Saver gets Suite Telemetry's json on metadata: the PNG carries the prompt, the settings,\n"
                              "the model and every LoRA with their hashes as A1111 parameters (what Civitai and image browsers read), the\n"
                              "Suite's own copy of every node's settings (hades_moss) and ComfyUI's workflow (drop the PNG into ComfyUI).\n\n"
                              "Two samplers: with Telemetry on both stages the A1111 parameters are the first sampler's (1024, no denoise)\n"
                              "and the Saver says so. The refined image's Saver also gets a second Telemetry (Refine stage) on\n"
                              "primary_stage_metadata, fed only by that stage: its PNG says 2048x2048, Denoising strength 0.25, and still\n"
                              "keeps the whole pipeline. The 1024 and x2 Savers get a Generate stage Telemetry the same way.\n\n"
                              "Model: the file the KSampler's model comes from, with its hash; a merge made in the workflow is written\n"
                              "'merge: a + b' without a model hash (Suite 0.9.3).\n"
                              "Privacy: hashes off removes the hashes, embed_workflow off removes the workflow; ComfyUI's\n"
                              "--disable-metadata removes every text from the PNG.\n"
                              "File names: %model%, %seed%, %steps%, %cfg%, %sampler%, %width%, %height%, %date:...%.\n\n"
                              "The first save with hashes reads the model once (about 6 s for 10 GB here); later saves reuse it.\n"
                              "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
    "_layout": {**_upscale["_layout"], "tel2": (2500, 1200), "tel1": (1820, 1200)},
    "_groups": [g if not g[0].startswith("3.") else (g[0], g[1] + ["tel2"], g[2]) for g in _upscale["_groups"]],
}

EXAMPLES["HaDeS MOSS Suite - Img2Img"] = {
    # the tenth video tutorial (tools/moss_video.py img2img): Base + Turbo 8-steps v1.0, VAEEncode, denoise_mode exact vs core
    **loader(BASE),
    "img": ("LoadImage", {"image": "fisherman_video1.png"}),
    "enc": ("VAEEncode", {"pixels": ("img", 0), "vae": ("load", 2)}),
    "enh": prompt("Impressionist oil painting of an old fisherman mending a net on a wooden dock at stormy night, glowing lantern light, thick impasto brushstrokes, dramatic dark clouds.",
                  negative="worst quality, low quality"),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}),
    "ks": ("HaDeSMossKSampler", {"model": ("load", 0), "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("enc", 0),
                                 "vae": ("load", 2), "turbo": ("turbo", 0), "seed": 1013, "steps": 8, "cfg": 1.0,
                                 "sampler_name": "euler", "scheduler": "simple", "denoise": 0.9, "flow_shift": 0.0, "slg": "off",
                                 "denoise_mode": "exact"}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_img2img_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("enh", 6), ("ks", 2)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Img2Img (the tenth video tutorial)\n\n"
                              "1. Load your image and encode it with VAE Encode (no MOSS Latent needed: size comes from the image).\n"
                              "2. In FLOW models at few steps (here 8 steps with Turbo v1.0), ComfyUI's stock denoise mode\n"
                              "   (steps / denoise (core)) rounds int(8 / 0.9) = 8 -> start_sigma 1.000 (pure noise, ignores input).\n"
                              "3. Set MOSS KSampler's denoise_mode to exact: denoise 0.9 starts at start_sigma 0.978, keeping the\n"
                              "   input composition while reimagining the lighting and style (~3.2 s on RTX 5090).\n"
                              "4. Up to denoise 0.5 both modes are identical (start_sigma 0.833). Suite Telemetry shows start_sigma.\n"
                              "Measurements: tools/RESULTS.md."}),
    "_layout": {"note": (0, -480), "img": (0, 0), "enc": (440, 0), "enh": (900, 0), "ks": (1400, 0), "save": (1860, 0),
                "load": (0, 500), "turbo": (1400, 540), "tel": (1860, 520), "report": (2300, 520)},
}

EXAMPLES["HaDeS MOSS Suite - HMS v1 Converter"] = {
    # the eleventh video tutorial (tools/moss_video.py hms_v1): convert any BF16 MOSS-Image model or merge to ~3.96 GB HMS v1
    **loader(BASE),
    "saver": ("HaDeSMossModelSaver", {"model": ("load", 0), "clip": ("load", 1), "recipe": ("load", 3),
                                      "filename_prefix": "MOSS_Base_HMS_v1",
                                      "precision": "HMS v1 (W4A8 / W6A8, calibrated)", "include_metadata": True,
                                      "hms_steps": 25, "hms_cfg": 2.5, "hms_sampler": "er_sde", "hms_scheduler": "simple"}),
    "info_prev": ("PreviewAny", {"source": ("saver", 2)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - HMS v1 Converter (the eleventh video tutorial)\n\n"
                              "1. Load any BF16 / FP16 MOSS-Image model in MOSS Loader (or connect a merge from Block Merger).\n"
                              "2. Connect clip (mandatory: HMS v1 calibrates C1 + GPTQ on 7 fixed prompts through your model)\n"
                              "   and optionally info -> recipe.\n"
                              "3. Match hms_steps / hms_cfg / hms_sampler to your model:\n"
                              "   - Base / SFT: 25 steps, CFG 2.5, er_sde / simple\n"
                              "   - Turbo models: 8 steps, CFG 1.0, euler / simple\n"
                              "   - Bulle d'Encre: 15 steps, CFG 2.5, euler / simple\n"
                              "4. Output: ~3.96 GB safetensors in models/diffusion_models, loadable with stock Load Diffusion Model.\n"
                              "   On RTX 5090: conversion takes 8-10 min (~25 GB VRAM peak); inference uses ~11.6 GB VRAM and is ~2x faster.\n"
                              "   Note: HMS v1 is a practical alternative to save VRAM; it never replaces full BF16 if you have the memory."}),
    "_layout": {"note": (0, -480), "load": (0, 0), "saver": (460, 0), "info_prev": (940, 0)},
}

# Advanced workflows (examples/advanced/): several Suite nodes chained into one production pipeline; measurements in tools/RESULTS.md
FOLK_IDEA = ("A festival poster: a woman in her forties, a fiddler, playing on the right side, a lighthouse on the left, the title "
             "\"VLEUTERWEIDE FOLK NIGHTS\" at the top, the line \"Tickets at the door, 12 euros, doors open at 8 pm\" at the bottom, "
             "and a small badge with the word \"Zwanenburg\" in the upper left corner.")
# the Prompt Enhancer's layout draft of FOLK_IDEA (seed 2) that the Text Check batch measurements used, fixed in the editor
FOLK_DRAFT = {'width': 1024,
             'height': 1536,
             'bbox_coord_space': 'abs',
             'bbox_format': 'xyxy',
             'summary': {'caption': 'A vertical festival poster featuring a woman in her forties playing the fiddle on the right against a '
                                    'twilight backdrop with a lighthouse on the left. The design uses a warm, rustic color palette of amber, '
                                    'deep blue, and wood tones with soft atmospheric lighting. Text elements are clearly legible in a bold '
                                    'serif font.',
                         'meta': ['poster', 'folk music', 'night scene', 'lighthouse', 'typography']},
             'items': [{'label': 'text',
                        'caption': 'Bold white serif text centered at the top reading VLEUTERWEIDE FOLK NIGHTS with a slight drop shadow for '
                                   'contrast against the sky.',
                        'bbox': [200, 60, 824, 140],
                        'text': 'VLEUTERWEIDE FOLK NIGHTS'},
                       {'label': 'text',
                        'caption': 'Small white sans-serif badge in the upper left corner inside a dark circular shape containing the word '
                                   'Zwanenburg.',
                        'bbox': [40, 180, 180, 240],
                        'text': 'Zwanenburg'},
                       {'label': 'character',
                        'caption': 'An adult woman in her forties with shoulder-length brown hair, wearing a traditional folk dress in '
                                   'earthy reds and greens, standing in profile facing left while energetically playing a wooden fiddle held '
                                   'under her chin, bow moving across strings.',
                        'bbox': [450, 250, 850, 1100]},
                       {'label': 'object',
                        'caption': 'A tall stone lighthouse with a glowing lantern room situated on a rocky outcrop to the left, emitting a '
                                   'beam of light into the night sky, surrounded by silhouetted dunes.',
                        'bbox': [20, 250, 350, 1150]},
                       {'label': 'text',
                        'caption': 'White serif text centered at the bottom against a dark footer strip reading Tickets at the door, 12 '
                                   'euros, doors open at 8 pm.',
                        'bbox': [250, 1350, 774, 1490],
                        'text': 'Tickets at the door, 12 euros,\ndoors open at 8 pm'}]}

EXAMPLES["HaDeS MOSS Suite - Production Poster"] = {
    **loader(HADES_V10),
    # 1. the layout: the boxes are already on the editor's canvas; the muted Prompt Enhancer drafts new ones from an idea
    "draft": ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "idea": FOLK_IDEA, "mode": "layout", "width": 1024, "height": 1536,
                                          "temperature": 0.7, "seed": 2, "max_tokens": 1024, "negative": ""}, MUTED),
    "editor": ("HaDeSMossLayoutEditor", {"draft": json.dumps(FOLK_DRAFT, indent=2, ensure_ascii=False), "draft_in": ("draft", 3)}),
    # 2. a batch of seeds: the compiler's latent carries the batch size
    "layout": ("HaDeSMossLayoutCompiler", {"draft": ("editor", 0), "batch_size": 4}),
    "enh": prompt(("layout", 0)),
    "ks": ("HaDeSMossKSampler", {"model": ("load", 0), "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("layout", 1),
                                 "seed": 1013, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                                 "flow_shift": 0.0, "slg": "off", "vae": ("load", 2)}),
    "candidates": ("PreviewImage", {"images": ("ks", 1)}),
    # 3. Text Check reads every candidate and passes on the one with the most texts exact
    "check": ("HaDeSMossTextCheck", {"image": ("ks", 1), "clip": ("load", 1), "layout": ("editor", 0), "expected_text": "", "max_tokens": 96}),
    "check_report": ("PreviewAny", {"source": ("check", 0)}),
    # 4. x2: RealESRGAN, then a MOSS pass at low denoise on the same model, prompt and seed
    "upmodel": ("UpscaleModelLoader", {"model_name": UPSCALER}),
    "up": ("ImageUpscaleWithModel", {"upscale_model": ("upmodel", 0), "image": ("check", 4)}),
    "enc": ("VAEEncode", {"pixels": ("up", 0), "vae": ("load", 2)}),
    "ks2": ("HaDeSMossKSampler", {"model": ("load", 0), "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("enc", 0),
                                  "seed": 1013, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 0.25,
                                  "flow_shift": 0.0, "slg": "off", "vae": ("load", 2)}),
    # 5. the texts read again on the final image, then saved with the whole pipeline in its metadata
    "check2": ("HaDeSMossTextCheck", {"image": ("ks2", 1), "clip": ("load", 1), "layout": ("editor", 0), "expected_text": "", "max_tokens": 96}),
    "check2_report": ("PreviewAny", {"source": ("check2", 0)}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_poster_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("editor", 3), ("layout", 4), ("enh", 6), ("ks", 2), ("check", 3), ("ks2", 2), ("check2", 3)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Production Poster (advanced)\n\n"
                              "A poster with three texts from boxes to a checked 2048 x 3072 file, on HaDeS MOSS v1.0 Turbo (8 steps, CFG 1).\n\n"
                              "1. Layout: the boxes are on the Layout Editor's canvas (title, badge, bottom line, the fiddler, the lighthouse).\n"
                              "   Edit them there, or unmute the Prompt Enhancer (right-click > Mode > Always), write your idea and press\n"
                              "   DRAFT LAYOUT for new boxes.\n"
                              "2. Candidates: the Layout Compiler's batch_size 4 gives four seeds in one run (Preview: candidates).\n"
                              "3. MOSS Text Check reads every candidate and best_image passes on the one with the most texts exact.\n"
                              "   Its report has a line per candidate saying which text failed.\n"
                              "4. x2: RealESRGAN x2, then a MOSS pass at denoise 0.25 with the same model, prompt and seed.\n"
                              "5. A second Text Check reads the final image, and the Image Saver keeps the whole pipeline in the PNG.\n\n"
                              "Measured (3 seeds, RTX 5090, tools/RESULTS.md): 3 of the 12 candidates had all three texts exact;\n"
                              "seeds 1013 and 1015 gave one, seed 1014 none (then the closest is passed on and passed is false: change the seed).\n"
                              "Every text was spelled right on all 12: the failures were the title breaking into two lines below its box.\n"
                              "The check holds the image to your boxes; a taller title box is how you allow two lines.\n"
                              "The x2 pass kept every verdict on all three seeds. About 50-60 s a run; the x2 stage with both checks about 33 s;\n"
                              "the final check alone 2-3 s.\n\n"
                              "Models: HaDeS MOSS v1.0 Turbo in models/diffusion_models, RealESRGAN_x2plus.pth in models/upscale_models."}),
    "_layout": {"note": (0, -760), "load": (0, 0), "draft": (450, 0), "editor": (950, 0), "layout": (1550, 0), "enh": (1550, 600),
                "ks": (2050, 0), "candidates": (2050, 560), "check": (2500, 0), "check_report": (2500, 420),
                "upmodel": (2950, 0), "up": (2950, 150), "enc": (2950, 300), "ks2": (3350, 0), "check2": (3800, 0),
                "check2_report": (3800, 420), "save": (4250, 0), "tel": (4250, 560), "report": (4700, 560)},
    "_groups": [("1. Layout", ["draft", "editor", "layout", "enh"], "#335533"),
                ("2. Candidates and Text Check", ["ks", "candidates", "check", "check_report"], "#334466"),
                ("3. x2 and final check", ["upmodel", "up", "enc", "ks2", "check2", "check2_report", "save"], "#553355")],
}

EXAMPLES["HaDeS MOSS Suite - Merge Lab"] = {
    **loader(),  # SFT, its text encoder and VAE
    "base": ("UNETLoader", {"unet_name": BASE, "weight_dtype": "default"}),
    # 1. two ways to mix SFT and Base: the sixth video's TEST recipe (not a recommendation) and SLERP at equal weights
    "merge": ("HaDeSMossModelBlockMerger", {"model1": ("load", 0), "model2": ("base", 0), "layers_00_05": 0.0, "layers_06_11": 0.0,
                                            "layers_12_17": 0.0, "layers_18_23": 0.5, "layers_24_29": 0.5, "layers_30_35": 0.5,
                                            "layers_36_41": 0.0, "text_embedder": 0.0, "time_modulation": 0.0, "io": 0.0, "recipe_override": ""}),
    "slerp": ("HaDeSMossMultiModelMerger", {"model_1": ("load", 0), "model_2": ("base", 0), "method": "SLERP", "density": 0.5, "scale": 1.0,
                                            "seed": 0, "weight_1": 1.0, "weight_2": 1.0}),
    "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                  "hands in view, thick wool sweater, seagulls in the background."),
    "latent": latent(seed=1013),
    # 2. blind: the four models shuffled and numbered on one sheet; the key goes to a separate _key.json next to it
    "cmp": ("HaDeSMossCompareSampler", {"model_A": ("load", 0), "model_B": ("base", 0), "model_C": ("merge", 0), "model_D": ("slerp", 0),
                                        "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("latent", 0), "vae": ("load", 2),
                                        "seed": ("latent", 4), "steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple",
                                        "filename_prefix": "MOSS/merge_lab/HaDeS_MOSS_blind", "save": True, "embed_workflow": True,
                                        "prompt_info": ("enh", 6), "blind": True, "blind_seed": 0}),
    **telemetry(("load", 3), ("enh", 6), ("merge", 1), ("slerp", 1), ("latent", 3)),
    # 3. (muted) keep the winner: HMS v1 calibrated on the merge itself, then its recipe read back from the file
    "saver": ("HaDeSMossModelSaver", {"model": ("merge", 0), "clip": ("load", 1), "recipe": ("merge", 1),
                                      "filename_prefix": "MOSS_merge_HMS_v1", "precision": "HMS v1 (W4A8 / W6A8, calibrated)",
                                      "include_metadata": True, "custom_author": "HaDeS", "custom_model_title": "", "rounding": "stochastic",
                                      "hms_steps": 25, "hms_cfg": 2.5, "hms_sampler": "er_sde", "hms_scheduler": "simple"}, MUTED),
    "saver_info": ("PreviewAny", {"source": ("saver", 2)}, MUTED),
    "meta": ("HaDeSMossMetadataReader", {"lora_name": "(none)", "model_name": "(none)", "sha256": False}, MUTED),
    "meta_text": ("PreviewAny", {"source": ("meta", 0)}, MUTED),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Merge Lab (advanced)\n\n"
                              "Make two merges, judge them blind against their parents, keep the winner as a 3.96 GB file.\n\n"
                              "1. Merges of SFT (MOSS Loader) and Base (Load Diffusion Model):\n"
                              "   - Block Merger: the sixth video's TEST recipe, not a recommendation: half of Base in layers 18-35.\n"
                              "   - Multi-Model Merger: SLERP, equal weights.\n"
                              "   Change the sliders or the method: that is the experiment.\n"
                              "2. MOSS Compare Sampler, blind: SFT (A), Base (B), Block Merger (C), SLERP (D) shuffled and numbered on one\n"
                              "   sheet with the same prompt, seed and settings. Pick your favourite before you look at the key: it is in\n"
                              "   the _key.json next to the sheet (output/MOSS/merge_lab), never on the sheet. The key names each merge\n"
                              "   by how it was made: 'merge (blocks 18-35 x0.5): ...' and 'merge (SLERP): ...'.\n"
                              "   Suite Telemetry reads the loader, the enhancer and both mergers, not the sheet, so it does not reveal the key.\n"
                              "3. (muted) Keep the winner: MOSS Model Saver in HMS v1, calibrated on the merge itself, with the merger's\n"
                              "   recipe in the file; connect the winning merger to model and recipe. Then the Metadata Reader reads it back.\n\n"
                              "Measured (RTX 5090, tools/RESULTS.md): the blind sheet about 61 s (87 s with the first load).\n"
                              "Seed 1013, distance at 512 px (0-255): SFT - Base 48.2; the test recipe 34.3 from SFT, 41.2 from Base;\n"
                              "SLERP 35.1 from SFT, 40.6 from Base; the two merges 9.6 apart (seed 1014: 32.2).\n"
                              "HMS v1 of the test recipe: 7.6 min, 3.96 GB, 6.1 s an image against 13.3 s live. Against the live merge it kept\n"
                              "the scene on both seeds tried; on one the fisherman himself changed (glasses, a longer beard). Put the file in\n"
                              "models/diffusion_models and compare it with the live merge in a Compare Sampler before you keep it."}),
    "_layout": {"note": (0, -800), "load": (0, 0), "base": (0, 380), "merge": (450, 0), "slerp": (450, 620), "enh": (900, 0),
                "latent": (1400, 0), "cmp": (1850, 0), "tel": (2300, 0), "report": (2750, 0),
                "saver": (1850, 1050), "saver_info": (2300, 1050), "meta": (2750, 1050), "meta_text": (3200, 1050)},
    "_groups": [("1. Merges", ["load", "base", "merge", "slerp"], "#335533"),
                ("2. Blind comparison", ["enh", "latent", "cmp", "tel", "report"], "#334466"),
                ("3. Keep the winner: HMS v1 (muted)", ["saver", "saver_info", "meta", "meta_text"], "#553355")],
}

EXAMPLES["HaDeS MOSS Suite - Two Stages, Two Models"] = {
    **loader(BASE),  # Base, the text encoder and the VAE
    "sft": ("UNETLoader", {"unet_name": SFT, "weight_dtype": "default"}),
    "enh": prompt("Studio photograph of an elderly fisherman with a weathered face and a grey knitted cap, soft window light from the "
                  "left, shallow depth of field, 85mm lens, muted colors."),
    "latent": latent(seed=1000),
    # 1. Base + Turbo 8-steps v1.0 composes: the scene and the person
    "t1": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8}),
    "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler", turbo=("t1", 0)),
    "stage1": ("PreviewImage", {"images": ("ks", 1)}),
    # 2. SFT + Turbo 8-steps v0.7 redraws Base's latent at denoise 0.3 (exact): SFT's skin and detail on Base's person
    "t2": ("HaDeSMossTurbo", {"lora_name": TURBO_8STEPS, "strength": 1.0, "steps": 8}),
    "ks2": with_turbo(ksampler(("sft", 0), ("ks", 0), seed=("latent", 4)), sampler_name="euler", denoise=0.3,
                      denoise_mode="exact", turbo=("t2", 0)),
    "save": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_two_stage_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("t1", 1), ("ks", 2), ("t2", 1), ("ks2", 2)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Two Stages, Two Models (advanced)\n\n"
                              "1. Base + Turbo 8-steps v1.0 (8 steps, CFG 1) makes the picture: the scene and the person.\n"
                              "2. SFT + Turbo 8-steps v0.7 redraws Base's latent at denoise 0.3, denoise_mode exact: the same\n"
                              "   person, with SFT's skin texture, pores and wrinkles, a little warmer (stage 1 shows in the Preview).\n\n"
                              "Measured (tools/RESULTS.md), two neutral prompts x 16 seeds, ArcFace identity against Base's image:\n"
                              "  denoise 0.3: 0.80 (cafe woman) / 0.90 (fisherman portrait), every one of the 32 the same person;\n"
                              "  0.5: 0.66 / 0.85; 0.7: 0.51 / 0.73, faces start to turn into SFT's (eye colour, face shape).\n"
                              "So the people are Base's. East Asian faces, counted by eye on these two prompts (no ethnicity named):\n"
                              "  SFT alone about 14 / 16 and 16 / 16, Base alone and this workflow at 0.3 about 4 / 16 and 4 / 16.\n"
                              "Naming who you want in the prompt stays the reliable way.\n"
                              "Raise denoise for more of SFT, lower it to keep more of Base. About 6 s an image warm on an RTX 5090\n"
                              "(23 s the first time, both models loading). Telemetry's note on the turbo at denoise 0.30 refers to\n"
                              "its older measurements; this one is in RESULTS.\n\n"
                              "Models: SFT and Base in models/diffusion_models, both turbo LoRAs in models/loras (download links in the nodes)."}),
    "_layout": {"note": (0, -760), "load": (0, 0), "sft": (0, 380), "enh": (450, 0), "latent": (950, 0), "t1": (950, 450),
                "ks": (1400, 0), "stage1": (1400, 560), "t2": (1850, 450), "ks2": (2300, 0), "save": (2750, 0),
                "tel": (2750, 480), "report": (3200, 480)},
    "_groups": [("1. Base composes", ["load", "enh", "latent", "t1", "ks", "stage1"], "#335533"),
                ("2. SFT redraws at 0.3", ["sft", "t2", "ks2", "save", "tel", "report"], "#334466")],
}

EXAMPLES["HaDeS MOSS Suite - LoRA Surgery"] = {
    **loader(BASE),  # the text encoder and the VAE (and Base for the Block Merger)
    # Bulle d'Encre's base, rebuilt: SFT with 30 % of Base in layers 24-29 only
    "sft": ("UNETLoader", {"unet_name": SFT, "weight_dtype": "default"}),
    "bm": ("HaDeSMossModelBlockMerger", {"model1": ("sft", 0), "model2": ("load", 0), "layers_00_05": 0.0, "layers_06_11": 0.0,
                                         "layers_12_17": 0.0, "layers_18_23": 0.0, "layers_24_29": 0.3, "layers_30_35": 0.0,
                                         "layers_36_41": 0.0, "text_embedder": 0.0, "time_modulation": 0.0, "io": 0.0, "recipe_override": ""}),
    # 1. (muted) Bulle d'Encre minus its base: style and half a turbo in one LoRA (rank 64, 252 MB, about 100 s)
    "bulle": ("UNETLoader", {"unet_name": BULLE, "weight_dtype": "default"}, MUTED),
    "extract": ("HaDeSMossLoraExtractor", {"model_tuned": ("bulle", 0), "model_base": ("bm", 0), "rank": 64,
                                           "export_filename": "bulle_extracted", "overwrite_existing": False, "tuned_name": "Bulle d'Encre",
                                           "base_name": "SFT + 30% Base in layers 24-29 (Block Merger)"}, MUTED),
    "extract_info": ("PreviewAny", {"source": ("extract", 1)}, MUTED),
    # 2. (muted) the surgery: the turbo taken out with a negative weight; -0.30, not the recipe's -0.5 (measured: the extracted LoRA
    #    carries about two thirds of the half turbo, and -0.5 left a negative turbo that darkens the images)
    "surgery": ("HaDeSMossLoraMerger", {"model": ("bm", 0), "lora_a": "bulle_extracted.safetensors", "weight_a": 1.0, "lora_b": TURBO_V10,
                                        "weight_b": -0.3, "rank": 66, "export_filename": "bulle_style", "dynamic_energy": 0.0,
                                        "overwrite_existing": False}, MUTED),
    "surgery_info": ("PreviewAny", {"source": ("surgery", 1)}, MUTED),
    # 3. the style alone on its base, with the full turbo for 8 steps (switch the Multi-LoRA on once bulle_style exists)
    "loras": ("HaDeSMossMultiLora", {"model": ("bm", 0), "enabled": False, "loras": json.dumps(
        [{"name": "bulle_style.safetensors", "on": True, "strength": 1.0}, {"name": TURBO_V10, "on": True, "strength": 1.0}])}),
    "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                  "hands in view, thick wool sweater, seagulls in the background."),
    "latent": latent(seed=1013),
    "ks": ("HaDeSMossKSampler", {"model": ("loras", 0), "positive": ("enh", 0), "negative": ("enh", 1), "latent_image": ("latent", 0),
                                 "seed": ("latent", 4), "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                 "denoise": 1.0, "flow_shift": 0.0, "slg": "off", "vae": ("load", 2)}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_surgery_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("bm", 1), ("loras", 1), ("enh", 6), ("latent", 3), ("ks", 2)),
    # 4. (muted) one file: the style with the full turbo, then a rank-32 copy
    "onefile": ("HaDeSMossLoraMerger", {"model": ("bm", 0), "lora_a": "bulle_style.safetensors", "weight_a": 1.0, "lora_b": TURBO_V10,
                                        "weight_b": 1.0, "rank": 68, "export_filename": "bulle_style_turbo", "dynamic_energy": 0.0,
                                        "overwrite_existing": False}, MUTED),
    "resize": ("HaDeSMossLoraResize", {"model": ("bm", 0), "lora_name": "bulle_style_turbo.safetensors", "target_rank": 32,
                                       "export_filename": "bulle_style_turbo_r32", "dynamic_energy": 0.0, "overwrite_existing": False}, MUTED),
    "note": ("Note", {"text": "HaDeS MOSS Suite - LoRA Surgery (advanced)\n\n"
                              "Bulle d'Encre = SFT with 30% of Base in layers 24-29 + Turbo 8-steps v1.0 x0.5 + a style LoRA x0.8.\n"
                              "Extracting it gives style and half a turbo in one LoRA; this workflow takes the turbo out again.\n\n"
                              "1. (muted) LoRA Extractor: Bulle d'Encre minus its rebuilt base, rank 64 (about 100 s, 252 MB).\n"
                              "2. (muted) LoRA Merger with a negative weight: extracted x1.0 + Turbo v1.0 x-0.30 = the style alone.\n"
                              "   Why -0.30 and not the recipe's -0.5: the extracted LoRA carries only about two thirds of the half turbo\n"
                              "   (rank 64 and the bf16 bake lose some), measured on the weights. -0.5 leaves a negative turbo, and\n"
                              "   at 15 steps the images come out dark and muddy; -0.30 renders like the original style LoRA.\n"
                              "3. The style on its base with the full turbo (Multi-LoRA, switch it on once bulle_style exists):\n"
                              "   8 steps, CFG 1, euler / simple, under 4 s. For the style without turbo, switch the turbo row off and\n"
                              "   use 15 steps, CFG 2.5.\n"
                              "4. (muted) One file: the style + the full turbo (rank 68), then a rank-32 copy (126 MB), about 3.3 s.\n\n"
                              "Measured (tools/RESULTS.md), four prompts, distance in seeds (1.0 = as different as another seed):\n"
                              "  surgery -0.30 against the original style LoRA: 0.17 at 15 steps, 0.17 at 8 steps with the turbo\n"
                              "  (-0.5: 0.46 and 0.38; without surgery 0.55). Row order alone moves 0.12.\n"
                              "  one file against the two rows live 0.28 (bf16 factors move details at 8 steps), rank 32 against it 0.16.\n\n"
                              "The Extractor, Merger and Resize save in models/loras; the Merger takes negative weights (-2 to 2)."}),
    "_layout": {"note": (0, -760), "load": (0, 0), "sft": (0, 380), "bm": (450, 0), "bulle": (450, 1100), "extract": (900, 1100),
                "extract_info": (1350, 1100), "surgery": (900, 1600), "surgery_info": (1350, 1600), "loras": (900, 0), "enh": (1350, 0),
                "latent": (1850, 0), "ks": (2300, 0), "save": (2750, 0), "tel": (2750, 480), "report": (3200, 480),
                "onefile": (1850, 1600), "resize": (2300, 1600)},
    "_groups": [("1-2. Extract and cut the turbo out (muted)", ["bulle", "extract", "extract_info", "surgery", "surgery_info"], "#553355"),
                ("3. The style + the full turbo, 8 steps", ["loras", "enh", "latent", "ks", "save", "tel", "report"], "#335533"),
                ("4. One file (muted)", ["onefile", "resize"], "#334466")],
}

EXAMPLES["HaDeS MOSS Suite - Fixed Pose"] = {
    **loader(BASE),
    # 1. one depth map holds the pose; change only the prompt for another character in the same pose
    "loras": ("HaDeSMossMultiLora", {"model": ("load", 0), "enabled": True,
                                     "loras": json.dumps([{"name": CONTROL_ADAPTER, "on": True, "strength": 1.0}])}),
    # the map is made here: MOSS Depth Map runs Depth Anything V2 with the attention scaled once (comfyui_controlnet_aux's own node
    # gives a blur with no outline on our install, tools/RESULTS.md); near is white
    "photo": ("LoadImage", {"image": "pose_photo.png"}),
    "depth": ("HaDeSMossDepthMap", {"image": ("photo", 0), "ckpt_name": DEPTH, "resolution": 1024}),
    "map": ("PreviewImage", {"images": ("depth", 0)}),
    "enh": prompt("Oil painting of a medieval knight in weathered steel armor mending a chainmail cloak on a stone castle parapet at "
                  "sunset, warm torches, sea in the background.", negative="worst quality, low quality"),
    "latent": latent(1013),
    "ctrl": ("HaDeSMossControl", {"positive": ("enh", 0), "negative": ("enh", 1), "vae": ("load", 2), "latent": ("latent", 0),
                                  "depth_map": ("depth", 0), "color_mode": "off (depth only)", "colors": 8, "blur": 4.0,
                                  "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8}),
    "ks": with_turbo(ksampler(("loras", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler", positive=("ctrl", 0),
                     negative=("ctrl", 1)),
    "stage1": ("PreviewImage", {"images": ("ks", 1)}),
    # 2. the same latent redrawn without the adapter and without control, denoise 0.3 (exact): the pose stays, the detail comes back
    "ks2": with_turbo(ksampler(("load", 0), ("ks", 0), seed=("latent", 4)), sampler_name="euler", denoise=0.3, denoise_mode="exact"),
    "stage2": ("PreviewImage", {"images": ("ks2", 1)}),
    # 3. x2: RealESRGAN, then a MOSS pass at denoise 0.25 (Base + the turbo, no control)
    "upmodel": ("UpscaleModelLoader", {"model_name": UPSCALER}),
    "up": ("ImageUpscaleWithModel", {"upscale_model": ("upmodel", 0), "image": ("ks2", 1)}),
    "enc": ("VAEEncode", {"pixels": ("up", 0), "vae": ("load", 2)}),
    "ks3": with_turbo(ksampler(("load", 0), ("enc", 0), seed=("latent", 4)), sampler_name="euler", denoise=0.25),
    "save": ("HaDeSMossImageSaver", {"images": ("ks3", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_fixed_pose_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("loras", 1), ("enh", 6), ("latent", 3), ("ctrl", 3), ("ks", 2), ("ks2", 2), ("ks3", 2)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Fixed Pose (advanced)\n\n"
                              "One depth map holds the pose; change only the prompt for another character in the same pose.\n\n"
                              "1. Base + the control adapter (moss-color-depth-control, keep it at 1.0) + Turbo 8-steps v1.0, depth only,\n"
                              "   8 steps, CFG 1: the pose from the map (near is white). About 3.1 s on an RTX 5090.\n"
                              "2. The same latent redrawn by Base + the turbo without the adapter and without control, denoise 0.3\n"
                              "   (exact): the adapter's image is soft; this pass brings back skin pores, wrinkles, veins and metal\n"
                              "   detail and keeps the pose. About 3 s more.\n"
                              "3. x2: RealESRGAN x2, then a MOSS pass at denoise 0.25. 18.2 s for the whole workflow, warm.\n\n"
                              "Measured (tools/RESULTS.md), three characters x 4 seeds (a knight, a potter, an astronaut), pose =\n"
                              "Depth Anything V2 of the result against the map (correlation, 1 = the same depth):\n"
                              "  without control 0.62, with control 0.977, after the 0.3 pass 0.976, after the x2 0.976.\n"
                              "  Denoise 0.4 and 0.5 keep the pose too (0.976, 0.974) and change the picture more.\n"
                              "The map carries more than the pose: build, head and hands come from the photo (the knight got the\n"
                              "  fisherman's beard; the potter, asked in her thirties, looks older in all four seeds).\n\n"
                              "Making the map: load your photo (pose_photo.png here) and MOSS Depth Map makes it, Depth Anything V2\n"
                              "  with the attention scaled once (needs depth_anything_v2_vitl_hf.safetensors in models/depth_anything:\n"
                              "  model.safetensors of depth-anything/Depth-Anything-V2-Large-hf, 1.34 GB; the node downloads nothing).\n"
                              "  comfyui_controlnet_aux 1.1.6's own node gave a blur with no outline on our install; the control then\n"
                              "  follows only the rough layout. MOSS Depth Map's map matches the clean map measured (1 / 255 at most). Look at the\n"
                              "  map first: it must show the silhouette.\n"
                              "Telemetry's notes on the turbo at denoise 0.30 / 0.25 refer to its older measurements; these are in RESULTS.\n\n"
                              "Models: the adapter (darask0/MOSS-Image-color-depth-control) and the turbo in models/loras,\n"
                              "RealESRGAN_x2plus.pth in models/upscale_models."}),
    "_layout": {"note": (0, -760), "load": (0, 0), "loras": (0, 380), "enh": (450, 0), "latent": (950, 0), "photo": (0, 620),
                "depth": (450, 620), "map": (950, 420), "ctrl": (1400, 0), "turbo": (1400, 620), "ks": (1850, 0), "stage1": (1850, 600),
                "ks2": (2300, 0), "stage2": (2300, 600), "upmodel": (2750, 0), "up": (2750, 150), "enc": (2750, 300), "ks3": (3150, 0),
                "save": (3600, 0), "tel": (3600, 480), "report": (4050, 480)},
    "_groups": [("1. The pose from the depth map (control, 8 steps)",
                 ["loras", "photo", "depth", "map", "enh", "latent", "ctrl", "turbo", "ks", "stage1"], "#335533"),
                ("2. Redraw without control at 0.3", ["ks2", "stage2"], "#334466"),
                ("3. x2", ["upmodel", "up", "enc", "ks3", "save", "tel", "report"], "#553355")],
}

EXAMPLES["HaDeS MOSS Suite - Low VRAM"] = {
    # Base in HMS v1 (3.96 GB) + the w4a8 text encoder (7.3 GB) + Turbo 8-steps v1.0: 11.6 GB of files with the VAE instead of 20.3
    "load": ("HaDeSMossLoader", {"unet_name": HMS_BASE, "clip_name": TE_W4A8, "vae_name": VAE, "weight_dtype": "default",
                                 "clip_device": "default"}),
    "enh": prompt("Photograph of an old fisherman with a grey beard mending a net on a wooden dock at sunrise, his face and weathered "
                  "hands in view, thick wool sweater, seagulls in the background."),
    "latent": latent(seed=1013),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V10, "strength": 1.0, "steps": 8}),
    "ks": with_turbo(ksampler(("load", 0), ("latent", 0), seed=("latent", 4)), sampler_name="euler", steps=8, cfg=1.0),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_low_vram_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("enh", 6), ("latent", 3), ("turbo", 1), ("ks", 2)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Low VRAM (advanced)\n\n"
                              "The smallest published files: Base in HMS v1 (MOSS-Image_Base_HMS_v1, 3.96 GB) and the w4a8 text\n"
                              "encoder (qwen3.5_9b_w4a8_gptq, 7.3 GB), with Turbo 8-steps v1.0 (8 steps, CFG 1). 11.6 GB of files with\n"
                              "the VAE, against 20.3 GB for Base bf16 + the int8 text encoder.\n\n"
                              "Measured on an RTX 5090 (tools/RESULTS.md), a new prompt each image, against Base bf16 + int8 + the turbo:\n"
                              "  whole card: 2.4 s an image (3.6 s), peak VRAM 10.8 GB (19.5 GB);\n"
                              "  ComfyUI limited to about 8 GB (--reserve-vram 24, an emulation, not a smaller card): 2.7 s (4.5 s),\n"
                              "  peak RAM of ComfyUI 5.2 GB (8.3 GB). First image 5.7 s (8.0 s).\n"
                              "ComfyUI moves weights between RAM and VRAM by itself, so the full files also ran in 8 GB here, 1.7x\n"
                              "  slower; on your card and PCIe link the gap can differ.\n"
                              "Images: 0.52 of a seed's difference from the full files (0.29 of it from the text encoder);\n"
                              "  the harbor sign spelled right in 7 of 8 texts (the full files 8 of 8).\n\n"
                              "Models: MOSS-Image_Base_HMS_v1 (huggingface.co/DeVilDoNia/MOSS-Image-HMS) in models/diffusion_models,\n"
                              "qwen3.5_9b_w4a8_gptq (Comfy-Org/MOSS-Image) in models/text_encoders, the turbo LoRA in models/loras.\n"
                              "Another model to HMS v1: the HMS v1 Converter example (it needs the bf16 model in memory once).\n\n"
                              "Needs HaDeS MOSS Suite 1.0.2 or later: 1.0.0 and 1.0.1 refused every LoRA on an HMS v1 model."}),
    "_layout": {"note": (0, -700), "load": (0, 0), "enh": (450, 0), "latent": (950, 0), "turbo": (950, 450), "ks": (1400, 0),
                "save": (1850, 0), "tel": (1850, 480), "report": (2300, 480)},
    "_groups": [("Base in HMS v1 + the w4a8 text encoder + Turbo 8-steps v1.0", ["load", "enh", "latent", "turbo", "ks", "save", "tel",
                                                                                "report"], "#335533")],
}

# Anime to Photo: an anime or cartoon drawing to a live-action photograph (Advanced workflow #7); the graph measured in tools/RESULTS.md,
# "Anime to Photo workflow and HaDeS MOSS Edit Anime2Photo SFT v0.1"
A2P_EDIT = "HaDeS-MOSS-Edit-Anime2Photo-SFT-v0.1.safetensors"
MODEL_FILES[A2P_EDIT] = ("loras", f"https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Edit/resolve/main/{A2P_EDIT}")
A2P_NEG = "worst quality, bad anatomy, jpeg artifact"
A2P_INSTRUCTION = ('Write a faithful, detailed description of the attached scene as a live-action\n'
          'photograph. Begin with “A live-action photograph of” and write in English.\n'
          'Describe the finished photograph as if the scene had been captured by a real\n'
          'camera.\n'
          '\n'
          'Preserve the number of people, who is on the left or right, their poses,\n'
          'gestures, points of contact, gaze direction, and expressions. Keep the\n'
          'original camera angle, perspective, framing, foreground and background\n'
          'layout, and placement of visible objects. If a person or object is cropped\n'
          'by the frame, preserve what is visible.\n'
          '\n'
          'For each person, explicitly name the visible hair color, any secondary tones,\n'
          'and the iris color when discernible. Preserve distinctive features such as\n'
          'the hair silhouette, parting, uneven fringe, and long side locks. Keep\n'
          'unusual colors as shown, including pale blue, silver, or vivid colored hair\n'
          'and eyes. Render unusual hair colors as plausible dyed hair with individual\n'
          'strands, and vivid eye colors with realistic iris texture.\n'
          '\n'
          'Preserve the design, colors, layering, and fit of clothing, along with\n'
          'accessories, tattoos, and visible markings. Describe small identifying\n'
          'details and where they appear. Quote clearly legible text exactly.\n'
          '\n'
          'For clearly adult subjects, preserve the clothing, coverage, nudity, and\n'
          'degree of intimacy visible in the reference. Describe these details in\n'
          'neutral, precise photographic language. Keep the same framing and visible\n'
          'body areas. Do not invent clothing, coverings, props, or obstructions, infer\n'
          "hidden anatomy, or add or intensify sexual activity. When a person's age is\n"
          'ambiguous, describe them in a non-sexual way.\n'
          '\n'
          'Give people plausible facial proportions, naturally sized eyes, and natural\n'
          'skin texture. Render fabrics, props, and scenery as physical materials with\n'
          'believable seams, folds, surface texture, and reflections where visible.\n'
          'Preserve the visible palette and the direction, color, and softness of the\n'
          'original light. Describe contrasting light and shadow separately, such as\n'
          "cool blue shadows and warm orange rim light, when present. If an object's\n"
          'underlying color is uncertain, describe the hue it visibly has in the scene.\n'
          '\n'
          'Use only details supported by the reference. Return one cohesive description\n'
          'of the finished photograph without mentioning the source medium or the\n'
          'conversion process.\n'
          '\n'
          '\n'
          '\n'
          '\n'
          '\n'
          "State each person's skin tone exactly as it is drawn (for example fair, light, light tan, olive, tan, brown, dark brown); do not darken or lighten it. Name each hair color with the plain color word and the tint that is drawn (for example silver with a lavender tint, pastel pink, platinum blonde), not a stronger hue.")

EXAMPLES["HaDeS MOSS Suite - Anime to Photo"] = {
    **loader(SFT),
    "img": ("LoadImage", {"image": "ramen_sign.png"}),
    "depth": ("HaDeSMossDepthMap", {"image": ("img", 0), "ckpt_name": DEPTH, "resolution": 1024}),
    "map": ("PreviewImage", {"images": ("depth", 0)}),
    "loras": ("HaDeSMossMultiLora", {"model": ("load", 0), "enabled": True,
                                     "loras": json.dumps([{"name": CONTROL_ADAPTER, "on": True, "strength": 1.0},
                                                          {"name": A2P_EDIT, "on": True, "strength": 1.0}])}),
    # 1. Qwen looks at the drawing and writes it as a photograph (the skin / hair paragraph stops it darkening skin)
    "desc": ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "image": ("img", 0), "idea": A2P_INSTRUCTION, "mode": "detailed",
                                         "width": 768, "height": 1024, "temperature": 0.35, "seed": 1013, "max_tokens": 1024,
                                         "negative": A2P_NEG, "edit_format": "off", "edit_megapixels": 0.75}),
    "text": ("PreviewAny", {"source": ("desc", 2)}),
    # 2. that text as written + the drawing as the edit reference (0.75 MP); its width / height size the latent
    "enh": ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "image": ("img", 0), "vae": ("load", 2), "idea": ("desc", 2),
                                        "mode": "as written", "width": 768, "height": 1024, "temperature": 0.7, "seed": 1013,
                                        "max_tokens": 1024, "negative": A2P_NEG, "edit_format": "Moss-Image-Edit", "edit_megapixels": 0.75}),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": ("enh", 4), "custom_height": ("enh", 5),
                                   "batch_size": 1, "seed": 1200}),
    # 3. depth only: the colour map at strength 1 keeps the cartoon look
    "ctrl": ("HaDeSMossControl", {"positive": ("enh", 0), "negative": ("enh", 1), "vae": ("load", 2), "latent": ("latent", 0),
                                  "depth_map": ("depth", 0), "color_mode": "off (depth only)", "colors": 8, "blur": 4.0,
                                  "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}),
    "turbo": ("HaDeSMossTurbo", {"lora_name": FAITHFUL, "strength": 1.0, "steps": 8, "cfg": 3.0, "sampler_name": "euler",
                                 "scheduler": "simple", "enabled": True}),
    "ks": ("HaDeSMossKSampler", {"model": ("loras", 0), "positive": ("ctrl", 0), "negative": ("ctrl", 1), "latent_image": ("latent", 0),
                                 "vae": ("load", 2), "turbo": ("turbo", 0), "seed": ("latent", 4), "steps": 8, "cfg": 3.0,
                                 "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "flow_shift": 0.0, "slg": "off",
                                 "denoise_mode": "steps / denoise (core)"}),
    "stage1": ("PreviewImage", {"images": ("ks", 1)}),
    # 4. a short second pass at denoise 0.3 (exact), 2 steps with Turbo v0.7
    "turbo2": ("HaDeSMossTurbo", {"lora_name": TURBO_8STEPS, "strength": 1.0, "steps": 2, "cfg": 1.0, "sampler_name": "euler",
                                  "scheduler": "simple", "enabled": True}),
    "ks2": ("HaDeSMossKSampler", {"model": ("loras", 0), "positive": ("ctrl", 0), "negative": ("ctrl", 1), "latent_image": ("ks", 0),
                                  "vae": ("load", 2), "turbo": ("turbo2", 0), "seed": ("latent", 4), "steps": 2, "cfg": 1.0,
                                  "sampler_name": "euler", "scheduler": "simple", "denoise": 0.3, "flow_shift": 0.0, "slg": "off",
                                  "denoise_mode": "exact"}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_anime_to_photo_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    **telemetry(("load", 3), ("loras", 1), ("depth", 1), ("desc", 6), ("enh", 6), ("latent", 3), ("ctrl", 3), ("ks", 2)),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Anime to Photo (advanced)\n\n"
                              "An anime or cartoon drawing to a live-action photograph that keeps the people, pose, framing and clothes.\n"
                              "Load the drawing in LoadImage and queue. Five steps:\n"
                              "1. MOSS Depth Map: the drawing's depth (near is white). Look at it: the pose and the framing come from it.\n"
                              "2. Prompt Enhancer (detailed): Qwen describes the drawing as a live-action photograph. Read the text\n"
                              "   in the preview; if a color is wrong (Qwen tends to write silver-lavender hair as pale blue), copy\n"
                              "   the text into the second Enhancer's idea, fix the word and queue again.\n"
                              "3. Prompt Enhancer (as written): that text + the drawing as the edit reference (Moss-Image-Edit, 0.75 MP).\n"
                              "   Its width / height size the latent: the photo keeps the drawing's aspect ratio. For a variation, try\n"
                              "   edit_format ai-toolkit (another photo); ai-toolkit (kv_cache off) gives a polished anime version instead.\n"
                              "4. SFT + the control adapter + the edit LoRA + MOSS Control, depth only, Turbo Faithful\n"
                              "   8 steps CFG 3 (Turbo SFT v1.0 at CFG 1 keeps the colors closer but the faces look like dolls).\n"
                              "   The color map is off on purpose: at strength 1 it keeps the flat cartoon colors.\n"
                              "5. A second pass at denoise 0.3 (exact), 2 steps with Turbo v0.7.\n\n"
                              "Measured (tools/RESULTS.md), 6 drawings x 2 seeds: depth r 0.981 (min 0.953), color distance dE 16.2;\n"
                              "without the edit LoRA or the edit reference 0.976-0.978 and 19.5-21.0. By eye the edit LoRA made a clear\n"
                              "difference on 3 of the 6 (the flat cartoon, anime eyes). About 12 s a run on an RTX 5090, warm.\n"
                              "Very deformed cartoons (big head, short body) keep their proportions: the depth map holds them.\n"
                              "The first description after starting ComfyUI can differ from later runs with the same seed.\n\n"
                              "Models in models/loras: moss-color-depth-control (darask0/MOSS-Image-color-depth-control) and the edit LoRA\n"
                              "HaDeS-MOSS-Edit-Anime2Photo-SFT-v0.1 (DeVilDoNia/HaDeS-MOSS-Edit): download these two by hand;\n"
                              "Turbo Faithful v0.1 and Turbo v0.7 (DeVilDoNia/HaDeS-MOSS-Turbo); depth_anything_v2_vitl_hf.safetensors\n"
                              "(model.safetensors of depth-anything/Depth-Anything-V2-Large-hf) in models/depth_anything.\n\n"
                              "Needs HaDeS MOSS Suite 1.0.3 or later: with 1.0.2 MOSS Multi-LoRA drops the edit LoRA's embedder\n"
                              "part next to the control adapter, and the next run stops with 'shapes do not fit this model'."}),
    "_layout": {"note": (0, -800), "load": (0, 0), "img": (0, 380), "loras": (450, 0), "depth": (450, 380), "map": (450, 620),
                "desc": (900, 0), "text": (900, 760), "enh": (1400, 0), "latent": (1400, 760), "ctrl": (1900, 0), "turbo": (1900, 500),
                "ks": (2350, 0), "stage1": (2350, 820), "turbo2": (2800, 500), "ks2": (2800, 0), "save": (3250, 0), "tel": (3250, 700),
                "report": (3700, 700)},
    "_groups": [("1. The drawing, its depth and the models", ["load", "img", "loras", "depth", "map"], "#335533"),
                ("2. Describe it as a photograph", ["desc", "text", "enh", "latent"], "#334466"),
                ("3. Generate (depth only)", ["ctrl", "turbo", "ks", "stage1"], "#553355"),
                ("4. Second pass at 0.3", ["turbo2", "ks2", "save", "tel", "report"], "#335555")],
}

# Photo to Anime: a photograph to an anime drawing, two styles from one photo (Advanced workflow #8); the graphs measured in
# tools/RESULTS.md, "Photo to Anime workflow". The illustration branch is the user's recipe as built (U); the manga branch swaps the edit
# LoRA for akhaliq's armV5 general edit LoRA at 0.75 (Apache 2.0) and asks for Japanese TV anime character design (RV75)
P2A_ARMV5 = "armV5-moss-edit-lora.safetensors"
MODEL_FILES[P2A_ARMV5] = ("loras", f"https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ/resolve/main/{P2A_ARMV5}")
P2A_NEG = 'photorealistic, live action, CGI, 3D render, plastic skin, heavy photographic grain, airbrushed shading, extra fingers, watermark'
P2A_ILLUSTRATION = ('Write one English image prompt describing the finished scene as a hand-drawn 2D Japanese anime film still. Begin '
          'with "A hand-drawn 2D anime film still of". Identify the scene and main subjects in the opening sentence, then '
          'describe their arrangement and the visible details.\n'
          '\n'
          'Keep the exact composition of the reference: camera angle, perspective, crop, number of subjects, left and right '
          "positions, poses, hand gestures, gaze and expressions. Preserve each person's apparent age, skin tone, facial "
          'structure, hairstyle and visible eye color. Keep the clothing, accessories, props and background arrangement. '
          'Preserve the visible palette and the direction and color of the light. Quote clearly legible text verbatim. Omit '
          'details that cannot be seen.\n'
          '\n'
          'Translate the image into expressive, human-drawn linework, clean cel shading with distinct shadow shapes, simplified '
          'highlights and hand-painted anime backgrounds. Keep natural proportions. Draw faces, hair, cloth, skin and scenery '
          'in the same 2D style. Describe the finished illustration in one cohesive paragraph, without explaining the conversion. '
          'End with "Clean ink contours, flat cel colors and hand-painted 2D anime scenery."')
P2A_MANGA = ('Write one English image prompt describing the finished scene as a screenshot from a modern Japanese TV anime. '
          'Begin with "A Japanese anime screenshot of". Identify the scene and main subjects in the opening sentence, then '
          'describe their arrangement and the visible details.\n'
          '\n'
          'Keep the exact composition of the reference: camera angle, perspective, crop, number of subjects, left and right '
          "positions, poses, hand gestures, gaze and expressions. Keep each person's apparent age, skin tone, hairstyle, "
          'hair color and eye color. Keep the clothing, accessories, props and background arrangement. Preserve the visible '
          'palette and the direction and color of the light. Quote clearly legible text verbatim. Omit details that cannot '
          'be seen.\n'
          '\n'
          "Draw every person with anime character design: large expressive anime eyes with bright catchlights in the person's "
          'own eye color, a small simple nose, a small mouth, a smooth face with minimal shading, and hair drawn as solid '
          'clumps with sharp highlight bands. Use thin, even line art, two-tone cel shading with hard shadow edges and flat '
          'colors. Paint the background as a detailed anime background painting. Draw faces, hair, cloth, skin and scenery '
          'in the same anime style, with nothing photographic left. Describe the finished frame in one cohesive paragraph, '
          'without explaining the conversion. End with "Japanese anime style, anime screencap, cel shading, clean line art."\n'
          '\n'
          'For every person, including anyone seen from behind or in profile, state the skin tone exactly as it appears (for '
          'example fair, light, olive, tan, medium brown, dark brown, deep brown) and name a clearly visible ethnicity plainly '
          '(for example a Black woman, a South Asian woman, an East Asian man); do not darken or lighten anyone. Name each '
          'hair color and texture with plain words (for example short black coily hair) and each eye color as it appears.')


def p2a_branch(s, instruction, loras):
    """One style: its Multi-LoRA, description, edit-reference encode, latent, depth control and sampler (names end in `s`)."""
    return {
        "loras" + s: ("HaDeSMossMultiLora", {"model": ("load", 0), "enabled": True, "loras": json.dumps(loras)}),
        "desc" + s: ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "image": ("img", 0), "idea": instruction, "mode": "detailed",
                                                 "width": 768, "height": 1024, "temperature": 0.35, "seed": 1013, "max_tokens": 1024,
                                                 "negative": P2A_NEG, "edit_format": "off", "edit_megapixels": 0.75}),
        "text" + s: ("PreviewAny", {"source": ("desc" + s, 2)}),
        "enh" + s: ("HaDeSMossPromptEnhancer", {"clip": ("load", 1), "image": ("img", 0), "vae": ("load", 2), "idea": ("desc" + s, 2),
                                                "mode": "as written", "width": 768, "height": 1024, "temperature": 0.7, "seed": 1013,
                                                "max_tokens": 1024, "negative": P2A_NEG, "edit_format": "Moss-Image-Edit",
                                                "edit_megapixels": 0.75}),
        "latent" + s: ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": ("enh" + s, 4),
                                           "custom_height": ("enh" + s, 5), "batch_size": 1, "seed": 1200}),
        "ctrl" + s: ("HaDeSMossControl", {"positive": ("enh" + s, 0), "negative": ("enh" + s, 1), "vae": ("load", 2),
                                          "latent": ("latent" + s, 0), "depth_map": ("depth", 0), "color_mode": "off (depth only)",
                                          "colors": 8, "blur": 4.0, "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}),
        "turbo" + s: ("HaDeSMossTurbo", {"lora_name": FAITHFUL, "strength": 1.0, "steps": 8, "cfg": 3.0, "sampler_name": "euler",
                                         "scheduler": "simple", "enabled": True}),
        "ks" + s: ("HaDeSMossKSampler", {"model": ("loras" + s, 0), "positive": ("ctrl" + s, 0), "negative": ("ctrl" + s, 1),
                                         "latent_image": ("latent" + s, 0), "vae": ("load", 2), "turbo": ("turbo" + s, 0),
                                         "seed": ("latent" + s, 4), "steps": 8, "cfg": 3.0, "sampler_name": "euler", "scheduler": "simple",
                                         "denoise": 1.0, "flow_shift": 0.0, "slg": "off", "denoise_mode": "steps / denoise (core)"}),
    }


EXAMPLES["HaDeS MOSS Suite - Photo to Anime"] = {
    **loader(SFT),
    "img": ("LoadImage", {"image": "photo.png"}),
    "depth": ("HaDeSMossDepthMap", {"image": ("img", 0), "ckpt_name": DEPTH, "resolution": 1024}),
    "map": ("PreviewImage", {"images": ("depth", 0)}),
    # A. illustration: the edit LoRA at 0.25, then a short pass at denoise 0.3 (exact), 2 steps with Turbo v0.7
    **p2a_branch("_i", P2A_ILLUSTRATION, [{"name": CONTROL_ADAPTER, "on": True, "strength": 1.0},
                                          {"name": A2P_EDIT, "on": True, "strength": 0.25}]),
    "stage1_i": ("PreviewImage", {"images": ("ks_i", 1)}),
    "turbo2_i": ("HaDeSMossTurbo", {"lora_name": TURBO_8STEPS, "strength": 1.0, "steps": 2, "cfg": 1.0, "sampler_name": "euler",
                                    "scheduler": "simple", "enabled": True}),
    "ks2_i": ("HaDeSMossKSampler", {"model": ("loras_i", 0), "positive": ("ctrl_i", 0), "negative": ("ctrl_i", 1),
                                    "latent_image": ("ks_i", 0), "vae": ("load", 2), "turbo": ("turbo2_i", 0), "seed": ("latent_i", 4),
                                    "steps": 2, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 0.3,
                                    "flow_shift": 0.0, "slg": "off", "denoise_mode": "exact"}),
    "save_i": ("HaDeSMossImageSaver", {"images": ("ks2_i", 1), "metadata": ("tel_i", 1),
                                       "filename_prefix": "MOSS/HaDeS_MOSS_photo_to_anime_illustration_%seed%", "hashes": True,
                                       "embed_workflow": True}),
    "tel_i": ("HaDeSMossSuiteTelemetry", {"report_title": "Photo to Anime - illustration", "info_1": ("load", 3), "info_2": ("loras_i", 1),
                                          "info_3": ("depth", 1), "info_4": ("desc_i", 6), "info_5": ("enh_i", 6),
                                          "info_6": ("latent_i", 3), "info_7": ("ctrl_i", 3), "info_8": ("ks_i", 2)}),
    "report_i": ("PreviewAny", {"source": ("tel_i", 0)}),
    # B. manga: armV5 at 0.75 instead of the edit LoRA, Japanese TV anime character design, no second pass
    **p2a_branch("_m", P2A_MANGA, [{"name": CONTROL_ADAPTER, "on": True, "strength": 1.0},
                                   {"name": P2A_ARMV5, "on": True, "strength": 0.75}]),
    "save_m": ("HaDeSMossImageSaver", {"images": ("ks_m", 1), "metadata": ("tel_m", 1),
                                       "filename_prefix": "MOSS/HaDeS_MOSS_photo_to_anime_manga_%seed%", "hashes": True,
                                       "embed_workflow": True}),
    "tel_m": ("HaDeSMossSuiteTelemetry", {"report_title": "Photo to Anime - manga", "info_1": ("load", 3), "info_2": ("loras_m", 1),
                                          "info_3": ("depth", 1), "info_4": ("desc_m", 6), "info_5": ("enh_m", 6),
                                          "info_6": ("latent_m", 3), "info_7": ("ctrl_m", 3), "info_8": ("ks_m", 2)}),
    "report_m": ("PreviewAny", {"source": ("tel_m", 0)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Photo to Anime (advanced)\n\n"
                              "A photograph to an anime drawing that keeps the people, pose, framing and clothes, in two styles at once:\n"
                              "A. Illustration: a hand-drawn 2D anime film still, painterly and close to the photo.\n"
                              "B. Manga: Japanese TV anime character design (big anime eyes, cel shading, clean line art).\n"
                              "Load the photo in LoadImage and queue: both run. To run one style only, select the other style's\n"
                              "group and bypass it (Ctrl+B).\n\n"
                              "1. MOSS Depth Map: the photo's depth (near is white). The pose and the framing come from it.\n"
                              "2. Prompt Enhancer (detailed): Qwen describes the photo as the drawing. Read the text in the preview;\n"
                              "   to fix a word, copy the text into the second Enhancer's idea, fix it and queue again.\n"
                              "3. Prompt Enhancer (as written): that text + the photo as the edit reference (Moss-Image-Edit, 0.75 MP).\n"
                              "   Its width / height size the latent: the drawing keeps the photo's aspect ratio.\n"
                              "4. SFT + the control adapter + MOSS Control, depth only, Turbo Faithful 8 steps CFG 3.\n"
                              "   Illustration: the Anime2Photo edit LoRA at 0.25, then a pass at denoise 0.3 (exact) with Turbo v0.7.\n"
                              "   Manga: akhaliq's armV5 edit LoRA at 0.75 (at 1.0 the faces stay half real, at 0.5 the background\n"
                              "   drifts); the manga description names each person's skin tone and eye color, so they stay.\n\n"
                              "Measured (tools/RESULTS.md), 6 photos x 2 seeds, depth r against the photo / color distance dE:\n"
                              "illustration 0.991 / 10.4, manga 0.991 / 15.9. Without the photo as edit reference the drawing\n"
                              "is more anime but less faithful (dE about 25) and Qwen lightens dark skin.\n"
                              "Both styles: about 20 s a photo on an RTX 5090, warm; about 13 s when only the seed changes.\n\n"
                              "Models in models/loras: moss-color-depth-control (darask0/MOSS-Image-color-depth-control),\n"
                              "HaDeS-MOSS-Edit-Anime2Photo-SFT-v0.1 (DeVilDoNia/HaDeS-MOSS-Edit) and armV5-moss-edit-lora\n"
                              "(akhaliq/MOSS-Image-Edit-HQ, Apache 2.0): download these three by hand; Turbo Faithful v0.1 and\n"
                              "Turbo v0.7 (DeVilDoNia/HaDeS-MOSS-Turbo); depth_anything_v2_vitl_hf.safetensors (model.safetensors of\n"
                              "depth-anything/Depth-Anything-V2-Large-hf) in models/depth_anything.\n\n"
                              "Needs HaDeS MOSS Suite 1.0.3 or later (the edit LoRAs next to the control adapter)."}),
    "_layout": {"note": (0, -800), "load": (0, 0), "img": (0, 380), "depth": (0, 1100), "map": (0, 1400),
                "loras_i": (450, 0), "desc_i": (900, 0), "text_i": (900, 760), "enh_i": (1400, 0), "latent_i": (1400, 760),
                "ctrl_i": (1900, 0), "turbo_i": (1900, 500), "ks_i": (2350, 0), "stage1_i": (2350, 820), "turbo2_i": (2800, 580),
                "ks2_i": (2800, 0), "save_i": (3250, 0), "tel_i": (3250, 700), "report_i": (3700, 700),
                "loras_m": (450, 1900), "desc_m": (900, 1900), "text_m": (900, 2660), "enh_m": (1400, 1900), "latent_m": (1400, 2660),
                "ctrl_m": (1900, 1900), "turbo_m": (1900, 2400), "ks_m": (2350, 1900), "save_m": (2800, 1900), "tel_m": (2800, 2600),
                "report_m": (3250, 2600)},
    "_groups": [("1. The photo and its depth", ["load", "img", "depth", "map"], "#335533"),
                ("A. Illustration (the Anime2Photo edit LoRA at 0.25 + a pass at 0.3)",
                 ["loras_i", "desc_i", "text_i", "enh_i", "latent_i", "ctrl_i", "turbo_i", "ks_i", "stage1_i", "turbo2_i", "ks2_i",
                  "save_i", "tel_i", "report_i"], "#334466"),
                ("B. Manga (armV5 at 0.75)", ["loras_m", "desc_m", "text_m", "enh_m", "latent_m", "ctrl_m", "turbo_m", "ks_m", "save_m",
                                              "tel_m", "report_m"], "#553355")],
}

DEV_EXAMPLE_TITLES = {"HaDeS MOSS Suite - Dev Tools", "HaDeS MOSS Suite - Stage Metadata (Dev)"}
EXAMPLES["HaDeS MOSS Suite - Styles"] = {
    # the twelfth video tutorial (tools/moss_video.py styles_video): the Prompt Enhancer's style list on Sakuga8, the video's short prompt,
    # seed 1200, 1344 x 1792; tools/RESULTS.md, "Style list on Sakuga8: long prompt against short prompt"
    **loader(SAKUGA8),
    "enh": prompt("An adult woman in a long red coat holding a cup of coffee on a city street at sunset.", seed=1,
                  negative="worst quality, bad anatomy, jpeg artifacts, 3D render, realistic", style="Ukiyo-e woodblock print"),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": 1344, "custom_height": 1792, "batch_size": 1,
                                   "seed": 1200}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "steps": 8, "cfg": 3.5,
                                 "sampler_name": "euler", "scheduler": "simple", "flow_shift": 9.0}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_styles_%seed%", "hashes": True,
                                     "embed_workflow": True}),
    "text": ("PreviewAny", {"source": ("enh", 2)}),
    "tel": ("HaDeSMossSuiteTelemetry", {"report_title": "HaDeS MOSS Suite Telemetry", "info_1": ("load", 3), "info_2": ("enh", 6),
                                        "info_3": ("latent", 3), "info_4": ("ks", 2)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Styles (the twelfth video tutorial)\n\n"
                              "MOSS Prompt Enhancer's style list (Suite 1.0.5): 295 styles, plus off and random.\n"
                              "  - the style goes in front of your prompt as its first sentence: '<Style>. <your prompt>', in every mode;\n"
                              "    a prompt that already starts with it is left as is\n"
                              "  - caption, detailed and layout also write the whole description in that style\n"
                              "  - random: the Prompt Enhancer's seed picks the style (same seed, same style); the info output names it\n"
                              "  - the choice is saved with the workflow; the Image Saver keeps the full prompt in the PNG\n"
                              "Click the style row and type to filter the list (e.g. 'anime').\n\n"
                              "Short prompt, strong style: with a long, precise prompt many styles barely changed the image on\n"
                              "Sakuga8; with this short one the same styles showed. Seen by eye on one subject: a starting point.\n\n"
                              "Model: HaDeS MOSS Sakuga8 v1.0 (MossYume by duongve + two HaDeS LoRAs), in models/diffusion_models\n"
                              "   (huggingface.co/DeVilDoNia/HaDeS-MOSS-Sakuga8). It runs in 8 steps by itself: leave the turbo input empty.\n"
                              "   8 steps, CFG 3.5, euler / simple, flow shift 9. About 10.5 s at 1344 x 1792 on an RTX 5090.\n"
                              "   The styles work on any MOSS-Image model; they were tested on SFT and Base too.\n"
                              "Suite Telemetry feeds the Image Saver's metadata. Its shift note compares with the official models'\n"
                              "   measurements; Sakuga8 is made for shift 9.\n\n"
                              "Seed 1200 in MOSS Latent is the video's; set its after run to randomize for new images.\n"
                              "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
    "_layout": {"note": (0, 560), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "ks": (1380, 0), "save": (1820, 0),
                "text": (440, 760), "tel": (1820, 760)},
}


EXAMPLES["HaDeS MOSS Suite - Face Detailer"] = {
    # the thirteenth video tutorial: MOSS Face Detailer after a turbo generation on Base (Turbo Base v2.0, 8 steps); the full-body scene
    # and seed of tools/RESULTS.md, "Turbo face detailer"
    **loader(BASE),
    "enh": prompt("A full-body photograph of an adult woman in a red dress standing by a stone fountain in a town square, daylight."),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": 1152, "custom_height": 1536, "batch_size": 1,
                                   "seed": 7}),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 8}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "turbo": ("turbo", 0)}),
    "fd": ("HaDeSMossFaceDetailer", {"image": ("ks", 1), "model": ("load", 0), "clip": ("load", 1), "vae": ("load", 2), "positive": ("enh", 0),
                                     "negative": ("enh", 1), "seed": 1, "denoise": 0.5, "steps": 8, "cfg": 1.0, "crop_factor": 1.6,
                                     "crop_size": 1024, "feather": 20, "max_faces": 8, "turbo": ("turbo", 0)}),
    "cmp": ("HaDeSMossImageCompare", {"image_a": ("ks", 1), "image_b": ("fd", 0), "threshold": 8, "mask": ("fd", 1)}),
    "boxes": ("PreviewImage", {"images": ("fd", 2)}),
    "save": ("HaDeSMossImageSaver", {"images": ("fd", 0), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_face_detailer_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    "tel": ("HaDeSMossSuiteTelemetry", {"report_title": "HaDeS MOSS Suite Telemetry", "info_1": ("load", 3), "info_2": ("enh", 6),
                                        "info_3": ("latent", 3), "info_4": ("ks", 2), "info_5": ("turbo", 1), "info_6": ("fd", 3)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Face Detailer (the thirteenth video tutorial)\n\n"
                              "MOSS Face Detailer fixes faces after the image is made, like ADetailer:\n"
                              "  - MOSS-Image's own text encoder finds the faces: no YOLO, SAM or other node pack\n"
                              "  - each face is cropped (crop_factor x the face), sampled again at crop_size (about 1 MP) and pasted back\n"
                              "    with a soft edge (feather); the rest of the image is untouched\n"
                              "  - boxes shows the faces it found (grey: skipped, e.g. over max_faces)\n"
                              "  - MOSS Image Compare: the image before (A) and after (B) under a slider, ZOOM ON THE CHANGE for the\n"
                              "    faces, WHAT CHANGED for a heat map, and the figures inside and outside the detailer's mask\n"
                              "  - connect the image's own prompt; the same turbo as the KSampler (8 steps, CFG 1)\n\n"
                              "Measured on 12 full-body images (tools/RESULTS.md, 'Turbo face detailer'):\n"
                              "  - its boxes held all 14 faces Impact Pack's YOLO detector found, plus two small background faces;\n"
                              "    in a blind review the original, Impact and this node could not be told apart\n"
                              "  - denoise 0.40 keeps faces closest to the original, 0.55 was preferred in blind pairs but moves some faces;\n"
                              "    0.50 sits between\n"
                              "  - the face pass needs about the VRAM of making the image, whatever its size; redrawing the whole image\n"
                              "    at x2 took 6-7 times as long and much more VRAM\n"
                              "  - target eyes / hands (12 images, 'Denoise sweep for eyes and hands'): keep the denoise at 0.50 for hands\n"
                              "    (0.65 at most; at 0.80 they broke in 12 of 12); eyes take 0.65 with a look at the iris colour\n"
                              "  - not measured: very small faces (little to gain there), other models\n\n"
                              "Models: MOSS-Image Base and HaDeS MOSS Turbo 8-steps v2.0 (models/loras,\n"
                              "   huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo).\n"
                              "Seed 7 in MOSS Latent is the measured image's; set its after run to randomize for new images.\n"
                              "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
    "_layout": {"note": (0, 560), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "turbo": (940, 420), "ks": (1380, 0),
                "fd": (1820, 0), "cmp": (1340, 760), "boxes": (1840, 760), "save": (2260, 0), "tel": (2260, 760)},
}

EXAMPLES["HaDeS MOSS Suite - Prompt Library"] = {
    # MOSS Prompt Library + MOSS Prompt Save (Suite 1.0.8): a prompt from the Suite's sample library, encoded as written; Base + Turbo
    # Base v2.0 as the Face Detailer example. The save node starts muted: unmuted, it keeps the prompt in models/moss_prompts
    **loader(BASE),
    "lib": ("HaDeSMossPromptLibrary", {"library": "HaDeS MOSS sample prompts.txt", "select": "index", "index": 0, "name": ""}),
    "enh": prompt(("lib", 0), negative=("lib", 1)),
    "keep": ("HaDeSMossPromptSave", {"prompt": ("enh", 2), "library": "my prompts", "name": "", "if_name_exists": "keep both",
                                     "prompt_info": ("enh", 6)}, MUTED),
    "latent": latent(seed=7),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 8}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "turbo": ("turbo", 0)}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_library_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    "tel": ("HaDeSMossSuiteTelemetry", {"report_title": "HaDeS MOSS Suite Telemetry", "info_1": ("load", 3), "info_2": ("enh", 6),
                                        "info_3": ("latent", 3), "info_4": ("ks", 2), "info_5": ("turbo", 1)}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Prompt Library\n\n"
                              "Keep prompts in a file and use them again.\n"
                              "  - MOSS Prompt Library loads one prompt from a library in models/moss_prompts: by index (0 is the\n"
                              "    first), by name, or random (index is the seed). Its info output lists the names.\n"
                              "  - libraries: a .json written by MOSS Prompt Save, or a .txt with one prompt per line (lines starting\n"
                              "    with # are skipped). The Suite brings 'HaDeS MOSS sample prompts.txt' (read only).\n"
                              "  - the whole library, one prompt per run: set index's after run to increment, then Run with a batch\n"
                              "    count of the library's size.\n"
                              "  - MOSS Prompt Save (muted here: select it and press Ctrl+M) adds the prompt to 'my prompts.json',\n"
                              "    with its negative and, from the Enhancer's info, mode, style and seed. The same prompt is not added\n"
                              "    twice. Set the Enhancer to caption or detailed to keep the prompts it writes.\n"
                              "  - a new library shows up in the list after pressing R.\n"
                              "The Image Saver keeps the prompt in the PNG as usual.\n\n"
                              "Models: MOSS-Image Base and HaDeS MOSS Turbo 8-steps v2.0 (models/loras,\n"
                              "   huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo)."}),
    "_layout": {"note": (0, 560), "load": (0, 0), "lib": (440, 0), "enh": (880, 0), "keep": (880, 760), "latent": (1360, 0),
                "turbo": (1360, 420), "ks": (1800, 0), "save": (2240, 0), "tel": (2240, 760)},
}

EXAMPLES["HaDeS MOSS Suite - Prompt Recipes"] = {
    # MOSS Prompt Library's recipes: prompt, seed, size and sampler settings of a saved image, all wired. The turbo is in the
    # Multi-LoRA, not on the KSampler's turbo input, so that steps, CFG, sampler and scheduler are the recipe's
    **loader(BASE),
    "lora": ("HaDeSMossMultiLora", {"model": ("load", 0), "enabled": True,
                                    "loras": json.dumps([{"on": True, "name": TURBO_V20, "strength": 1.0, "groups": {}}])}),
    "lib": ("HaDeSMossPromptLibrary", {"library": "HaDeS MOSS sample recipes.json", "select": "index", "index": 0, "name": ""}),
    "enh": prompt(("lib", 0), negative=("lib", 1)),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": ("lib", 6), "custom_height": ("lib", 7),
                                   "batch_size": 1, "seed": 0}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("lora", 0), ("latent", 0), seed=("lib", 5))[1], "steps": ("lib", 8), "cfg": ("lib", 9),
                                 "sampler_name": ("lib", 10), "scheduler": ("lib", 11), "denoise": ("lib", 12), "flow_shift": ("lib", 13)}),
    "save": ("HaDeSMossImageSaver", {"images": ("ks", 1), "filename_prefix": "MOSS/HaDeS_MOSS_recipe_%seed%", "hashes": True, "embed_workflow": True}),
    "keep": ("HaDeSMossPromptSave", {"prompt": "", "library": "my recipes", "name": "", "if_name_exists": "keep both",
                                     "recipe_info": ("ks", 2)}, MUTED),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Prompt Recipes\n\n"
                              "A prompt library that also keeps how each image was made.\n"
                              "  - MOSS Prompt Library gives the prompt and its recipe: seed, width, height, steps, CFG, sampler,\n"
                              "    scheduler, denoise and shift, wired here to the MOSS Latent and the MOSS KSampler.\n"
                              "  - OPEN, on the node, shows the library: search, read, choose, edit, add, move and delete. The sample\n"
                              "    is read only: what you change there is saved as a new library.\n"
                              "  - the model and the LoRAs are not loaded by the recipe: the window and the info output name them, and\n"
                              "    the window says whether they are in this workflow.\n"
                              "  - MOSS Prompt Save (muted here: select it and press Ctrl+M) keeps your own: one cable, from the\n"
                              "    KSampler's info to recipe_info. Every image with another seed or setting is a new entry.\n"
                              "  - an entry without a recipe gives seed 0, 1024 x 1024 and the KSampler's default settings (25 steps, CFG 2.5).\n"
                              "The same recipe gave the same image, pixel for pixel, on the machine that made it (tools/RESULTS.md).\n"
                              "Another GPU, ComfyUI or PyTorch version can change it.\n\n"
                              "Models: MOSS-Image Base and HaDeS MOSS Turbo 8-steps v2.0 (models/loras,\n"
                              "   huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo)."}),
    "_layout": {"note": (0, 940), "load": (0, 0), "lora": (440, 0), "lib": (440, 340), "enh": (900, 0), "latent": (900, 700),
                "ks": (1400, 0), "save": (1840, 0), "keep": (1840, 460)},
}

SB_CHAR = "a woman in her thirties with short black hair and a red raincoat"
SB_STYLE = "Cinematic photograph, natural light, 35 mm film look. Medium shot, her face clearly visible, looking towards the camera."
SB_PANELS = ["she waits at a rainy bus stop at night, under a streetlight", "she sits on a bus, city lights behind her",
             "she buys bread at the counter of a small bakery at dawn", "she drinks a coffee outside the bakery, the street still wet"]
SB_POS = ["top left", "top right", "bottom left", "bottom right"]
SB_PROMPT = ("A storyboard sheet: a 2 x 2 grid of four panels separated by thin white gutters, the same character in every panel: "
             f"{SB_CHAR}. " + " ".join(f"Panel {i + 1} ({SB_POS[i]}): {p}." for i, p in enumerate(SB_PANELS)) + " " + SB_STYLE)
SB_SEED = 23
EXAMPLES["HaDeS MOSS Suite - Storyboard"] = {
    # MOSS Storyboard Split (Suite 1.1.0): one 2 x 2 sheet, cut into four frames, each refined at 1280 x 720. Measured in
    # tools/RESULTS.md (storyboard pilot and example run)
    **loader(BASE),
    # 1. the whole story in one prompt: the four panels are drawn together, so she keeps her face and coat
    "enh": prompt(SB_PROMPT),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": 2048, "custom_height": 1152,
                                   "batch_size": 1, "seed": SB_SEED}),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 0, "cfg": 0.0}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "turbo": ("turbo", 0)}),
    "sheet": ("HaDeSMossImageSaver", {"images": ("ks", 1), "filename_prefix": "MOSS/HaDeS_MOSS_storyboard_sheet_%seed%",
                                      "hashes": True, "embed_workflow": True}),
    # 2. cut into four frames, gutters removed
    "split": ("HaDeSMossStoryboardSplit", {"image": ("ks", 1), "rows": 2, "columns": 2, "mode": "find gutters", "trim": 2}),
    "split_info": ("PreviewAny", {"source": ("split", 4)}),
    # 3. each frame to 1280 x 720 and a light pass (denoise 0.3, exact) with the character alone as the prompt
    "up": ("ImageScale", {"image": ("split", 0), "upscale_method": "lanczos", "width": 1280, "height": 720, "crop": "disabled"}),
    "enc": ("VAEEncode", {"pixels": ("up", 0), "vae": ("load", 2)}),
    "enh2": ("HaDeSMossPromptEnhancer", {**prompt(f"{SB_CHAR}. {SB_STYLE}")[1]}),
    "ks2": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("enc", 0), seed=("latent", 4), enh="enh2")[1], "turbo": ("turbo", 0),
                                  "denoise": 0.3, "denoise_mode": "exact"}),
    "frames": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "filename_prefix": "MOSS/HaDeS_MOSS_storyboard_frame_%seed%",
                                       "hashes": True, "embed_workflow": True}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Storyboard (advanced)\n\n"
                              "A four-frame story with the same woman in every frame. Three steps:\n"
                              "1. One prompt asks for a 2 x 2 storyboard sheet (2048 x 1152, four 16:9 panels) and describes each panel.\n"
                              "   MOSS-Image draws the four panels together, so she keeps her face, hair and coat from panel to panel.\n"
                              "2. MOSS Storyboard Split finds the white gutters and cuts the sheet into four frames (a batch).\n"
                              "3. Each frame is scaled to 1280 x 720 and redrawn lightly (denoise 0.3, exact) with the character alone as the prompt.\n\n"
                              "Write your own story: keep the first sentence (the grid and the gutters), describe the character once,\n"
                              "then one sentence per panel, and end with the style. Medium shots with the face visible keep the face\n"
                              "best; wide shots and backs work too, but the face is small. 3 x 2 or 1 x 3: set rows / columns to match.\n\n"
                              "Measured (tools/RESULTS.md), RTX 5090: a clean grid in 24 of 24 sheets; the whole workflow about 15 s. The same\n"
                              "character, by ArcFace, across the panels of one sheet 0.33 / 0.46 against 0.21 / 0.23 for separate\n"
                              "images (12 of 12 sheets higher). Step 3 keeps her face (ArcFace frame to panel 0.45-0.55 on this seed);\n"
                              "lower its denoise to keep the face closer.\n\n"
                              "Next: the frames are keyframes for a video model (first and last frame), or panels for a comic."}),
    "_layout": {"note": (0, 520), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "turbo": (940, 420), "ks": (1380, 0),
                "sheet": (1820, 0), "split": (1820, 520), "split_info": (1820, 900), "up": (2260, 0), "enc": (2260, 200),
                "enh2": (2260, 400), "ks2": (2700, 0), "frames": (3140, 0)},
}

# Storyboard to Video: the Storyboard example's four frames, then three MiniMax H3 first / last frame clips (core nodes), joined.
# Pilot in tools/RESULTS.md (storyboard to video). MiniMax H3 Community License: its open weights exclude the EU, the UK, South Korea
# and the USA unless MiniMax grants a license; the note says so.
H3_HF = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"
H3_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_TE = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AVAE = "minimax_h3_audio_vae_fp32.safetensors"
MODEL_FILES.update({H3_UNET: ("diffusion_models", f"{H3_HF}/diffusion_models/{H3_UNET}"), H3_TE: ("text_encoders", f"{H3_HF}/text_encoders/{H3_TE}"),
                    H3_VAE: ("vae", f"{H3_HF}/vae/{H3_VAE}"), H3_AVAE: ("vae", f"{H3_HF}/vae/{H3_AVAE}")})
SBV_STYLE = ("Cinematic live-action film, natural light, 35 mm film look, realistic motion. The woman from <Picture 1>: "
             f"{SB_CHAR}; she keeps the same face, hair and coat throughout.")
SBV_SHOTS = [
    "The scene opens exactly on image 1 and ends exactly on image 2. She waits at a rainy bus stop at night, the bus arrives, "
    "and she ends seated on the bus, city lights behind her. Audio: rain, the bus pulling in, engine hum.",
    "The scene opens exactly on image 1 and ends exactly on image 2. She rides the bus through the night, looking out of the "
    "window; cut to dawn: she stands at the counter of a small bakery, buying bread. Audio: bus engine hum, then a door bell and "
    "a quiet shop.",
    # "she takes the paper bag, walks out ... drinks from a cup of coffee" turned the bag into the cup; naming what she does with
    # the bag keeps both objects (tools/RESULTS.md)
    "The scene opens exactly on image 1 and ends exactly on image 2. She puts the paper bag of bread into her coat pocket, picks "
    "up a cup of coffee from the counter, walks out of the bakery onto the wet street and drinks from the cup. Audio: paper rustle, "
    "a door bell, then a calm morning street.",
]
SBV = {k: v for k, v in EXAMPLES["HaDeS MOSS Suite - Storyboard"].items() if k not in ("note", "_layout")}
SBV.update({
    # 4. the video model, core nodes: MiniMax H3 first / last frame to video with sound
    "h3": ("UNETLoader", {"unet_name": H3_UNET, "weight_dtype": "default"}),
    "h3te": ("CLIPLoader", {"clip_name": H3_TE, "type": "minimax", "device": "default"}),
    "h3vae": ("VAELoader", {"vae_name": H3_VAE}),
    "h3avae": ("VAELoader", {"vae_name": H3_AVAE}),
    "noise": ("RandomNoise", {"noise_seed": 1}),
    "sampler": ("KSamplerSelect", {"sampler_name": "res_multistep"}),
    "sigmas": ("BasicScheduler", {"model": ("h3", 0), "scheduler": "simple", "steps": 20, "denoise": 1.0}),
})
for _i in range(4):
    SBV[f"f{_i + 1}"] = ("ImageFromBatch", {"image": ("ks2", 1), "batch_index": _i, "length": 1})
for _k in range(3):
    _c = f"c{_k + 1}"
    SBV.update({
        f"{_c}_i2v": ("MiniMaxH3ImageToVideo", {"clip": ("h3te", 0), "vae": ("h3vae", 0), "prompt": SBV_STYLE + "\n" + SBV_SHOTS[_k],
                                                "width": 1344, "height": 768, "length": 124, "first_frame": (f"f{_k + 1}", 0),
                                                "last_frame": (f"f{_k + 2}", 0)}),
        f"{_c}_guider": ("BasicGuider", {"model": ("h3", 0), "conditioning": (f"{_c}_i2v", 0)}),
        f"{_c}_ks": ("SamplerCustomAdvanced", {"noise": ("noise", 0), "guider": (f"{_c}_guider", 0), "sampler": ("sampler", 0),
                                              "sigmas": ("sigmas", 0), "latent_image": (f"{_c}_i2v", 1)}),
        f"{_c}_dec": ("VAEDecode", {"samples": (f"{_c}_ks", 0), "vae": ("h3vae", 0)}),
        f"{_c}_adec": ("VAEDecodeAudio", {"samples": (f"{_c}_ks", 0), "vae": ("h3avae", 0)}),
        f"{_c}_video": ("CreateVideo", {"images": (f"{_c}_dec", 0), "audio": (f"{_c}_adec", 0), "fps": 24}),
    })
SBV.update({
    # 5. the three clips one after another, about 15 s with their sound
    "join": ("ConcatenateVideo", {"videos.video0": ("c1_video", 0), "videos.video1": ("c2_video", 0), "videos.video2": ("c3_video", 0),
                                  "codec": "auto"}),
    "save_video": ("SaveVideo", {"video": ("join", 0), "filename_prefix": "video/HaDeS_MOSS_storyboard_film", "format": "auto",
                                 "codec": "auto"}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Storyboard to Video (advanced)\n\n"
                              "The Storyboard workflow's four frames become a 15 second film with sound:\n"
                              "1-3. Storyboard: one prompt, a 2 x 2 sheet, MOSS Storyboard Split, each frame refined at 1280 x 720.\n"
                              "4. Get Image from Batch picks frames 1-4. MiniMax H3 (core nodes) makes three clips of about 5 s, each\n"
                              "   from one frame to the next: 1 to 2, 2 to 3, 3 to 4. Each clip has its own prompt: what happens\n"
                              "   between the two frames, and its sound.\n"
                              "5. Concatenate Video joins the three clips; Save Video writes the film (MP4 with sound).\n\n"
                              "Measured (tools/RESULTS.md), RTX 5090: about 2.5-3 minutes a clip (1344 x 768, 124 frames, 20 steps).\n"
                              "Between two different places MiniMax H3 makes a cut (the bus arrives, then she is seated inside),\n"
                              "not a morph. The same woman in every clip (ArcFace about the storyboard's own figure).\n\n"
                              "License: MiniMax H3's open weights are under the MiniMax H3 Community License, which excludes the\n"
                              "EU, the UK, South Korea and the USA unless MiniMax grants a license (platform.minimax.io/h3-license).\n"
                              "Check that it covers you before using it.\n\n"
                              "Models: MiniMax H3 (huggingface.co/Comfy-Org/MiniMax-H3): fl2va int8 ConvRot, the Qwen3-VL-32B\n"
                              "nvfp4 AWQ text encoder, the video and audio VAEs."}),
    "_layout": {"note": (0, 520), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "turbo": (940, 420), "ks": (1380, 0),
                "sheet": (1820, 0), "split": (1820, 520), "split_info": (1820, 900), "up": (2260, 0), "enc": (2260, 200),
                "enh2": (2260, 400), "ks2": (2700, 0), "frames": (3140, 0),
                "f1": (3140, 520), "f2": (3140, 700), "f3": (3140, 880), "f4": (3140, 1060),
                "h3": (3580, 0), "h3te": (3580, 180), "h3vae": (3580, 360), "h3avae": (3580, 500), "noise": (3580, 660),
                "sampler": (3580, 800), "sigmas": (3580, 940),
                **{f"c{k + 1}_{n}": (x, 800 * k + dy) for k in range(3) for n, x, dy in
                   (("i2v", 4020, 0), ("guider", 4460, 0), ("ks", 4460, 160), ("dec", 4900, 0), ("adec", 4900, 180), ("video", 5340, 0))},
                "join": (5780, 0), "save_video": (6220, 0)},
})
EXAMPLES["HaDeS MOSS Suite - Storyboard to Video"] = SBV

# Comic Page / Manga Page: one prompt draws a whole 2 x 3 page with a speech balloon per panel; MOSS Text Check reads the batch and
# passes on the page whose balloons are right; a x2 pass at denoise 0.3 for print size; Storyboard Split gives the six panels.
# Pilot in tools/RESULTS.md (comic page pilot).
COMIC_POS = ["top left", "top right", "middle left", "middle right", "bottom left", "bottom right"]


def comic_prompt(head, char, panels, style, balloon="speech balloon"):
    parts = [f'Panel {i + 1} ({COMIC_POS[i]}): {scene}, with a single {balloon} containing the words: "{words}".'
             for i, (scene, words) in enumerate(panels)]
    return (f"{head}: a 2 x 3 grid of six panels (two columns, three rows) separated by thin white gutters, the same character in every "
            f"panel: {char}. " + " ".join(parts) + " " + style)


COMIC_PROMPT = comic_prompt(
    "A comic book page", "a man in his twenties with curly red hair, round glasses and blue overalls",
    [("he kneels next to a small broken robot in a cluttered workshop", "Okay, little guy. Let's try again."),
     ("he plugs a thick cable into the robot's back", "Power on in three... two..."),
     ("sparks fly from the robot, he jumps back", "Whoa!"),
     ("the robot's round eyes light up blue", "It works!"),
     ("he shakes the robot's small metal hand", "Hello, friend."),
     ("the robot sweeps the floor while he drinks a coffee", "Best day ever.")],
    "European comic book illustration, clean ink line art, flat colours.")
MANGA_PROMPT = comic_prompt(
    "A manga page", "a woman in her twenties with a short black bob, a red scarf and a yellow rain jacket, a food delivery rider",
    [("she checks her phone on her scooter in a neon city street at night", "Twelve minutes to midnight!"),
     ("she races through the rain between cars, big sound-effect letters 'VROOM' behind the scooter", "Hold on, cake!"),
     ("she runs up a long staircase holding a cake box", "Stairs?! Seriously?"),
     ("she knocks on an apartment door, out of breath", "Delivery for apartment twelve!"),
     ("an old man in a cardigan opens the door, surprised and happy, she holds out the cake", "Happy birthday!"),
     ("she sits on the steps outside, exhausted and smiling", "Made it. Barely.")],
    "Colour anime manga illustration, clean line art, cel shading, dynamic angles.", balloon="manga speech balloon")


def comic_page(model, text, seed, name, sampler, negative=""):
    """The page workflow; sampler: the KSampler's settings for the model (Base + Turbo, or Sakuga8's own recipe)."""
    turbo = sampler.pop("_turbo", False)
    g = {
        **loader(model),
        # 1. the whole page in one prompt, four pages in one batch
        "enh": prompt(text, negative=negative),
        "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": 1152, "custom_height": 2048,
                                       "batch_size": 4, "seed": seed}),
        "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], **sampler}),
        "pages": ("HaDeSMossImageSaver", {"images": ("ks", 1), "filename_prefix": f"MOSS/HaDeS_MOSS_{name}_draft_%seed%",
                                          "hashes": True, "embed_workflow": True}),
        # 2. Text Check reads every balloon of the four pages (the quoted words of the prompt) and passes on the best page
        "check": ("HaDeSMossTextCheck", {"image": ("ks", 1), "clip": ("load", 1), "layout": ("enh", 3), "expected_text": "",
                                         "max_tokens": 96}),
        "report": ("PreviewAny", {"source": ("check", 0)}),
        # 3. the best page at x2 (2304 x 4096) and a light pass (denoise 0.3, exact) with the same prompt
        "up": ("ImageScale", {"image": ("check", 4), "upscale_method": "lanczos", "width": 2304, "height": 4096, "crop": "disabled"}),
        "enc": ("VAEEncode", {"pixels": ("up", 0), "vae": ("load", 2)}),
        "ks2": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("enc", 0), seed=("latent", 4))[1], **sampler, "denoise": 0.3,
                                      "denoise_mode": "exact"}),
        "page": ("HaDeSMossImageSaver", {"images": ("ks2", 1), "filename_prefix": f"MOSS/HaDeS_MOSS_{name}_%seed%", "hashes": True,
                                         "embed_workflow": True}),
        # 4. the six panels apart (for a webtoon, a slideshow or a storyboard)
        "split": ("HaDeSMossStoryboardSplit", {"image": ("ks2", 1), "rows": 3, "columns": 2, "mode": "find gutters", "trim": 2}),
        "panels": ("SaveImage", {"images": ("split", 0), "filename_prefix": f"MOSS/HaDeS_MOSS_{name}_panel"}),
    }
    if turbo:
        g["turbo"] = ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 0, "cfg": 0.0})
        g["ks"][1]["turbo"] = ("turbo", 0)
        g["ks2"][1]["turbo"] = ("turbo", 0)
    g["_layout"] = {"note": (0, 560), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "turbo": (940, 420), "ks": (1380, 0),
                    "pages": (1820, 0), "check": (1820, 520), "report": (1820, 820), "up": (2260, 0), "enc": (2260, 200),
                    "ks2": (2700, 0), "page": (3140, 0), "split": (3140, 520), "panels": (3580, 0)}
    return g


COMIC_STEPS = ("1. One prompt draws the whole page: the grid, the character once, then one sentence per panel ending in\n"
               "   'with a single speech balloon containing the words: \"...\"', then the style. Four pages in one batch.\n"
               "2. MOSS Text Check reads every balloon of the four pages (the words in quotes in the prompt) and passes on\n"
               "   the page with the most balloons right; its report says which page and what it read.\n"
               "3. That page at x2 (2304 x 4096) and redrawn lightly (denoise 0.3, exact): cleaner lines and letters, same text.\n"
               "4. MOSS Storyboard Split cuts the page into its six panels.\n\n"
               "Write your own: keep the first sentence (the grid and the gutters), describe the character once, one short\n"
               "line per balloon ('single' keeps one balloon per panel), end with the style.\n\n")
EXAMPLES["HaDeS MOSS Suite - Comic Page"] = {
    **comic_page(BASE, COMIC_PROMPT, 37, "comic_page", {"_turbo": True}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Comic Page (advanced)\n\n"
                              "A six-panel comic page with speech balloons, from one prompt. Four steps:\n" + COMIC_STEPS +
                              "Measured (tools/RESULTS.md), RTX 5090, MOSS-Image Base + Turbo 8-steps v2.0: a clean 2 x 3 grid on 24 of 24\n"
                              "pages and the right words in 143 of 144 balloons (by eye); about 6 s a page, this whole workflow about 1 minute.\n"
                              "Text Check flagged the page with the wrong words; it does not see an extra balloon, which showed up\n"
                              "mostly in a panel with two characters (here panel 5): look at the page too, or try another seed.\n"
                              "The x2 pass kept every balloon's text (48 of 48)."}),
}
EXAMPLES["HaDeS MOSS Suite - Comic Page"]["_layout"] = EXAMPLES["HaDeS MOSS Suite - Comic Page"].pop("_layout")
EXAMPLES["HaDeS MOSS Suite - Manga Page"] = {
    **comic_page(SAKUGA8, MANGA_PROMPT, 23, "manga_page",
                 {"steps": 8, "cfg": 3.5, "sampler_name": "euler", "scheduler": "simple", "flow_shift": 9.0},
                 negative="worst quality, bad anatomy, jpeg artifacts, 3D render, realistic"),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Manga Page (advanced)\n\n"
                              "The Comic Page workflow on HaDeS MOSS Sakuga8, the anime model: a colour manga page with manga\n"
                              "speech balloons and a sound effect. Four steps:\n" + COMIC_STEPS +
                              "Sakuga8 runs in 8 steps by itself (no turbo LoRA): CFG 3.5, euler / simple, flow shift 9, and its negative.\n"
                              "Model: HaDeS MOSS Sakuga8 v1.0 (huggingface.co/DeVilDoNia/HaDeS-MOSS-Sakuga8), in models/diffusion_models.\n\n"
                              "Measured (tools/RESULTS.md), RTX 5090: about 13 s a page (CFG 3.5 costs twice a turbo's CFG 1), this whole\n"
                              "workflow about 2 minutes. 'Black and white manga' still coloured the clothes named in the prompt.\n"
                              "Text Check can miss a one-letter slip ('mednight'): read the page too."}),
}
EXAMPLES["HaDeS MOSS Suite - Manga Page"]["_layout"] = EXAMPLES["HaDeS MOSS Suite - Manga Page"].pop("_layout")

# Game Assets: one prompt draws a 3 x 3 sheet of nine game items on a plain white background, Storyboard Split cuts the even grid,
# MOSS Background Key (Suite 1.2.0) makes each item a transparent PNG. Pilot in tools/RESULTS.md (MOSS Background Key: game assets pilot).
GA_ITEMS = ["a steel sword", "a round wooden shield", "a red health potion in a glass bottle", "a wooden treasure chest",
            "a pile of gold coins", "a magic staff with a blue crystal", "a pair of leather boots", "an old iron key",
            "a rolled parchment scroll"]
GA_POS = ["top left", "top centre", "top right", "middle left", "centre", "middle right", "bottom left", "bottom centre",
          "bottom right"]
GA_PROMPT = ("A game asset sheet: a 3 x 3 grid of nine separate items, one item centred in each cell, each item whole and not "
             "touching the others, all on a plain pure white background, no text. "
             + " ".join(f"{GA_POS[i].capitalize()}: {it}." for i, it in enumerate(GA_ITEMS))
             + " Hand-painted fantasy game item illustrations, soft brush strokes, warm light.")
GA_SEED = 11
EXAMPLES["HaDeS MOSS Suite - Game Assets"] = {
    **loader(BASE),
    # 1. nine items in one prompt: drawn together, they share one style
    "enh": prompt(GA_PROMPT),
    "latent": ("HaDeSMossLatent", {"aspect_ratio": "custom", "megapixels": 1.0, "custom_width": 1536, "custom_height": 1536,
                                   "batch_size": 1, "seed": GA_SEED}),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 0, "cfg": 0.0}),
    "ks": ("HaDeSMossKSampler", {**ksampler(("load", 0), ("latent", 0), seed=("latent", 4))[1], "turbo": ("turbo", 0)}),
    "sheet": ("HaDeSMossImageSaver", {"images": ("ks", 1), "filename_prefix": "MOSS/HaDeS_MOSS_asset_sheet_%seed%",
                                      "hashes": True, "embed_workflow": True}),
    # 2. the sheet cut into its nine cells (no gutter lines, so an even grid)
    "split": ("HaDeSMossStoryboardSplit", {"image": ("ks", 1), "rows": 3, "columns": 3, "mode": "even grid", "trim": 0}),
    # 3. the white background made transparent, each item cropped; Save Image writes PNG files with transparency
    "key": ("HaDeSMossBackgroundKey", {"image": ("split", 0), "tolerance": 16, "crop": True, "margin": 8}),
    "key_info": ("PreviewAny", {"source": ("key", 3)}),
    "items": ("SaveImage", {"images": ("key", 0), "filename_prefix": "MOSS/HaDeS_MOSS_asset"}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - Game Assets (advanced)\n\n"
                              "Nine game items as transparent PNG files, from one prompt. Three steps:\n"
                              "1. One prompt asks for a 3 x 3 asset sheet (1536 x 1536) on a plain pure white background and names the\n"
                              "   item of each cell. MOSS-Image draws the nine together, so they share one style.\n"
                              "2. MOSS Storyboard Split cuts the sheet into its nine cells (even grid: there are no gutter lines).\n"
                              "3. MOSS Background Key removes the white background connected to each cell's edge (white parts inside an\n"
                              "   item stay), crops every item, and Save Image writes the nine PNG files with transparency.\n\n"
                              "Write your own: keep the first sentence (the grid, the white background), one short sentence per cell,\n"
                              "end with the style (16-bit pixel art and flat UI icons worked too). Ask for white: MOSS ignored\n"
                              "'green background' and drew white anyway.\n\n"
                              "Measured (tools/RESULTS.md), RTX 5090, MOSS-Image Base + Turbo 8-steps v2.0: all nine items in their cell on\n"
                              "24 of 24 sheets; about 6 s a sheet. An item reached its cell edge on 3 of 24 sheets: Background Key's info\n"
                              "warns then (try another seed). Limits: a hole inside an item (a key's bow) stays white; a pale item with\n"
                              "no outline can lose its pale parts. The pixel art look is not true pixel art (soft block edges)."}),
    "_layout": {"note": (0, 520), "load": (0, 0), "enh": (440, 0), "latent": (940, 0), "turbo": (940, 420), "ks": (1380, 0),
                "sheet": (1820, 0), "split": (1820, 520), "key": (2260, 0), "key_info": (2260, 380), "items": (2700, 0)},
}

# AnyPaint: MOSS AnyPaint with the AnyPaint LoRA (Hugging Face yijunwang2/moss-anypaint, Apache-2.0), Base + Turbo Base
# v2.0, 8 steps. Inpaint in crop mode on a 2048 px picture (the desk / mug case of tools/RESULTS.md, "MOSS AnyPaint", seed 7) and an
# outpaint of a 1024 px picture. Both pictures are ours (pilot sources); the mask is drawn in Load Image's MaskEditor.
ANYPAINT = "moss_anypaint_rank32.safetensors"
MODEL_FILES[ANYPAINT] = ("loras", f"https://huggingface.co/yijunwang2/moss-anypaint/resolve/main/{ANYPAINT}")
EXAMPLES["HaDeS MOSS Suite - AnyPaint"] = {
    **loader(BASE),
    "turbo": ("HaDeSMossTurbo", {"lora_name": TURBO_V20, "strength": 1.0, "steps": 8, "cfg": 1.0, "sampler_name": "euler",
                                 "scheduler": "simple"}),
    # 1. inpaint: a small mask on a large picture, crop mode; the prompt describes only what is in the crop
    "img": ("LoadImage", {"image": "anypaint_desk.png", "upload": "image"}),
    "enh": prompt("a white coffee mug standing on an oak desk, daylight, photograph"),
    "paint": ("HaDeSMossAnyPaint", {"image": ("img", 0), "model": ("load", 0), "vae": ("load", 2), "positive": ("enh", 0),
                                    "negative": ("enh", 1), "anypaint_lora": ANYPAINT, "seed": 7, "steps": 8, "cfg": 1.0, "left": 0, "top": 0,
                                    "right": 0, "bottom": 0, "lora_strength": 1.0, "reference_size": 384, "seam": 32, "crop_size": 1024,
                                    "crop_factor": 3.0, "feather": 16, "mask": ("img", 1), "turbo": ("turbo", 0)}),
    "cmp": ("HaDeSMossImageCompare", {"image_a": ("img", 0), "image_b": ("paint", 0), "threshold": 8, "mask": ("paint", 1)}),
    "save": ("HaDeSMossImageSaver", {"images": ("paint", 0), "metadata": ("tel", 1), "filename_prefix": "MOSS/HaDeS_MOSS_anypaint_%seed%",
                                     "hashes": True, "embed_workflow": True}),
    "tel": ("HaDeSMossSuiteTelemetry", {"report_title": "HaDeS MOSS Suite Telemetry", "info_1": ("load", 3), "info_2": ("enh", 6),
                                        "info_3": ("turbo", 1), "info_4": ("paint", 2)}),
    # 2. outpaint: the picture made wider; the prompt describes the whole finished picture
    "img2": ("LoadImage", {"image": "anypaint_beach.png", "upload": "image"}),
    "enh2": prompt("a wide sandy beach with turquoise sea and a clear sky, palm trees on both sides, summer photograph"),
    "paint2": ("HaDeSMossAnyPaint", {"image": ("img2", 0), "model": ("load", 0), "vae": ("load", 2), "positive": ("enh2", 0),
                                     "negative": ("enh2", 1), "anypaint_lora": ANYPAINT, "seed": 1, "steps": 8, "cfg": 1.0, "left": 256, "top": 0,
                                     "right": 256, "bottom": 0, "lora_strength": 1.0, "reference_size": 384, "seam": 32, "crop_size": 0,
                                     "crop_factor": 3.0, "feather": 16, "turbo": ("turbo", 0)}),
    "save2": ("HaDeSMossImageSaver", {"images": ("paint2", 0), "filename_prefix": "MOSS/HaDeS_MOSS_outpaint_%seed%",
                                      "hashes": True, "embed_workflow": True}),
    "note": ("Note", {"text": "HaDeS MOSS Suite - AnyPaint (advanced)\n\n"
                              "MOSS AnyPaint redraws part of a picture (inpaint) or makes it bigger (outpaint) with the AnyPaint LoRA\n"
                              "(huggingface.co/yijunwang2/moss-anypaint, Apache-2.0), one node instead of three. It ports the moss-anypaint\n"
                              "nodes (github.com/alexw5702-afk/moss-anypaint, MIT); same pixels as theirs on 12 of 12 tests.\n\n"
                              "1. Inpaint: right click Load Image > Open in MaskEditor and paint what to redraw. crop_size 1024 cuts out\n"
                              "   the area round the mask (crop_factor 3 x the mask), paints it and pastes it back with a soft edge\n"
                              "   (feather 16); the rest stays exactly as it was. Describe only what is in the crop.\n"
                              "2. Outpaint: left / top / right / bottom add pixels; describe the whole finished picture. crop_size 0.\n\n"
                              "Measured (tools/RESULTS.md, 'MOSS AnyPaint'), MOSS-Image Base + Turbo 8-steps v2.0, 8 steps, CFG 1:\n"
                              "  - twelve 2048 / 3072 px pictures, a small object added, 2 seeds: crop mode drew it 21 of 24 times against\n"
                              "    10 of 24 on the whole canvas, about 10 s against 45 s; outside the mask almost no change\n"
                              "  - crop_factor 2 left a visible ring round the painted part; 3 and 4 drew as well\n"
                              "  - a tall narrow mask (a potted plant) gave a vase or a glass dome instead\n"
                              "  - Turbo v2.0 and the card's DMD2 LoRA looked the same by eye\n\n"
                              "Models: MOSS-Image Base, HaDeS MOSS Turbo 8-steps v2.0 (huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo)\n"
                              "   and the AnyPaint LoRA, all in models/loras except Base.\n"
                              "Measurements: tools/RESULTS.md in the HaDeS MOSS Suite."}),
    "_layout": {"note": (0, 560), "load": (0, 0), "turbo": (0, 300), "img": (440, 0), "enh": (900, 0), "paint": (1380, 0),
                "cmp": (1820, 0), "save": (2360, 0), "tel": (2360, 520), "img2": (440, 1000), "enh2": (900, 1000),
                "paint2": (1380, 1000), "save2": (1820, 1000)},
}

ADVANCED_EXAMPLE_TITLES = {"HaDeS MOSS Suite - Production Poster", "HaDeS MOSS Suite - Merge Lab", "HaDeS MOSS Suite - Two Stages, Two Models",
                           "HaDeS MOSS Suite - LoRA Surgery", "HaDeS MOSS Suite - Fixed Pose", "HaDeS MOSS Suite - Low VRAM",
                           "HaDeS MOSS Suite - Anime to Photo", "HaDeS MOSS Suite - Photo to Anime", "HaDeS MOSS Suite - Storyboard",
                           "HaDeS MOSS Suite - Storyboard to Video",
                           "HaDeS MOSS Suite - Comic Page", "HaDeS MOSS Suite - Manga Page", "HaDeS MOSS Suite - Game Assets",
                           "HaDeS MOSS Suite - AnyPaint"}


def fetch(server, path, data=None):
    req = urllib.request.Request(server + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def input_specs(info, given=()):
    """[(name, type, options, optional)] in the node's declared order; a combo's choices go into options["choices"]. An autogrow
    input (e.g. ConcatenateVideo's videos) becomes one slot per key of the example that starts with its prefix (videos.video0, ...)."""
    order = info.get("input_order", {})
    out = []
    for section in ("required", "optional"):
        specs = info["input"].get(section, {})
        for name in order.get(section, list(specs)):
            spec = specs[name]
            options = dict(spec[1]) if len(spec) > 1 else {}
            if spec[0] == "COMFY_AUTOGROW_V3":
                prefix = f"{name}.{options['template']['prefix']}"
                kind = next(iter(options["template"]["input"]["required"].values()))[0]
                for key in sorted((k for k in given if k.startswith(prefix)), key=lambda k: int(k[len(prefix):])):
                    out.append((key, kind, {}, section == "optional"))
                continue
            if isinstance(spec[0], list):  # old-style combo: [choices, options]
                kind, options["choices"] = "COMBO", spec[0]
            else:
                kind = spec[0]
                if kind == "COMBO":
                    options["choices"] = options.get("options", [])
            out.append((name, kind, options, section == "optional"))
    return out


def widget_default(kind, options):
    if "default" in options:
        return options["default"]
    if kind == "COMBO":
        return options["choices"][0] if options["choices"] else ""
    return {"INT": 0, "FLOAT": 0.0, "BOOLEAN": False}.get(kind, "")


def is_widget(kind, options):
    return kind in SCALAR_TYPES and not options.get("forceInput")


def to_editor(example, object_info):
    """Compact graph -> ComfyUI editor workflow (LiteGraph 0.4). Optional keys: _layout {name: (x, y)} fixes positions, _groups
    [(title, [names], color)] draws groups around nodes; a "Note" node is a frontend note with the given text."""
    graph = {k: v for k, v in example.items() if not k.startswith("_")}
    layout = example.get("_layout", {})
    ids = {name: i + 1 for i, name in enumerate(graph)}
    depth = {}

    def node_depth(name):
        if name not in depth:
            srcs = [v[0] for v in graph[name][1].values() if isinstance(v, tuple)]
            depth[name] = 1 + max((node_depth(s) for s in srcs), default=-1)
        return depth[name]

    nodes, links, rows, heights = [], [], {}, {}
    out_links = {name: {} for name in graph}
    for name, (cls, inputs, *mode) in graph.items():
        if cls == "Note":
            heights[name] = 520
            nodes.append({"id": ids[name], "type": "Note", "pos": list(layout.get(name, (0, 0))), "size": [800, 520], "flags": {}, "order": 0,
                          "mode": 0, "inputs": [], "outputs": [], "widgets_values": [inputs["text"]], "properties": {}, "_outputs": None})
            continue
        info = object_info[cls]
        node_inputs, widgets = [], []
        for inp, kind, options, optional in input_specs(info, inputs):
            value = inputs.get(inp)
            linked = isinstance(value, tuple)
            if is_widget(kind, options):
                widgets.append(widget_default(kind, options) if (value is None or linked) else value)
                if options.get("control_after_generate"):
                    widgets.append("fixed")
            if linked or not is_widget(kind, options):
                entry = {"name": inp, "type": kind, "link": None}
                if is_widget(kind, options):
                    entry["widget"] = {"name": inp}
                if optional:
                    entry["shape"] = 7
                if linked:
                    link_id = len(links) + 1
                    src, slot = value
                    links.append([link_id, ids[src], slot, ids[name], len(node_inputs), object_info[graph[src][0]]["output"][slot]])
                    out_links[src].setdefault(slot, []).append(link_id)
                    entry["link"] = link_id
                node_inputs.append(entry)
        col = node_depth(name)
        y = rows.get(col, 0)
        # HaDeS MOSS nodes add a banner and draw one 25 px row per widget; the layout compiler opens at 520 px, the editor's canvas ~700 px
        heights[name] = {"HaDeSMossLayoutCompiler": 560, "HaDeSMossLayoutEditor": 700, "HaDeSMossPromptEnhancer": 680,
                         "HaDeSMossMultiLora": 300}.get(cls, 190 + 30 * (len(widgets) + len(node_inputs)))
        rows[col] = y + heights[name]
        properties = {"Node name for S&R": cls}
        models = [{"name": w, "url": MODEL_FILES[w][1], "directory": MODEL_FILES[w][0]} for w in widgets if w in MODEL_FILES]
        if models:
            properties["models"] = models
        nodes.append({"id": ids[name], "type": cls, "pos": list(layout.get(name, (col * 500, y))), "size": [{"HaDeSMossLayoutEditor": 520, "HaDeSMossPromptEnhancer": 440, "HaDeSMossImageCompare": 480}.get(cls, 380), 100], "flags": {}, "order": 0, "mode": mode[0] if mode else 0,
                      "inputs": node_inputs, "widgets_values": widgets, "properties": properties, "_outputs": info})
    for node, name in zip(nodes, graph):
        info = node.pop("_outputs")
        if info is None:
            continue
        node["outputs"] = [{"name": n, "type": t, "links": out_links[name].get(i, [])} for i, (n, t) in enumerate(zip(info["output_name"], info["output"]))]
    for order, name in enumerate(sorted((n for n in graph if graph[n][0] != "Note"), key=node_depth)):
        nodes[ids[name] - 1]["order"] = order
    groups = []
    for title, members, color in example.get("_groups", []):
        xs = [nodes[ids[m] - 1]["pos"][0] for m in members]
        ys = [nodes[ids[m] - 1]["pos"][1] for m in members]
        x0, y0 = min(xs) - 30, min(ys) - 80
        x1 = max(xs) + 380 + 30
        y1 = max(nodes[ids[m] - 1]["pos"][1] + heights[m] for m in members) + 30
        groups.append({"id": len(groups) + 1, "title": title, "bounding": [x0, y0, x1 - x0, y1 - y0], "color": color, "font_size": 24, "flags": {}})
    return {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(sorted(graph)))), "revision": 0, "last_node_id": len(nodes), "last_link_id": len(links),
            "nodes": nodes, "links": links, "groups": groups, "config": {}, "extra": {}, "version": 0.4}


def to_api(example, object_info, mapping):
    """The runnable API prompt: muted nodes left out, with them the nodes that need one of their outputs (a link from a muted node
    into an optional input is dropped instead, as ComfyUI does), local file names substituted."""
    graph = {k: v for k, v in example.items() if not k.startswith("_") and v[0] != "Note"}
    optional = {n: {name for name, _, _, opt in input_specs(object_info[cls], graph[n][1]) if opt} for n, (cls, *_) in graph.items()}
    live = {n for n, (_, _, *mode) in graph.items() if not mode}
    changed = True
    while changed:
        changed = False
        for n in list(live):
            if any(isinstance(v, tuple) and v[0] not in live and k not in optional[n] for k, v in graph[n][1].items()):
                live.discard(n)
                changed = True
    prompt = {}
    for n in live:
        cls, inputs = graph[n][0], graph[n][1]
        resolved = {}
        for k, v in inputs.items():
            if isinstance(v, tuple):
                if v[0] in live:
                    resolved[k] = [v[0], v[1]]
            elif v is None:
                resolved[k] = next(widget_default(kind, o) for name, kind, o, _ in input_specs(object_info[cls]) if name == k)
            else:
                if isinstance(v, str):  # file names, also inside a Multi-LoRA's JSON list
                    v = mapping.get(v, v)
                    for official, local in mapping.items():
                        v = v.replace(json.dumps(official)[1:-1], json.dumps(local)[1:-1]) if k == "loras" else v
                resolved[k] = v
        # a required widget the example leaves out takes its default, as the editor file does (the Face Detailer's target, added
        # after its example, failed validation in --run)
        for name, kind, o, opt in input_specs(object_info[cls], inputs):
            if not opt and name not in resolved and name not in inputs and is_widget(kind, o):
                resolved[name] = widget_default(kind, o)
        prompt[n] = {"class_type": cls, "inputs": resolved}
    return prompt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://127.0.0.1:8188")
    p.add_argument("--run", action="store_true", help="also queue every example and wait for it")
    p.add_argument("--map", nargs="*", default=[], help="official=local file name pairs for --run")
    args = p.parse_args()
    mapping = dict(m.split("=", 1) for m in args.map)
    object_info = fetch(args.server, "/object_info")
    os.makedirs(EXAMPLES_DIR, exist_ok=True)
    for title, graph in EXAMPLES.items():
        directory = (os.path.join(EXAMPLES_DIR, "dev") if title in DEV_EXAMPLE_TITLES
                     else os.path.join(EXAMPLES_DIR, "advanced") if title in ADVANCED_EXAMPLE_TITLES else EXAMPLES_DIR)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{title}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(to_editor(graph, object_info), f, indent=1, ensure_ascii=False)
        print("wrote", path)
        if args.run:
            pid = fetch(args.server, "/prompt", json.dumps({"prompt": to_api(graph, object_info, mapping)}).encode())["prompt_id"]
            while True:
                hist = fetch(args.server, f"/history/{pid}")
                if pid in hist:
                    break
                time.sleep(1)
            status = hist[pid]["status"]
            report = hist[pid]["outputs"].get("report", {}).get("text", [""])[0]
            print("  run:", status["status_str"], "|", report.split("## Settings")[0].strip().replace("\n", " / ")[:400])


if __name__ == "__main__":
    main()
