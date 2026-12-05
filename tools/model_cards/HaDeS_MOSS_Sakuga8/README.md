---
license: apache-2.0
base_model: duongve/MossYume
pipeline_tag: text-to-image
tags:
  - comfyui
  - diffusion-single-file
  - moss-image
  - anime
  - turbo
  - safetensors
---

# HaDeS MOSS Sakuga8 v1.0

An eight-step anime model for MOSS-Image in ComfyUI, in one file. It starts from **[MossYume v0.1](https://huggingface.co/duongve/MossYume) by duongve**, an anime finetune of [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), with two of our LoRAs baked into the diffusion weights: [HaDeS MOSS Turbo Faithful 8-steps v0.1](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) and QwenLook Base. **No separate Turbo or other LoRA is needed to run this file.** It is the anime companion of HaDeS MOSS Shutter8 (photography).

| File | Precision | Size | SHA-256 |
|---|---|---|---|
| `HaDeS_MOSS_Sakuga8_v1.0.safetensors` | BF16 | 10.16 GB (9.47 GiB) | `e1158207fdbd082ed9b34df2b86ea8ba1e33b2f17e1a53e25a4a9b88b095a8db` |

This is **only the diffusion model**; it does not contain the MOSS text encoder or VAE.

## Sample images

The author's outputs at 864 × 1152, seed 1200, with the settings below and the prompt as written (one or two sentences each). Full prompts, settings and checksums are in [`assets/manifest.json`](assets/manifest.json). They were rendered with the live recipe (MossYume + the two LoRAs), which the released file renders pixel for pixel. They show individual outcomes, not a measured success rate.

| Cliff at sunset | Rainy crossing | Bamboo forest |
|---|---|---|
| ![Woman with long silver hair in a green military coat on a cliff at sunset](assets/silver_hair_cliff.jpg) | ![Tokyo street crossing in the rain with transparent umbrellas](assets/rainy_crossing.jpg) | ![Swordswoman in a dark blue kimono drawing a katana in a bamboo forest](assets/bamboo_swordswoman.jpg) |

| "MORI CAFE" | "NEON HORIZON" | Moss robot |
|---|---|---|
| ![Wooden cafe at the edge of a forest with a MORI CAFE sign](assets/mori_cafe.jpg) | ![Futuristic city poster titled NEON HORIZON](assets/neon_horizon_poster.jpg) | ![Giant robot covered in moss sitting in tall grass](assets/moss_robot.jpg) |

## Use in ComfyUI

1. Put the file in `ComfyUI/models/diffusion_models/` and load it with **Load Diffusion Model** (or the [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite)'s `MOSS Loader`).
2. Load the `qwen3.5_9b_int8_convrot.safetensors` text encoder (Load CLIP, type `moss_image`) and the `flux2-vae.safetensors` VAE from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image). These are the files used in every test below.
3. Sample from an empty latent with these settings:

| Setting | Tested reference |
|---|---|
| Steps | 8 |
| CFG | 3.5 |
| Sampler / scheduler | Euler / simple |
| Flow shift | 9 |
| Size | 864 × 1152 |
| Negative prompt | empty |

A ready workflow with these settings: [`HaDeS MOSS Sakuga8 v1.0 - Suite workflow.json`](HaDeS%20MOSS%20Sakuga8%20v1.0%20-%20Suite%20workflow.json) (HaDeS MOSS Suite nodes; with seed 1200 it renders the first sample above pixel for pixel).

Leave any Turbo LoRA off: Faithful is already in this file. CFG above 1 runs the model twice per step (it uses the negative prompt): about 5 s per image at 864 × 1152 on an RTX 5090. **Not measured on this model:** other step counts, other sizes, CFG outside 3-4, other samplers.

## Construction

**MossYume v0.1 (BF16) → the two LoRAs below → MOSS Model Saver** (HaDeS MOSS Suite 1.0.4, BF16, rounding `nearest`). The recipe, with these credits, is written in the file header (`hades/recipe`).

| Part | Strength | Notes |
|---|---:|---|
| [MossYume v0.1](https://huggingface.co/duongve/MossYume) by duongve | base | Anime finetune of MOSS-Image-Base, Apache 2.0. Our copy matches the author's file (SHA-256 `8807f1ea...2747b27`). |
| [Turbo Faithful 8-steps v0.1](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) | 1.00 | Our eight-step LoRA for Base (Turbo 8-steps v2.0 and our PCM LoRA, both ours). Made for CFG above 1 and flow shift 9. |
| QwenLook Base | 0.60 | Our text-to-image LoRA, not published separately. |

The strengths and the CFG were chosen by the author on blind sheets (images labelled with letters, order shuffled per prompt, key kept apart), then baked. The baked file renders the live recipe pixel for pixel on the 12 test prompts.

## Evaluation and limits

Measured on a clean ComfyUI, RTX 5090: 12 anime prompts written for this test (adults only; two with quoted text, "MORI CAFE" and "NEON HORIZON") × seeds 1200-1202, 864 × 1152. Details and scripts: [`tools/RESULTS.md`](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md), "HaDeS MOSS Sakuga8 v1.0".

**QwenLook strength** (CFG 3.5). "Blind best" counts the author's pick of the best image in each seed row (36 rows, ties split):

| QwenLook | Blind best | Checklist | Text exact | Seed composition r |
|---|---:|---:|---:|---:|
| 0 (MossYume + Faithful only) | 2.5 | 99 % | 5/6 | 0.47 |
| 0.35 | 8.5 | 99 % | 6/6 | 0.48 |
| 0.45 | 13.0 | 100 % | 6/6 | 0.50 |
| **0.60 (this file)** | 12.0 | 99 % | 6/6 | 0.54 |

**CFG** (QwenLook 0.60): 3 → 11.0, **3.5 → 14.0**, 4 → 11.0 rows; checklist 99-100 % and text 6/6 at all three.

- **QwenLook is clearly preferred to none**; 0.45 and 0.60 were not separated (one voter, 12 prompts). The only text miss was without QwenLook. With it, the three seeds of a prompt keep more alike compositions (r 0.47 → 0.54), and colour and sharpness rise.
- **Checklist:** 6 things per prompt written before any image was seen, answered yes / no by MOSS's own text encoder (Qwen3.5-9B). The first is always "an anime-style drawing, not a photograph": 34-36 of 36 at every strength. It is a coarse check and does not grade style.
- **Limits:** one voter and 12 prompts; no comparison with other anime models yet; the poster sample shows that the model may add text that was not asked for (Chinese characters above "NEON HORIZON").

## Credits and license

- **MossYume v0.1** by [duongve](https://huggingface.co/duongve/MossYume), Apache 2.0: the base of this model. Its card credits narugo1992 and Neta.art for datasets.
- **MOSS-Image-Base** by [OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), Apache 2.0.
- **Turbo Faithful v0.1** and **QwenLook Base**: HaDeS (DeVilDoNia).

This model is released under **Apache 2.0**. Changes from MossYume v0.1: the two LoRAs above baked into its diffusion weights.

Made with the free [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite) for ComfyUI ([Comfy Registry](https://registry.comfy.org/nodes/hades-moss-suite)).
