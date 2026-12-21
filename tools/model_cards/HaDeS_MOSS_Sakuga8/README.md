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
  - merge
  - safetensors
---

# HaDeS MOSS Sakuga8 v2.0

An eight-step anime and illustration model for MOSS-Image in ComfyUI, in one file. Like v1.0, it starts from **[MossYume v0.1](https://huggingface.co/duongve/MossYume) by duongve**; v2.0 adds more anime and illustration influences to the mix. Against v1.0 it draws sharper lines and stronger colour, and in a blind test the author preferred it on 25 of 30 prompts. **No separate Turbo or other LoRA is needed.**

| File | Precision | Size | SHA-256 |
|---|---|---|---|
| **`HaDeS_MOSS_Sakuga8_v2.0.safetensors`** | BF16 | 10.16 GB (9.47 GiB) | `24ce670358c1ec06c6a93fb7ff97ca466c0f456009072f089079b41a9a2093f1` |

It is **only the diffusion model**; the MOSS text encoder and VAE are separate (see below). The v1.0 files (BF16, int8 ConvRot, HMS) stay in this repository: [v1.0 card](README_v1.0.md).

## Sample images

![SAKUGA8 V2.0 poster: an adult woman with long silver hair in a black kimono, a giant calligraphy brush, a dragon, a pagoda and a modern city](assets/v2_cover_poster.jpg)

| Potter | Restaurant kitchen |
|---|---|
| ![Anime illustration of an adult ceramic artist shaping a clay vase on a wheel, both hands on the vase](assets/v2_potter.jpg) | ![Anime illustration of an elderly chef slicing salmon and an adult apprentice arranging sushi](assets/v2_sushi_kitchen.jpg) |

| Ligne claire | Maki-e lacquer | Scratchboard |
|---|---|---|
| ![European comic illustration of an adult journalist in a green coat and a stationmaster at Brussels station in 1937](assets/v2_station_ligne_claire.jpg) | ![Black and gold lacquer picture of an adult samurai woman with a golden phoenix](assets/v2_maki_e.jpg) | ![White on black scratchboard of an adult ballet dancer with two black swans under the moon](assets/v2_scratchboard.jpg) |

The author's own renders, straight from the sampler: no LoRAs, no face detailer, no editing, only reduced in size. Chosen from 308, all with seed 1200, so they show individual outcomes, not a success rate. The lettering was drawn by the model. Full prompts and settings: [`assets/manifest_v2.0.json`](assets/manifest_v2.0.json).

## Use in ComfyUI

1. Put the file in `ComfyUI/models/diffusion_models/` and load it with **Load Diffusion Model** (or the [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite)'s `MOSS Loader`).
2. Load `qwen3.5_9b_int8_convrot.safetensors` (Load CLIP, type `moss_image`) and the `flux2-vae.safetensors` VAE, both from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image).
3. Sample from an empty latent with one of these settings:

| | Author's showcase | Alternative | Blind test |
|---|---|---|---|
| Steps | 8 | 8 to 12 | 8 |
| CFG | 4 | 3.5 to 4 | 3.5 |
| Sampler / scheduler | heun / linear_quadratic | er_sde / simple | er_sde / simple |
| Flow shift | 5 (the model's default) | 5 | 9 |
| Samples above | poster, kitchen, scratchboard | potter, station, maki-e (12 steps) | none |

These settings have not been compared with each other. Heun runs the model about twice per step, so it takes about twice as long as er_sde at the same step count.

The samples use this negative prompt: `worst quality, low quality, jpeg artifacts, ... realistic, photorealistic, 3d render, hyperrealistic` (complete in the manifest).

A ready workflow: [`HaDeS MOSS Sakuga8 v2.0 - Suite workflow.json`](HaDeS%20MOSS%20Sakuga8%20v2.0%20-%20Suite%20workflow.json) (HaDeS MOSS Suite nodes). It draws the restaurant kitchen above at 2720 x 1536 in about 40 s on an RTX 5090; run again on a clean ComfyUI, the scene was the same and small details differed (a missing lamp).

**Leave any Turbo LoRA off** when sampling: one is already in this file.

## Construction

**MossYume v0.1 (BF16) → the five LoRAs below → MOSS Model Saver** (HaDeS MOSS Suite, BF16, rounding `stochastic`).

| Part | Strength | Notes |
|---|---:|---|
| [MossYume v0.1](https://huggingface.co/duongve/MossYume) by duongve | base | Anime finetune of MOSS-Image-Base |
| [Turbo Faithful 8-steps v0.1](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) | 1.00 | Ours; the eight steps. Also in v1.0 |
| QwenLook Base | 0.60 | Ours, not published separately. Also in v1.0 |
| [Hassaku MOSS v0.1](https://civitai.com/models/3042737) by Ikena | 0.70 | **New.** Its difference from MOSS-Image-Base, extracted as a rank 128 LoRA |
| Illustration style LoRA | 0.60 | **New.** Ours, not published separately |
| [MOSS-Image-heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal) by KBlueLeaf | 0.20 | **New.** Part of its difference from MOSS-Image-Base, extracted as a rank 256 LoRA |

## v2.0 against v1.0

30 new prompts, half written as sentences and half as tags, one seed each, 1152 x 1536, 8 steps, CFG 3.5, er_sde / simple, flow shift 9, RTX 5090. The author voted without knowing which model drew which image:

| | v1.0 | v2.0 |
|---|---:|---:|
| **Blind vote, all prompts** | 5 | **25** |
| Sentence prompts (15) | 2 | 13 |
| Tag prompts (15) | 3 | 12 |
| Checklist (6 items per prompt, read by MOSS's text encoder) | 177 / 180 | 172 / 180 |
| Sharpness (median Laplacian variance) | 431 | 778 |
| Colour (mean chroma) | 21.3 | 24.6 |
| Crushed shadows | 1.6 % | 4.2 % |
| Seconds per image | 10.5 | 9.9 |

- **What it costs:** v2.0 has deeper blacks and lost a few more checklist items than v1.0. Looking at those misses by eye, at least two were real (nobody holding the train straps; a katana at the waist instead of across the knees) and two were mistakes of the reader.
- **Limits:** one voter, one seed per prompt. In the author's experience almost every style v1.0 knew still works and a few were lost; this has not been measured. The model may add small text nobody asked for.
- Details: [`tools/RESULTS.md`](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md), "HaDeS MOSS Sakuga8 v2.0".

## Credits and license

- **[MossYume v0.1](https://huggingface.co/duongve/MossYume)** by duongve, Apache 2.0. Its card credits narugo1992 and Neta.art for datasets.
- **[Hassaku MOSS v0.1](https://civitai.com/models/3042737)** by Ikena. Its page allows merges and asks for credit.
- **[MOSS-Image-heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal)** by KBlueLeaf, Apache 2.0.
- **[MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** by OpenMOSS-Team, Apache 2.0: the model under all of them.
- **Turbo Faithful v0.1**, **QwenLook Base** and the illustration style LoRA: HaDeS (DeVilDoNia).

This model is released under **Apache 2.0**. Changes from MossYume v0.1: the parts above merged into its diffusion weights.

Made with the free [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite) for ComfyUI ([Comfy Registry](https://registry.comfy.org/nodes/hades-moss-suite)).
