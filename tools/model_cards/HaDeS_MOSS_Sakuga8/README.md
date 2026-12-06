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
| `HaDeS_MOSS_Sakuga8_v1.0_int8_convrot.safetensors` | int8 ConvRot | 5.41 GB | `b1267d9e4f5f7778085f2b98f439af79a9b2622ebe7b3bf46db21f09062b91a7` |
| `HaDeS_MOSS_Sakuga8_v1.0_HMS_v1.safetensors` | HMS v1 | 3.96 GB | `1380d89fcad6538046ebdc17cc544578aa2ebbd74ef716d1803b2734e43b19d3` |

These are **only the diffusion model**; they do not contain the MOSS text encoder or VAE.

**Smaller files**, made from the BF16 file with the HaDeS MOSS Suite's MOSS Model Saver and loaded the same way, with the same settings:
- **int8 ConvRot** (the layout of Comfy-Org's `*_int8_convrot` files): very close to BF16. On the 12 test prompts below, mean pixel difference 7.7 / 255 (2.1 % at thumbnail size), the same compositions, both quoted texts right.
- **HMS v1** (the Suite's own W4A8 / W6A8 quantization, calibrated at 8 steps, CFG 3.5, euler / simple): for less VRAM. Same compositions, more details change (12.2 / 255, 3.5 %); one of the two quoted texts lost a letter.
- Both about 3 s per image at 864 x 1152 on an RTX 5090. One seed per prompt; details in [`tools/RESULTS.md`](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md), "HaDeS MOSS Sakuga8 v1.0 int8 ConvRot and HMS v1".

## Sample images

![SAKUGA8 poster: an adult woman with long silver hair in a black kimono with a giant calligraphy brush, an ink dragon and a city, the title, subtitle and tagline drawn by the model](assets/sakuga8_cover_poster.jpg)

The author's own renders with this file and no LoRAs, chosen from about 100: 8 steps, CFG 3.5, euler / simple, flow shift 9, seed 1200, 1344 x 1792, prompt as written, negative `worst quality, bad anatomy, jpeg artifacts, 3D render, realistic`. All the lettering (the title above, the manuscript's Latin, the manga page number) was drawn by the model in the same pass; nothing was edited afterwards. Full prompts (1,200-3,800 characters each) and settings are in [`assets/manifest.json`](assets/manifest.json). They show individual outcomes, not a success rate.

| Illuminated manuscript | Manga page | One woman, four media |
|---|---|---|
| ![Medieval illuminated manuscript page with an adult female astronomer holding an armillary sphere, titled ATLAS STELLARUM and LUX IN TENEBRIS](assets/illuminated_manuscript.jpg) | ![Black-and-white seinen manga page in four panels with the same adult detective on a night railway platform](assets/manga_page.jpg) | ![The same adult woman in a dark green dress in watercolour, oil, graphite and anime cel shading, side by side](assets/four_media.jpg) |

| Ukiyo-e storm | Painters' atelier |
|---|---|
| ![Ukiyo-e woodblock print of an adult woman in a straw rain cape crossing a wooden bridge over storm waves](assets/ukiyoe_storm.jpg) | ![Panoramic anime illustration of painters, a sculptor and an ink painter at work in an atelier inside an old railway station](assets/painters_atelier.jpg) |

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
| Negative prompt | empty in the measurements below; the samples use `worst quality, bad anatomy, jpeg artifacts, 3D render, realistic` |

A ready workflow with these settings: [`HaDeS MOSS Sakuga8 v1.0 - Suite workflow.json`](HaDeS%20MOSS%20Sakuga8%20v1.0%20-%20Suite%20workflow.json) (HaDeS MOSS Suite nodes, 864 x 1152, empty negative, one of the 12 test prompts).

**Prompting notes** (the author's experience over about 100 renders, not measured):
- Unlike MOSS-Image Base, **the negative prompt matters** here. `3D render, realistic` in it makes the occasional realistic or 3D-looking image rarer; it still appears sometimes.
- It recognises many styles and media by name (ukiyo-e, sumi-e, watercolour, coloured pencil, oil, manga page, illuminated manuscript, 1990s hand-painted film still), and many characters and artists. The samples use none of them.
- Long, detailed natural-language prompts work well, including exact text in quotes.

Leave any Turbo LoRA off: Faithful is already in this file. CFG above 1 runs the model twice per step (it uses the negative prompt): about 5 s per image at 864 × 1152 on an RTX 5090. **Not measured on this model:** other step counts, other sizes (the samples above are 1344 x 1792 single outcomes), CFG outside 3-4, other samplers, negative prompts.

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
