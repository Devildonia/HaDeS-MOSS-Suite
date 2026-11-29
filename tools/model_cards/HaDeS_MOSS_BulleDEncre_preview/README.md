---
license: apache-2.0
base_model:
  - OpenMOSS-Team/MOSS-Image-SFT
  - OpenMOSS-Team/MOSS-Image-Base
pipeline_tag: text-to-image
tags:
  - comfyui
  - diffusion-single-file
  - moss-image
  - comic
  - anime
  - illustration
  - safetensors
  - not-for-all-audiences
---

# Bulle d'Encre — a MOSS-Image preview

*Bulle d'encre* is French for "ink speech balloon". It is a single-file MOSS-Image text-to-image checkpoint for ComfyUI with a style of its own: European comic ink and colour with an anime soul, comic pages with panels and speech balloons, and the readable text MOSS-Image is good at.

> **Preview.** Bulle d'Encre is an early look at the tests for a future HaDeS finetune of MOSS-Image: merges of [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) and [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) with the author's own LoRAs baked in. The full finetune, with a much larger dataset, is in progress; these files show where it is heading, not the finished model.

**Preview 2 (2026-11-30)** is the current version: a new recipe built around two of the author's style LoRAs, one on each base model, with settings measured on 352 images. [Preview 1](#preview-1-2026-11-19) stays below, unchanged.

| File | Version | Precision | Size | SHA-256 |
|---|---|---|---|---|
| `Bulle_d_Encre_preview_2.safetensors` | Preview 2 | BF16 | 10.16 GB (9.47 GiB) | `27a95df65766040670d2ae12008edab9c916c8ec10d7b9e77b2962442ab40863` |
| `Bulle_d_Encre_preview_2_int8_convrot.safetensors` | Preview 2 | int8 ConvRot | 5.41 GB (5.04 GiB) | `9041f2a8fd8c996ecd34dca423fd651dd70bdbf3fe13e465e6df37bb0f203487` |
| `HaDeS_MOSS_preview_beta.safetensors` | Preview 1 | BF16 | 10.16 GB (9.47 GiB) | `6eb28847975138ac75cf99ff6c77fbeae6ea614266e76409035c9aaf7fdd2e9d` |
| `HaDeS_MOSS_preview_beta_int8_convrot.safetensors` | Preview 1 | int8 ConvRot | 5.41 GB (5.04 GiB) | `121b0bd309c8f2a678d13b176c4b226d24edba38532f51d7771f9bdd5dcbe3e6` |

These are **only the diffusion model**; they do not contain the MOSS text encoder or VAE. **No separate Turbo or other LoRA is needed** to run them.

## Preview 2 sample images

Display-size JPEGs (768 px wide) of the author's outputs at 1472 × 1920, all with **the same seed, 1200**, and each a **single attempt**: no seed picking and no second try. They show what the prompt alone achieves, not a measured success rate. The prompts are long natural-language descriptions written with the [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite) Prompt Enhancer; the full prompts, negative prompts and settings are in [`assets/preview2/manifest.json`](assets/preview2/manifest.json). The signature "HaDeS" in some corners was asked for in the prompt.

| | | |
|---|---|---|
| ![A woman on a railway platform opens her coat to show an ocean with ships and a lighthouse inside](assets/preview2/ocean_coat.jpg) | ![A rainy Paris street, the bookshop LA DERNIÈRE PAGE, a bookseller and a woman with a green umbrella](assets/preview2/bookshop.jpg) | ![A desert expedition: an archaeologist with a map on the truck's hood, a guide pointing at ruins, plate AB-1945-CZ](assets/preview2/desert_expedition.jpg) |
| ![Vintage travel poster reading RIVIERA ITALIANA and ESTATE 1958, a woman with a yellow scooter](assets/preview2/riviera_poster.jpg) | ![Black-and-white engraving of a lighthouse keeper with a lantern in a storm](assets/preview2/lighthouse_engraving.jpg) | ![Art Nouveau card of a winter queen in a birch arch](assets/preview2/ice_queen.jpg) |
| ![Four-panel comic page: a train conductor finds a fox with a green scarf and shares his bread](assets/preview2/conductor_fox.jpg) | ![Six-panel comic page: two women at a kitchen table argue over a letter and make up](assets/preview2/six_panels.jpg) | ![Zero gravity in a spacecraft: an engineer reaches for a red handle, coffee drops and notebooks float](assets/preview2/zero_gravity.jpg) |
| ![Three pedestrians in a row with red, yellow and blue umbrellas on a wet crossing](assets/preview2/three_pedestrians.jpg) | ![Isometric cutaway of a seven-storey apartment building](assets/preview2/cutaway_building.jpg) | ![Cut-paper collage of a queen on a bridge between two castles](assets/preview2/paper_collage.jpg) |
| ![Copperplate botanical plate titled FLORA MECHANICA, a flower with clockwork](assets/preview2/flora_mechanica.jpg) | ![Four panels of the same woman by a fountain in spring, summer, autumn and winter](assets/preview2/four_seasons.jpg) | |

**About the sample PNGs** (on Civitai, with full metadata): they were rendered with the release candidate, which holds the same 378 tensors as `Bulle_d_Encre_preview_2.safetensors` bit for bit; only the header differs (title and the recipe's LoRA labels). Their workflows and settings reproduce them: load a PNG and pick `Bulle_d_Encre_preview_2.safetensors` in the loader. A different ComfyUI setup (other custom nodes, attention) can change small details at 15 steps; that is the setup, not the model.

## Use in ComfyUI

1. Put the `.safetensors` file in `ComfyUI/models/diffusion_models/` and load it with **Load Diffusion Model** (or the Suite's `MOSS Loader`).
2. Load the `qwen3.5_9b_int8_convrot.safetensors` text encoder (Load CLIP, type `moss_image`) and the `flux2-vae.safetensors` VAE from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image).
3. Sample from an empty latent:

| Setting | Recommended for Preview 2 |
|---|---|
| Size | 1472 × 1920 (used for every test below) |
| Steps | **15**; **20** for busy scenes; 10 is the measured minimum |
| CFG | **3.5** (2.5-4.5 all work) |
| Flow shift | **7** (7-9; 5 gave more small errors) |
| Sampler / scheduler | Euler / simple |
| Negative prompt | `worst quality, bad anatomy, bad hands, jpeg artifact` |

### How these settings were measured

352 images on the author's prompts (text, comic pages, a crowd, an engraving), seeds 1200-1201, 1472 × 1920, on an RTX 5090; MOSS Text Check reads the drawn text. Details: [`tools/RESULTS.md`](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md), "Bulle d'Encre Preview 2".

| Steps (CFG 3.5, shift 7) | Text exact | Time per image | What changes |
|---|---:|---:|---|
| 4 | 6 / 8 | 6.9 s | not usable: dark and muddy, text fails |
| 6 | 8 / 8 | 10.0 s | the layout is there on simple scenes |
| 10 | 8 / 8 | 16.0 s | the measured minimum for reliable results |
| **15** | 8 / 8 | **23.7 s** | the author's setting |
| **20** | 8 / 8 | **30.9 s** | the busiest scene settles: pose and layout as at 40 steps |
| 30 / 40 | 8 / 8 | 46.2 / 61.0 s | only details change |

- **From 15 to 20 steps** simple scenes barely change; busy ones (many loose objects, as in the zero-gravity cabin) can still move a pose or an object. Above 20, only small details change: not worth the time.
- **CFG and shift at 15 steps:** all nine combinations of CFG 2.5 / 3.5 / 4.5 and shift 5 / 7 / 9 drew every text exactly, and in blind sheets the author found all of them usable and the choice a matter of taste. Shift 5 is the one exception: the only image he rejected was shift 5 on both seeds, and over 200+ renders he saw more small errors and weaker prompt adherence with it.
- **Lower CFG for few steps does not help:** although a 4-step turbo recipe is baked in, it is only at 0.25; CFG 1.5 gave worse text than CFG 3.5 at 4, 6, 8 and 10 steps.

## Preview 2: construction

Two Block Mergers inside each base model, then one between them, all with the Suite's MOSS Model Block Merger, baked in BF16 by MOSS Model Saver (stochastic rounding: the file renders the live graph pixel for pixel). The recipe is in the file header (`hades/recipe`), with the unpublished LoRAs given as labels.

- **Base side:** Base + [the author's 4-step PCM turbo recipe at 0.25, style LoRA A at 1.0] merged with Base + [QwenLook Base at 0.6]: layers 0-23 and 36-41 at 0.40, layers 24-35 at 0, text embedder / time modulation / input-output at 0.40.
- **SFT side:** the same with SFT, style LoRA B at 1.0 and QwenLook SFT at 0.6, same ratios.
- **Final merge, Base side / SFT side:** layers 0-23 at 0.32, 24-35 at 0.64, 36-41 at 0, text embedder / time modulation / input-output at 0 (all Base side).

Both style LoRAs are trained on the author's own images; the turbo recipe and the QwenLook LoRAs are the author's too. None of them is published separately.

**Against Preview 1** (the author's 20 one-shot prompts, one seed, judged by eye): Preview 2 follows a named technique more closely (an engraving with no grey washes, a flat lithographic poster, flat Art Nouveau). On those first prompts it was not better at following every detail; with rewritten prompts and the settings above most of the misses were fixed (prompts and settings changed together, so the two effects are not separated).

## Preview 2: int8 version

`Bulle_d_Encre_preview_2_int8_convrot.safetensors` is the BF16 file saved by MOSS Model Saver in the layout of Comfy-Org's `*_int8_convrot` files. Against BF16 on 8 prompts (seed 1200, 1472 × 1920, 15 steps, CFG 3.5, shift 7):
- **About twice as fast:** 11.4-13.0 s against 23.4-24.7 s per image on an RTX 5090.
- The text reads the same (4 / 4 exact); the same composition on 7 of 8; on the engraving the lighthouse moved. Median difference from BF16: 3.8 % on a 64 px thumbnail.

## Preview 2: known limits

- Seen in the one-shot tests: an object worn or carried in an unusual way (an hourglass on the back) came out beside the person; an animal with an unusual number of legs came out as an ordinary horse; in a crowded jazz club the pianist became a second saxophonist.
- Mirror reflections can be inconsistent.
- Comic-cover prompts can invent publisher logos; check images before you publish them.
- The model is uncensored: in the author's tests it renders adult nudity well (no such images are shown here).

---

## Preview 1 (2026-11-19)

Preview 1 is a merge of SFT and Base with two LoRAs baked in: a style LoRA trained on the author's own images and the published [HaDeS MOSS Turbo 8-steps v1.0](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo). The int8 file is the BF16 one converted, with no other change (see [int8 version](#preview-1-int8-version)). The file keeps its working name, `HaDeS_MOSS_preview_beta`, so the workflows embedded in the sample PNGs load it as they are; it is the file the samples were made with (their metadata carry the same model hash, `6eb2884797`).

### Preview 1 sample images

Display-size JPEGs (768 × 1024) of the author's outputs at 1344 × 1792 with the settings below, all with **the same seed, 1200**, on purpose: they show what the prompt alone achieves, without picking seeds. The prompts are long natural-language descriptions written with the [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite) Prompt Enhancer and refined over a few rounds of corrections (see [How the prompts were made](#how-the-prompts-were-made)); the full prompts, negative prompts and settings are in [`assets/manifest.json`](assets/manifest.json). These examples show individual outcomes, not a measured success rate.

| Cover with title | 1950s black-and-white page | Staircase duel |
|---|---|---|
| ![Album-style cover reading BULLE D'ENCRE, A MOSS-IMAGE PREVIEW, a woman in a sandstorm](assets/cover.jpg) | ![Six-panel black-and-white comic page of a knight, with captions and speech balloons](assets/knight_bw_page.jpg) | ![A bearded swordsman and a woman crossing blades on a palace staircase, with two speech balloons](assets/staircase_duel.jpg) |

| Portrait | Text on every shirt | Album cover |
|---|---|---|
| ![An elderly West African fisherwoman laughing on a pier at sunrise](assets/fisherwoman.jpg) | ![A football player in a locker room, LIONESSES on her shirt and on the shirts behind her](assets/lionesses.jpg) | ![Comic album cover reading THE SECRET OF THE BLACK LIGHTHOUSE, a sailor and his dog rowing in a storm](assets/black_lighthouse.jpg) |

Plain Danbooru-style tag prompts work too, if that is what you are used to from Illustrious or NoobAI models; a few tag-prompted examples are in the Civitai gallery.

### Preview 1 settings

| Setting | Recommended (used for the samples) |
|---|---|
| Size | 1344 × 1792 |
| Steps | 15 |
| CFG | 2.5 (the cover: 3); the author has used up to 5 |
| Sampler / scheduler | Euler / sgm_uniform |
| Flow shift | 5 |
| Skip-layer guidance | Off |
| Negative prompt | `worst quality, bad anatomy, jpeg artifact, colorful` |

CFG 2.5 is the recommended value; the author has also used it up to 5 (his impression, not measured). The strength tests below used Euler / simple; the samples used sgm_uniform. **Not measured on Preview 1:** other step counts, CFG values or sizes.

#### Why the Turbo is baked in at 0.5, and why not to add more

The Turbo LoRA is here at **half strength** to let the model run at 15 steps without changing its style: the aim is the image the style LoRA gives at 25 steps without any Turbo, in fewer steps.

- **Measured** on the style LoRA before this merge (Base + style LoRA, distance to the 25-step, no-Turbo image, in units of the distance between two seeds; lower is closer): at 15 steps, no Turbo gives 0.35-0.45; Turbo at 0.25 gives 0.28. Low Turbo strengths bring 15 steps closer to the 25-step style, not further from it. Strengths above 0.35 were not part of that measurement.
- **The author's tests** (not measured): at 0.5 the Turbo fixes hands and poses while the image stays almost the same as without it. At full strength (1.0) it changes the style: images from different style checkpoints drift toward the same look.

For the style as shown here, use the file without a separate Turbo at 15 steps.

**Faster option:** load the [Turbo 8-steps v1.0](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) on top at **0.5** (with the 0.5 already in the file, that is the full Turbo) and sample at **4-8 steps**. The author has tested it and it works, with some loss of quality in his opinion (not measured).

### Preview 1 construction

1. **SFT × Base merge:** MOSS-Image-SFT with 30 % of MOSS-Image-Base in the 6 blocks 24-29 only (the Suite's MOSS Model Block Merger); every other block, the text embedder, the modulation and the input / output layers are SFT.
2. **LoRAs**, then saved in BF16 with the Suite's MOSS Model Saver. The recipe is written in the file header (`hades/recipe`).

| LoRA | Strength | Notes |
|---|---:|---|
| [HaDeS MOSS Turbo 8-steps v1.0](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) | 0.50 | The author's published DMD LoRA, trained on Base. At half strength it is used here for its look, at 15 steps and CFG 2.5. |
| HaDeS mega style LoRA (checkpoint 5250) | 0.80 | The author's style LoRA, not published separately: trained on Base on 1200 images the author generated in Forge with his own models (some of them unreleased), captioned with their original tag prompts. |

**Why 0.80 for the style LoRA:** strengths 0, 0.5, 0.6, 0.7, 0.8, 0.9 and 1.0 on nine two-character action prompts, two seeds each. The LoRA's effect saturates early: measured as the CLIP-ViT-H distance of each image to the same prompt and seed without the LoRA, 0.7 already gives 89 % of the change at 1.0, and 0.8 gives 95 %. By eye, the failures that grow with strength (a character cloned, poses turning frontal and symmetric) start at 0.8 and grow at 0.9-1.0. The author chose 0.8 for its style.

**Why SFT × Base:** against the same two LoRAs on Base alone, the merge kept more of the prompt in the author's tests (one seed per scene, judged by eye): objects stayed as asked, extra copies of a character were fewer, and named ethnicities came out closer to the description, with the same style.

**Baked against live:** a file can match the LoRAs applied live in ComfyUI only weight for weight; at 15 steps a difference of one rounding step is enough to change small details. Against the same LoRAs loaded live (two prompts, same seed), this file gives the same compositions, characters and light, with small details changed.

### Preview 1 int8 version

`HaDeS_MOSS_preview_beta_int8_convrot.safetensors` is the BF16 file saved by the Suite's MOSS Model Saver in the layout of Comfy-Org's `*_int8_convrot` files: the linear layers of the 42 blocks in int8 with ConvRot (Hadamard rotation) and int8 attention, everything else in BF16. Load it the same way, with the same settings; it needs a ComfyUI recent enough to load those files.

Against the BF16 file on the six sample prompts (seed 1200, 1344 × 1792, 15 steps, Euler / sgm_uniform, the samples' CFG and negative prompt):
- Same compositions in all 6. Mean absolute difference on a 64 px thumbnail: 3.9 % (2.1-6.7 %). Small details change: a pose shifts a little in the duel, the numbers on the shirts in the background of the locker room differ.
- The titles and balloons read the same: "BULLE D'ENCRE", "THE SECRET OF THE BLACK LIGHTHOUSE", the knight page's captions and balloons, "A woman?" / "You don't miss a thing!".
- Sharpness about the same: mean Laplacian variance 2123 against 2054 for BF16.
- The BF16 renders of this test were pixel-identical to the author's sample PNGs, so the samples can be reproduced from their metadata.

Speed was not measured as a benchmark for Preview 1.

### How the prompts were made

The samples follow one workflow with the Suite's Prompt Enhancer: write the idea (or paste a tag prompt), let the `detailed` mode expand it, generate, then paste the prompt back with notes after the label `Correcciones:` / "Corrections:" and generate again, one correction at a time. Things that helped on this model, seen in the author's tests (not measured):

- **Two characters:** give each a place in the frame (`in the lower foreground`, `descending from above`) and name the point of contact (`his cutlass clashing against her rapier`, `his hand grasps her wrist`). Give a second figure clearly different features, or it may come out as a copy of the first.
- **Text:** write the exact words, in quotes or as `the text ...`. One balloon per line, and say whose balloon it is and where: `next to the thief's head, its tail pointing to his mouth`.
- **Camera angles** are followed when written as a full sentence (`The perspective is an extreme low-angle worm's-eye view looking straight up ...`); a short tag such as `low angle` is often ignored.
- **Describe what is there, not what is missing:** negations (`riderless`, `no color`) tend to add what they name. Metaphors are drawn literally (`fruit scattering like jewels` drew jewels).

### Preview 1 known limits

- **Two characters interacting** (pulling, fighting, holding each other) can need a few prompt corrections or other seeds. The samples all use one seed, which made some scenes harder; in the strength test above, some interactions were lost on both seeds.
- **Short camera-angle tags** are often ignored; see above.
- **Unrequested brand logos** can appear on common objects (a coffee-shop logo on takeaway cups, a car maker's badge on a bus grille). Describe the object plainly (`plain white takeaway cups`) and check images before you publish them.
- Now and then a fake signature, an extra copy of an object, or invented small text (signs, kanji) in the background.
- The style LoRA's images included mature content, so the model can produce it when asked.

## Credits and license

Built on [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) and [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), released under [Apache 2.0](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE). The LoRAs baked in are the author's own. These checkpoints are released under Apache 2.0. ComfyUI tooling: [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite).
