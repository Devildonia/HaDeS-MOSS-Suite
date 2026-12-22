<div align="center">

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/banner.jpg" alt="HaDeS MOSS Suite: ComfyUI nodes for MOSS-Image" width="100%">

# HaDeS MOSS Suite

**ComfyUI nodes for the MOSS-Image model family: from your first image to your own merged model.**

[![Comfy Registry](https://img.shields.io/badge/Comfy_Registry-hades--moss--suite-6b8f3c)](https://registry.comfy.org/publishers/hades/nodes/hades-moss-suite)
[![License: MIT](https://img.shields.io/badge/License-MIT-6b8f3c)](LICENSE)
[![YouTube tutorials](https://img.shields.io/badge/YouTube-tutorials-c4302b)](https://www.youtube.com/@Devildonia)
[![Hugging Face models](https://img.shields.io/badge/Hugging_Face-models-ffcc33)](https://huggingface.co/DeVilDoNia)

[Your first image](#your-first-image) · [What you can do](#what-you-can-do) · [Nodes](#nodes) · [Workflows](#example-workflows) · [Videos](#video-tutorials) · [Models](#models-and-loras-made-with-the-suite)

</div>

- **Simple to start:** six nodes make an image, and rarely used settings stay folded.
- **Everything in one pack:** prompts, layouts, faces, inpainting, LoRAs, merging, comparing and saving, with no extra dependencies.
- **Measured, not assumed:** what the nodes and tooltips claim about quality and speed comes from tests you can read in [tools/RESULTS.md](tools/RESULTS.md).

**New here?** Watch the [install and full tour video](https://youtu.be/8NzcIaAxDR0) (8 min): installation, the four model files, your first image and a tour of the Suite. Audio in English, Spanish, French, German and Italian.

## Your first image

1. **Install** the Suite from ComfyUI-Manager (search *HaDeS MOSS Suite*) or with `git clone` (below), and restart ComfyUI.
2. **Open the Basic Generation example**: ComfyUI's template browser lists the Suite's examples under its name, or drag [`examples/HaDeS MOSS Suite - Basic Generation.json`](examples) onto the canvas. If a file is missing, ComfyUI offers to download it; the example needs:
   - `moss_image_base_bf16.safetensors` in `models/diffusion_models`
   - `qwen3.5_9b_int8_convrot.safetensors` in `models/text_encoders`
   - `flux2-vae.safetensors` in `models/vae` (these three from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image))
   - `HaDeS-MOSS-Turbo-8steps-v1.0.safetensors` in `models/loras` ([HaDeS MOSS Turbo](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo))
3. **Write your prompt and press Run.** Type what you want in the Prompt Enhancer's box; the image is saved in `output/MOSS` with its settings in the PNG. With the Turbo LoRA on it samples at 8 steps; switch the Turbo LoRA node off for 25 steps without it.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/workflow.jpg" alt="The Basic Generation example: MOSS Loader, Prompt Enhancer, Latent, Turbo LoRA, KSampler and Image Saver with the finished image" width="100%">

## Installation

From **ComfyUI-Manager**, search for *HaDeS MOSS Suite*; or with git:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Devildonia/HaDeS-MOSS-Suite
```

Restart ComfyUI. No extra dependencies. Needs a ComfyUI with MOSS-Image support (tested on 0.43.0 and 0.46.0) and the weights from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image).

## What you can do

### Put everything in its place

Describe the picture in a sentence and the Prompt Enhancer drafts the boxes. Move them in the **Layout Editor**, then generate.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/layout.jpg" alt="The Layout Editor with its boxes, and the poster made from them" width="75%">

### Fix faces, eyes and hands

**Face Detailer** finds them with MOSS-Image's own text encoder and redraws each one larger. No YOLO, SAM or other node pack.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/detailer.jpg" alt="A face and a pair of eyes before and after MOSS Face Detailer" width="100%">

### Keep your prompts, and how each image was made

**Prompt Library** opens a window to search, edit and reuse your prompts. A recipe also keeps the seed, size and sampler settings of its image.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/library.jpg" alt="The Prompt Library window with a recipe, and the image that recipe makes" width="100%">

### Complete workflows, ready to open

Each picture opens its video tutorial. The files are in [`examples/`](examples) and [`examples/advanced/`](examples/advanced).

<table>
<tr>
<td width="33%" align="center"><a href="https://youtu.be/YMf4mXA2mP0"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_poster.jpg" alt="Production Poster" width="100%"></a><br><b>Production Poster</b><br>a poster with checked text, at x2</td>
<td width="33%" align="center"><a href="https://youtu.be/6R7Bq8DWGUk"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_comic.jpg" alt="Comic Page" width="100%"></a><br><b>Comic Page</b><br>six panels with speech balloons</td>
<td width="33%" align="center"><a href="https://youtu.be/05gXitS0-Ro"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_assets.jpg" alt="Game Assets" width="100%"></a><br><b>Game Assets</b><br>nine transparent PNG files</td>
</tr>
<tr>
<td width="33%" align="center"><a href="https://youtu.be/gZAbtNuMslM"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_anime2photo.jpg" alt="Anime to Photo" width="100%"></a><br><b>Anime to Photo</b><br>a drawing as a live-action photograph</td>
<td width="33%" align="center"><a href="https://youtu.be/KZS7GnzSPY4"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_photo2anime.jpg" alt="Photo to Anime" width="100%"></a><br><b>Photo to Anime</b><br>one photo, two drawn styles</td>
<td width="33%" align="center"><a href="https://youtu.be/xjRdvFm-XFY"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_storyboard.jpg" alt="Storyboard" width="100%"></a><br><b>Storyboard</b><br>four frames, the same character</td>
</tr>
<tr>
<td width="33%" align="center"><a href="https://youtu.be/msa9IT02J_E"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_anypaint.jpg" alt="AnyPaint" width="100%"></a><br><b>AnyPaint</b><br>inpaint and outpaint</td>
<td width="33%" align="center"><a href="https://youtu.be/F-YUrXzOCFQ"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_pose.jpg" alt="Fixed Pose" width="100%"></a><br><b>Fixed Pose</b><br>one depth map, any character</td>
<td width="33%" align="center"><a href="https://youtu.be/X1I_yZD1OMs"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-MOSS-Suite/main/assets/readme/g_styles.jpg" alt="Styles" width="100%"></a><br><b>Styles</b><br>one prompt, a list of styles</td>
</tr>
</table>

## Nodes

| Group | Nodes |
| --- | --- |
| **1 Generate** | [**Loader**](NODES.md#moss-loader): model, text encoder and VAE in one node<br>[**Latent**](NODES.md#moss-latent): size, batch and the seed the samplers share<br>[**Prompt Enhancer**](NODES.md#moss-prompt-enhancer): your prompt as written, or a longer prompt or a layout written by MOSS-Image's own text encoder; a list of styles<br>[**Prompt Library**](NODES.md#moss-prompt-library): reads prompts and recipes from a library, with a window to search and edit them<br>[**Prompt Save**](NODES.md#moss-prompt-save): keeps a prompt, and the settings of its image, in a library<br>[**KSampler**](NODES.md#moss-ksampler): sampling and decoding in one node, with a `turbo` input<br>[**Turbo LoRA**](NODES.md#moss-turbo-lora): few-step LoRAs, their steps and CFG read from the file<br>[**Draft Preview**](NODES.md#moss-draft-preview): a fast, rough preview of the final image<br>[**AnyPaint**](NODES.md#moss-anypaint): inpaint, outpaint, or both at once<br>[**Storyboard Split**](NODES.md#moss-storyboard-split): cuts a sheet into its panels<br>[**Background Key**](NODES.md#moss-background-key): makes a plain background transparent<br>[**Image Saver**](NODES.md#moss-image-saver): PNG with A1111 metadata and hashes |
| **2 Fix and Guide** | [**Face Detailer**](NODES.md#moss-face-detailer): redraws faces, eyes or hands; no YOLO or SAM<br>[**Control (color / depth)**](NODES.md#moss-control-color--depth): guides the image with a color or depth map<br>[**Depth Map**](NODES.md#moss-depth-map): a depth map from a photo<br>[**Layout Editor**](NODES.md#moss-layout-editor): boxes on a canvas: what goes where<br>[**Layout Compiler**](NODES.md#moss-layout-compiler): turns a layout into prompt and latent |
| **3 LoRA** | [**Multi-LoRA**](NODES.md#moss-multi-lora): any number of LoRAs, with strength per layer group<br>[**LoRA Extractor**](NODES.md#moss-lora-extractor): the difference between two models as a LoRA<br>[**LoRA Merger**](NODES.md#moss-lora-merger): two LoRAs into one file<br>[**LoRA Resize**](NODES.md#moss-lora-resize): a LoRA at a lower rank |
| **4 Models** | [**Model Block Merger**](NODES.md#moss-model-block-merger): two models, mixed by layer groups<br>[**Multi-Model Merger**](NODES.md#moss-multi-model-merger): several models: TIES, DARE, Model Stock, SLERP<br>[**Model Saver**](NODES.md#moss-model-saver): bf16, int8 ConvRot or HMS v1, with the recipe in the file<br>[**Metadata Reader**](NODES.md#moss-metadata-reader): reads that recipe back |
| **5 Compare and Check** | [**Compare Sampler**](NODES.md#moss-compare-sampler): up to four models on one labelled sheet<br>[**Compare Sheet**](NODES.md#moss-compare-sheet): up to four images on one sheet, with a blind mode<br>[**Image Compare**](NODES.md#moss-image-compare): two images under a slider, with the figures of what changed<br>[**Text Check**](NODES.md#moss-text-check): reads the text in an image and compares it with what you asked for<br>[**Suite Telemetry**](NODES.md#moss-suite-telemetry): checks the pipeline and reports its settings<br>[**Sampler Metadata**](NODES.md#moss-sampler-metadata): the settings the sampler used |

Full reference, with every input and the measurements behind it: **[NODES.md](NODES.md)**. The nodes work in the classic canvas and in Nodes 2.0; to use plain widgets, see [Interface](NODES.md#interface).

## Example workflows

ComfyUI's template browser lists them under the Suite's name, or drag a file from [`examples/`](examples) onto the canvas. They use the official file names and carry their download links, so ComfyUI offers to download missing models. What each one does and needs: **[EXAMPLES.md](EXAMPLES.md)**.

## Video tutorials

On [YouTube](https://www.youtube.com/@Devildonia), in two playlists: *HaDeS MOSS Suite - Basic Tutorials* and *HaDeS MOSS Suite - Advanced Tutorials*. They build the workflows from an empty canvas, node by node.

## Models and LoRAs made with the Suite

- [HaDeS MOSS v1.0 Turbo](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-v1.0-Turbo): one file, MOSS-Image Base with Turbo 8-steps v1.0 and our QwenLook LoRA (not published separately) baked in, run at 8 steps and CFG 1 with no separate LoRA; BF16 and int8 ConvRot.
- [HaDeS MOSS Turbo](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo): few-step LoRAs trained from zero by DMD on one GPU, with no image dataset (rank 2, layers 24-41, about 3.5 MB each). Turbo 8-steps v2.0 (the newest) and v1.0 are for MOSS-Image Base, and Turbo 8-steps SFT v1.0 is for MOSS-Image SFT. The earlier Turbo, Turbo Diverse (4 steps) and Turbo 8-steps v0.7 are also for SFT. Turbo Faithful v0.1 (8 steps, CFG 2, shift 9) and Turbo Fast v0.1 (4 steps, CFG 1) are for Base: v2.0 merged with a PCM LoRA (31.9 MB); Faithful stays close to Base's own 25-step image for the same seed. Load them through the `turbo` input on `MOSS KSampler`. See the [model card](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/model_cards/HaDeS_MOSS_Turbo/README.md), [measurements](tools/RESULTS.md) and [training script](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/moss_dmd_train.py).
- [HaDeS MOSS Detailer](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Detailer): a LoRA for fine detail on MOSS-Image Base and SFT (v0.1, 28.3 MB, trained with `tools/moss_pcm_train.py`). At 0.5, 25 steps, on 12 prompts: x1.10 sharper on Base and x1.06 on SFT, saturation unchanged; small things in the picture can change ([measurements](tools/RESULTS.md)).
- [HaDeS MOSS Edit](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Edit): edit LoRAs. Anime2Photo SFT v0.1 (18.6 MB, for MOSS-Image SFT) turns an anime or cartoon drawing into a live-action photograph in the `Anime to Photo` example; trained further from poke7887's Anime2Real v2.0 - SFT ([measurements](tools/RESULTS.md)).
- [MOSS-Image HMS](https://huggingface.co/DeVilDoNia/MOSS-Image-HMS): MOSS-Image Base and SFT in HMS v1, the Suite's own quantization (Base 3.96 GB against 10.2 GB in bf16), written by `MOSS Model Saver`.
- [HaDeS MOSS Sakuga8](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Sakuga8): an anime and illustration model, v2.0; its recipe and credits are in the model card.
- [Bulle d'Encre](https://huggingface.co/DeVilDoNia/Bulle-d-Encre) (preview): a MOSS-Image style model made with the Suite's mergers; its recipe is in the file (`MOSS Metadata Reader`).

## More

- [CHANGELOG.md](CHANGELOG.md): what changed in each version.
- [tools/RESULTS.md](tools/RESULTS.md): the measurements.
- [DEVELOPMENT.md](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/DEVELOPMENT.md): tests and tools, for people working on the Suite.
- [Issues](https://github.com/Devildonia/HaDeS-MOSS-Suite/issues): questions and bug reports.
- [HaDeS Anima Suite](https://github.com/Devildonia/HaDeS-Anima-Suite): the sister suite, for Anima.

<details>
<summary><b>Version summary</b></summary>

**By version** (details in [`CHANGELOG.md`](CHANGELOG.md)): **0.2.0 / 0.3.0:** the turbo LoRAs and the KSampler's `turbo` input. **0.4.0:** `MOSS Loader` (model, text encoder and VAE in one node), `MOSS Multi-LoRA` (any number of LoRAs, searchable picker, strength per layer group), `MOSS Prompt Enhancer` (writes a caption or a layout with MOSS-Image's own text encoder), `MOSS Layout Editor` (boxes edited on a canvas), a shared seed on `MOSS Latent` and stochastic rounding in `MOSS Model Saver`. **0.4.1:** `MOSS Image Saver` (PNG with A1111 metadata and hashes for Civitai). **0.5.0:** `MOSS Metadata Reader` and model / LoRA recipes. **0.6.0:** `MOSS Control (color / depth)`. **0.6.1:** edit mode in `MOSS Prompt Enhancer` for MOSS-Image edit LoRAs. **0.7.0:** Dev Tools (`MOSS Layout Regions`, `MOSS Image Audit`) and `tools/moss_edit_eval.py`. **0.7.1:** `MOSS Image Saver` multi-stage metadata (`primary_stage_metadata`) and native preview widget fix. **0.7.2:** Dev Tools additions (`MOSS Pair Guard`, `MOSS Recipe Preview`, both removed in 0.7.3) and model-free `examples/dev/` organization. **0.7.3:** `denoise_mode exact` in `MOSS KSampler`, an `info` output on every node, Dev Tools repository-only. **0.7.4:** `denoise_mode` tooltip with the measured result; Registry description without the removed nodes. **0.7.5:** `detailed` mode and random prompts in `MOSS Prompt Enhancer`. **0.8.0:** `MOSS Compare Sheet` (up to four images labelled with their LoRA, saved as one sheet); the Layout Editor places layout items the Prompt Enhancer dropped. **0.8.1:** `MOSS Text Check` (reads the text in an image and compares it with the layout or the expected text), a blind mode in `MOSS Compare Sheet`, `MOSS Compare Sampler` (up to four models sampled and compared in one node), an on / off switch on `MOSS Turbo LoRA`, and the fixes of an external audit. **0.9.0:** layout from a sentence (the Layout Editor's DRAFT LAYOUT and GENERATE buttons: the Prompt Enhancer drafts the boxes, you adjust them, then generate), in every frontend view; the `Layout from a Sentence` and `Compare Models` examples; Model Saver `nearest` with the weights of a whole-in-VRAM load; the fixes of a second external audit. **0.9.1:** Layout Editor fixes (a click picks the smallest box under the pointer; a box without its caption no longer blocks DRAFT LAYOUT), Text Check reads the quoted texts of a caption prompt, half the Compare Sheet RAM with batches, and a CI check of the published package. **0.9.2:** hotfix: picking the right file in a Suite widget now clears a missing model's red frame (it stayed until a reload); the `Basic Generation` example of the first video tutorial. **0.9.3:** the MOSS Image Saver names the model the KSampler sampled with (a merge made in the workflow as `merge: a + b`, without a model hash) and lists a LoRA used in two stages once; the examples of the second, third and fourth video tutorials (Turbo 8 steps + Upscale x2, Prompt Enhancer, LoRA Toolkit) and the new Metadata example of the fifth (each stage's image saved with its own settings through `primary_stage_metadata`). **0.9.4:** the Model Block Merger and Multi-Model Merger name a model loaded with Load Diffusion Model in their recipe, so a saved merge's recipe and the Metadata Reader show both models, and the Compare Sampler and Compare Sheet label such a model by its file instead of "unknown model"; the examples of the sixth, seventh and eighth video tutorials (Merge, Save and Telemetry around a test recipe; Compare Models with four models, a LoRA at four strengths and blind mode; Layout from a Sentence as the fisherman poster on HaDeS MOSS v1.0 Turbo). **0.9.5:** `HMS v1` precision in `MOSS Model Saver` (the Suite's own quantization, about 3.96 GB, for MOSS-Image models and merges in the official fused layout, on a CUDA GPU). **0.9.6:** in Nodes 2.0 a link dropped on a styled field connects (e.g. MOSS Latent's width / height into the Prompt Enhancer), and a caption draft keeps the Prompt Enhancer's width / height, so the Layout Compiler's latent follows a linked size. **0.9.7:** the 16 findings of the 0.9.6 audit fixed (quantization named from the file, a LoRA at 0 not counted as used, a `write_metadata` switch and blind sheets with the key apart, safe PNG saves, HMS checks before calibrating, irregular layout answers, Telemetry diagnostics); the Img2Img and HMS v1 Converter examples of the tenth and eleventh video tutorials, and the Control example rebuilt for the ninth. **0.9.8:** six advanced example workflows in `examples/advanced/` (Production Poster, Merge Lab, Two Stages Two Models, LoRA Surgery, Fixed Pose, Low VRAM), each measured; `MOSS Text Check` reads a whole batch and passes on the best image; Compare labels and blind keys say how a merge was made. **0.9.9:** `MOSS Depth Map` (Depth Anything V2 with the attention scaled once: a clean depth map for MOSS Control where the usual node gives a blur), and the Fixed Pose example makes its map from your photo. **1.0.0:** the 19 findings of the 0.9.9 audit fixed (a LoRA that does not fit the model is an error, no hash for a replaced model file, MOSS Control without its adapter stops with the cause, Telemetry checks each stage on its own, safer mergers and trainers), a `strict` option in `MOSS Text Check`, and `MOSS Depth Map` on `transformers` with no other node pack's code. **1.0.1:** `MOSS Depth Map` reads only a safetensors file from `models/depth_anything` (Depth-Anything-V2-Large-hf), no pickle and nothing of another node pack (1.0.0 was flagged on the Registry). **1.0.2:** `MOSS Model Saver` saves int8 ConvRot models and their merges again, LoRAs work on HMS v1 models (the Low VRAM example's Turbo), and `%date:...%` works in `MOSS Image Saver`'s file name. **1.0.3:** `MOSS Draft Preview` (a fast, rough preview of the final image at its size, seed and prompt), a LoRA that changes `video_embedder` works next to the control adapter in MOSS Multi-LoRA (the edit LoRA of the Anime to Photo example), and the `Anime to Photo` advanced example. **1.0.4:** `MOSS Model Saver` `nearest` bakes LoRAs the way ComfyUI's Dynamic VRAM loading applies them, so a baked file renders like the live LoRAs again (pixel for pixel on 12 of 12 prompts); `MOSS Turbo LoRA` CFG up to 6 (for Turbo Faithful); the `Photo to Anime` advanced example. **1.0.5:** a `style` list in `MOSS Prompt Enhancer` (295 styles MOSS-Image models recognise, or `random`); the 19 findings of an outside audit of 1.0.4 fixed (the KSampler never loses a sampled image over its report, a model or LoRA file replaced under the same name is read again and credited correctly, `MOSS Text Check` strict mode everywhere, `MOSS Control` at 0 leaves the conditioning untouched, few-step LoRAs recognised at the CFG they were made for, truncated files reported); MOSS tooltips no longer stay on screen next to HaDeS Anima Suite, and lists open at the chosen value. **1.0.6:** `MOSS Face Detailer` (an ADetailer-style face fixer: MOSS-Image's own text encoder finds the faces, no YOLO, SAM or other node pack; each face is redrawn at about 1 MP, with or without a turbo LoRA), `MOSS Image Compare` (two images under a slider, with the figures of what changed), the `Face Detailer` and `Styles` examples, and the fixes of two outside audits (A / B pair check with every face pass, Image Saver A1111 line after a primary stage, Text Check, Metadata Reader). **1.0.7:** simpler first use, nothing removed: the menu grouped by task (1 Generate to 5 Compare and Check), `MOSS Turbo LoRA` steps and CFG read from the LoRA file, `MOSS Prompt Enhancer` starting `as written`, rarely touched inputs folded as advanced, rows the current choice does not use drawn faded, shorter tooltips; `MOSS Face Detailer` `target` face / eyes / hands; `MOSS Image Saver` reads the settings from the workflow without Telemetry; `MOSS Layout Editor` `prompt` and `latent` outputs; `MOSS Model Saver` saves into `models/diffusion_models`; large images decode without closing ComfyUI; `MOSS LoRA Block Weight` deprecated (Multi-LoRA does the same); the fixes of an outside audit. **1.0.8:** `MOSS Prompt Library` and `MOSS Prompt Save` (keep prompts in a library file and load one again by index, by name or at random; a sample library comes with the Suite) and the `Prompt Library` example; the node menu lists the categories in their numbers. **1.0.9:** hotfix: since 1.0.7 the MOSS Loader and everything after it (Prompt Enhancer, KSampler, Image Saver) ran again on every Run, even with nothing changed; now an unchanged workflow comes from ComfyUI's cache and only changed or new nodes run ([measured](tools/RESULTS.md#cache-nodes-ran-again-on-every-run-in-107-and-108-2026-12-14-suite-109)). **1.1.0:** `MOSS Storyboard Split` (cuts a storyboard sheet into its panels: it finds the gutters between them, or cuts an even grid) and the `Storyboard` advanced example (one prompt, a 2 x 2 sheet, four frames of the same character, each refined at 1280 x 720). **1.2.0:** `MOSS Background Key` (makes the plain background connected to an image's edge transparent, white inside an object kept, optional crop) and the `Game Assets`, `Comic Page`, `Manga Page` and `Storyboard to Video` advanced examples. **1.3.0:** `MOSS AnyPaint` (inpaint, outpaint and both at once with the MOSS AnyPaint LoRA, ported in one node from the moss-anypaint nodes with the same image pixel for pixel, a `turbo` input and a crop mode for small masks on big pictures), MOSS Image Saver metadata for AnyPaint, the `AnyPaint` advanced example, and the fixes of an outside audit. **1.4.0:** prompt recipes (`MOSS Prompt Save` keeps the seed, size and sampler settings of the image with its prompt, and `MOSS Prompt Library` gives them back in nine new outputs), a window to search, edit and organise a prompt library, three sample recipes and the `Prompt Recipes` example; linked rows show again on ComfyUI frontend 1.59; the fixes of an outside audit; and this README with pictures, the references in `NODES.md` and `EXAMPLES.md`.

</details>
