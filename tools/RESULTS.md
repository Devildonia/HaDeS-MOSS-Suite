# Measurement results (2026-11-03)

`<archive>` is the maintainer's local measurement archive (images and run records, not published); `<ComfyUI>` is the ComfyUI install the runs used.

[MOSS-edit layer ablation (2026-11-10)](#moss-edit-layer-ablation-2026-11-10); [Edit benchmark, scored blind (2026-11-12)](#edit-benchmark-chinoll-armv5-and-no-lora-scored-blind-2026-11-12).

<!-- index: start -->
## Index

Every section by topic, in the order it appears below (newest work is near the end).

**Audits:** [Audit 0.9.6: the 16 findings checked and fixed (2026-11-26)](#audit-096-the-16-findings-checked-and-fixed-2026-11-26); [Audit 0.9.9: the 19 findings checked and fixed (2026-11-28)](#audit-099-the-19-findings-checked-and-fixed-2026-11-28); [Audit fixes after 1.0.4 (2026-12-07)](#audit-fixes-after-104-2026-12-07).

**Face, eye and hand detailer; Image Compare; AnyPaint:** [Turbo face detailer: settings and Qwen as the face finder (2026-12-06)](#turbo-face-detailer-settings-and-qwen-as-the-face-finder-2026-12-06); [Turbo face detailer: VRAM and time against a full x2 pass (2026-12-08)](#turbo-face-detailer-vram-and-time-against-a-full-x2-pass-2026-12-08); [MOSS Image Compare: SSIM / PSNR check and the default threshold (2026-12-08)](#moss-image-compare-ssim--psnr-check-and-the-default-threshold-2026-12-08); [Face Detailer example: the thirteenth video's take (2026-12-09)](#face-detailer-example-the-thirteenth-videos-take-2026-12-09); [Qwen as a hand and eye finder: phase 1 of the hand / eye detailer check (2026-12-10)](#qwen-as-a-hand-and-eye-finder-phase-1-of-the-hand--eye-detailer-check-2026-12-10); [MOSS AnyPaint: port, Turbo v2.0 and crop mode (2026-12-17)](#moss-anypaint-port-turbo-v20-and-crop-mode-2026-12-17).

**Advanced workflows and video tutorials:** [Layout and Text Check on a poster (2026-11-21, for the eighth video tutorial)](#layout-and-text-check-on-a-poster-2026-11-21-for-the-eighth-video-tutorial); [Production Poster, the first advanced workflow (2026-11-26, Suite 0.9.8)](#production-poster-the-first-advanced-workflow-2026-11-26-suite-098); [Merge Lab, the second advanced workflow (2026-11-26, Suite 0.9.8)](#merge-lab-the-second-advanced-workflow-2026-11-26-suite-098); [Two stages, two models, the third advanced workflow (2026-11-26, Suite 0.9.8)](#two-stages-two-models-the-third-advanced-workflow-2026-11-26-suite-098); [Low VRAM, the sixth advanced workflow (2026-11-26, Suite 0.9.8)](#low-vram-the-sixth-advanced-workflow-2026-11-26-suite-098); [Fixed pose, the fifth advanced workflow (2026-11-26, Suite 0.9.8)](#fixed-pose-the-fifth-advanced-workflow-2026-11-26-suite-098); [LoRA surgery, the fourth advanced workflow (2026-11-26, Suite 0.9.8)](#lora-surgery-the-fourth-advanced-workflow-2026-11-26-suite-098); [Compare models and LoRAs (2026-11-21, for the seventh video tutorial)](#compare-models-and-loras-2026-11-21-for-the-seventh-video-tutorial); [Merge, save and telemetry: a test recipe (2026-11-21, for the sixth video tutorial)](#merge-save-and-telemetry-a-test-recipe-2026-11-21-for-the-sixth-video-tutorial); [What the MOSS Image Saver writes (0.9.3, 2026-11-21, for the fifth video tutorial)](#what-the-moss-image-saver-writes-093-2026-11-21-for-the-fifth-video-tutorial); [The LoRA toolkit on Bulle d'Encre (2026-11-21, for the fourth video tutorial)](#the-lora-toolkit-on-bulle-dencre-2026-11-21-for-the-fourth-video-tutorial); [MOSS Control (color / depth) on Base, SFT and Turbo (2026-11-24, for the ninth video tutorial)](#moss-control-color--depth-on-base-sft-and-turbo-2026-11-24-for-the-ninth-video-tutorial); [Img2Img: `denoise_mode` `core` vs `exact` on the tutorial fisherman (2026-11-24, for the tenth video tutorial)](#img2img-denoise_mode-core-vs-exact-on-the-tutorial-fisherman-2026-11-24-for-the-tenth-video-tutorial); [HMS v1 vs BF16 live comparison on Base (2026-11-25, for the eleventh video tutorial)](#hms-v1-vs-bf16-live-comparison-on-base-2026-11-25-for-the-eleventh-video-tutorial); [Draft preview: does a quick draft predict the final image? (2026-12-03)](#draft-preview-does-a-quick-draft-predict-the-final-image-2026-12-03); [Anime to Photo workflow and HaDeS MOSS Edit Anime2Photo SFT v0.1 (2026-12-02 / 03)](#anime-to-photo-workflow-and-hades-moss-edit-anime2photo-sft-v01-2026-12-02--03); [Photo to Anime workflow (2026-12-03 / 04)](#photo-to-anime-workflow-2026-12-03--04).; [Install and full tour video: the take (2026-12-10, Suite 1.0.7)](#install-and-full-tour-video-the-take-2026-12-10-suite-107)

**Edit LoRAs:** [MOSS-edit layer ablation (2026-11-10)](#moss-edit-layer-ablation-2026-11-10); [Edit benchmark: chinoll, armV5 and no LoRA, scored blind (2026-11-12)](#edit-benchmark-chinoll-armv5-and-no-lora-scored-blind-2026-11-12); [Edit LoRA's `video_embedder` part next to the control adapter (2026-12-03)](#edit-loras-video_embedder-part-next-to-the-control-adapter-2026-12-03).

**LoRA tools and LoRA formats:** [LoRA Extractor](#lora-extractor); [LoRA Resize and LoRA Merger](#lora-resize-and-lora-merger); [Where LoRAs act (LoRA Block Weight)](#where-loras-act-lora-block-weight); [Community LoRA formats in the core loader](#community-lora-formats-in-the-core-loader); [LoRA atlas: block recipes on three LoRAs (2026-11-17)](#lora-atlas-block-recipes-on-three-loras-2026-11-17).

**Published models:** [QwenLook LoRA and HaDeS MOSS v1.0 Turbo (2026-11-13)](#qwenlook-lora-and-hades-moss-v10-turbo-2026-11-13); [HaDeS MOSS v1.0 Turbo int8 ConvRot (2026-11-14)](#hades-moss-v10-turbo-int8-convrot-2026-11-14); [Bulle d'Encre Preview 2 (2026-11-29 / 30)](#bulle-dencre-preview-2-2026-11-29--30); [Finetune comparison at 8 steps: Shutter8, Juggernaut Moss Turbo, Kromoss, Latentia Candid (2026-12-05)](#finetune-comparison-at-8-steps-shutter8-juggernaut-moss-turbo-kromoss-latentia-candid-2026-12-05); [HaDeS MOSS Sakuga8 v1.0: MossYume + Turbo Faithful + QwenLook (2026-12-05)](#hades-moss-sakuga8-v10-mossyume--turbo-faithful--qwenlook-2026-12-05); [HaDeS MOSS Sakuga8 v1.0 int8 ConvRot and HMS v1 (2026-12-06)](#hades-moss-sakuga8-v10-int8-convrot-and-hms-v1-2026-12-06).; [Turbo Faithful v0.1 on other models and on anime prompts (2026-12-10)](#turbo-faithful-v01-on-other-models-and-on-anime-prompts-2026-12-10)

**Few-step (turbo) LoRAs and Detailer LoRA:** [Few-step LoRAs](#few-step-loras); [Turbo LoRAs above CFG 1 (2026-11-08)](#turbo-loras-above-cfg-1-2026-11-08); [HaDeS MOSS v0.9.4 baked Turbo: CFG / step screen (2026-11-11)](#hades-moss-v094-baked-turbo-cfg--step-screen-2026-11-11); [Baked v0.9.4 versus SFT/Base + Turbo LoRA v0.9 (2026-11-11)](#baked-v094-versus-sftbase--turbo-lora-v09-2026-11-11); [Held-out v0.9.4 versus SFT + Turbo v0.9: eight new scenes (2026-11-11)](#held-out-v094-versus-sft--turbo-v09-eight-new-scenes-2026-11-11); [Quick practical comparison: baked v0.9.4 versus SFT + Turbo v0.7 (2026-11-11)](#quick-practical-comparison-baked-v094-versus-sft--turbo-v07-2026-11-11); [HaDeS MOSS v0.9.4 Turbo outside 8 steps / CFG 1: steps, CFG and café bias (2026-11-11)](#hades-moss-v094-turbo-outside-8-steps--cfg-1-steps-cfg-and-café-bias-2026-11-11); [Turbo v1.0: neutral people prompts against the café bias (2026-11-12)](#turbo-v10-neutral-people-prompts-against-the-café-bias-2026-11-12); [HaDeS MOSS v0.9.4 Turbo: source and baked recipe (2026-11-11)](#hades-moss-v094-turbo-source-and-baked-recipe-2026-11-11); [Turbo v2.0 (Base, 2048 prompts and 2048 regression pairs, 2026-11-25)](#turbo-v20-base-2048-prompts-and-2048-regression-pairs-2026-11-25); [PCM pilot, Turbo + PCM recipes and HaDeS MOSS Detailer v0.1 (Base, 2026-11-27)](#pcm-pilot-turbo--pcm-recipes-and-hades-moss-detailer-v01-base-2026-11-27).

**Prompt Enhancer, styles, layout and Text Check:** [Prompt Enhancer (first try)](#prompt-enhancer-first-try); [MOSS Text Check on a batch (2026-11-26, Suite 0.9.8)](#moss-text-check-on-a-batch-2026-11-26-suite-098); [Phase 0: bias, SFT vs Base, text and layout](#phase-0-bias-sft-vs-base-text-and-layout); [Prompt Enhancer `detailed` mode and random prompts (2026-11-13)](#prompt-enhancer-detailed-mode-and-random-prompts-2026-11-13); [MOSS Text Check: reader on drawn text (2026-11-17)](#moss-text-check-reader-on-drawn-text-2026-11-17); [MOSS Text Check and MOSS Compare Sampler: three-view frontend acceptance (2026-11-18)](#moss-text-check-and-moss-compare-sampler-three-view-frontend-acceptance-2026-11-18); [Layout mode: Prompt Enhancer boxes and MOSS placement (2026-11-19)](#layout-mode-prompt-enhancer-boxes-and-moss-placement-2026-11-19); [Linked width / height into the Prompt Enhancer (YouTube report, 2026-11-23)](#linked-width--height-into-the-prompt-enhancer-youtube-report-2026-11-23); [Layout Editor DRAFT LAYOUT / GENERATE: acceptance in four views (2026-11-19, after audit 0.8.1)](#layout-editor-draft-layout--generate-acceptance-in-four-views-2026-11-19-after-audit-081); [Bulle d'Encre: style phrases and text-rendering factors (2026-11-19)](#bulle-dencre-style-phrases-and-text-rendering-factors-2026-11-19); [Prompt Enhancer style list: which style names MOSS recognises (2026-12-06)](#prompt-enhancer-style-list-which-style-names-moss-recognises-2026-12-06); [Style list on Sakuga8: long prompt against short prompt (2026-12-07)](#style-list-on-sakuga8-long-prompt-against-short-prompt-2026-12-07).; [MOSS Prompt Library and Prompt Save: example run and UI check (2026-12-14, Suite 1.0.8)](#moss-prompt-library-and-prompt-save-example-run-and-ui-check-2026-12-14-suite-108); [MOSS Storyboard Split: pilot and UI check (2026-12-15)](#moss-storyboard-split-pilot-and-ui-check-2026-12-15); [MOSS Background Key: game assets pilot (2026-12-16)](#moss-background-key-game-assets-pilot-2026-12-16); [Storyboard to Video: MiniMax H3 first / last frame clips (2026-12-15)](#storyboard-to-video-minimax-h3-first--last-frame-clips-2026-12-15); [Comic page and manga page: speech balloons from one prompt (2026-12-16)](#comic-page-and-manga-page-speech-balloons-from-one-prompt-2026-12-16)

**Quantization: int8, HMS v1 and experiments:** [Attention backends and int8 speed](#attention-backends-and-int8-speed); [Merging an int8 ConvRot finetune](#merging-an-int8-convrot-finetune); [Experimental quantization — MOSS Base repeatability pilot (2026-11-21)](#experimental-quantization--moss-base-repeatability-pilot-2026-11-21); [Native NVFP4 block projections on MOSS Base — 2026-11-21](#native-nvfp4-block-projections-on-moss-base--2026-11-21); [Native ConvRot W4A4 block projections on MOSS Base — 2026-11-21](#native-convrot-w4a4-block-projections-on-moss-base--2026-11-21); [Native W4A8 on MOSS Base — 2026-11-21](#native-w4a8-on-moss-base--2026-11-21); [Native W6A8 on MOSS Base — 2026-11-21](#native-w6a8-on-moss-base--2026-11-21); [Experimental codec pilot protocol (2026-11-21, before candidate scoring)](#experimental-codec-pilot-protocol-2026-11-21-before-candidate-scoring); [Phase 3: Complete MOSS Base FWHT-64 5-bit checkpoint and 10-scene evaluation (2026-11-22)](#phase-3-complete-moss-base-fwht-64-5-bit-checkpoint-and-10-scene-evaluation-2026-11-22); [Native mixed-precision priority (W4A8 + W6A8, no custom loader)](#native-mixed-precision-priority-w4a8--w6a8-no-custom-loader); [HMS v1 calibration — 2026-11-22](#hms-v1-calibration--2026-11-22); [HMS v1 against int8 ConvRot and BF16 (Base, 2026-11-27)](#hms-v1-against-int8-convrot-and-bf16-base-2026-11-27).

**Merging, layer groups and bias:** [fp16-fixed files (residual stream rescale)](#fp16-fixed-files-residual-stream-rescale); [Multi-Model Merger methods](#multi-model-merger-methods); [Layer groups (SFT -> Base)](#layer-groups-sft---base); [Bias by merge (`--mode bias_merge`)](#bias-by-merge---mode-bias_merge); [HaDeS MOSS beta v0.8: blind vote (2026-11-08)](#hades-moss-beta-v08-blind-vote-2026-11-08).

**Sampling: samplers, shift, SLG, denoise, upscaling:** [Two-resolution sampling (prototype)](#two-resolution-sampling-prototype); [Upscaling a MOSS latent](#upscaling-a-moss-latent); [Resolution and flow shift](#resolution-and-flow-shift); [Skip-layer guidance (SLG)](#skip-layer-guidance-slg); [Samplers and schedulers](#samplers-and-schedulers); [MOSS KSampler denoise_mode: core against exact on img2img (2026-11-12)](#moss-ksampler-denoise_mode-core-against-exact-on-img2img-2026-11-12).

**Saving, metadata and other nodes:** [Model Saver](#model-saver); [Dev Tools validation (2026-11-11)](#dev-tools-validation-2026-11-11); [MOSS Image Saver: selected-stage provenance and UI validation (2026-11-11)](#moss-image-saver-selected-stage-provenance-and-ui-validation-2026-11-11); [Pair Guard and Recipe Preview: development-node validation (2026-11-11)](#pair-guard-and-recipe-preview-development-node-validation-2026-11-11); [Model Saver nearest and live LoRAs (2026-11-18)](#model-saver-nearest-and-live-loras-2026-11-18); [Compare Sheet peak RAM (2026-11-19, audit 0.8.1 #9)](#compare-sheet-peak-ram-2026-11-19-audit-081-9); [MOSS Depth Map (2026-11-28)](#moss-depth-map-2026-11-28); [MOSS Depth Map without another node pack's code (2026-11-28, after the 0.9.9 Registry flag)](#moss-depth-map-without-another-node-packs-code-2026-11-28-after-the-099-registry-flag); [Model Saver nearest and Dynamic VRAM (2026-12-05)](#model-saver-nearest-and-dynamic-vram-2026-12-05); [MOSS Image Saver without Suite Telemetry (2026-12-10, Suite 1.0.7)](#moss-image-saver-without-suite-telemetry-2026-12-10-suite-107).; [Cache: nodes ran again on every run in 1.0.7 and 1.0.8 (2026-12-14, Suite 1.0.9)](#cache-nodes-ran-again-on-every-run-in-107-and-108-2026-12-14-suite-109)

**Setup and other notes:** [Original benchmark environment](#original-benchmark-environment); [AI-model reviews (qualitative, not measurements)](#ai-model-reviews-qualitative-not-measurements); [VAE decode at large sizes (2026-12-10, Suite 1.0.7)](#vae-decode-at-large-sizes-2026-12-10-suite-107).

<!-- index: end -->

## Original benchmark environment

Measured with `tools/moss_eval.py` on an RTX 5090, ComfyUI 0.43.0 local API. 1024x1024, er_sde / simple / 25 steps / CFG 2.5,
model shift 5.0, negative `nsfw, worst quality, bad anatomy, watermark, jpeg artifact` (the official ComfyUI templates),
text encoder `mossImage_base_txt_int4` (w4a8 with codebook), VAE `flux2-vae`. Models: `mossImage_sft_bf16` and `mossImage_base_bf16`
(fused `proj.qkv`, 42 layers). Ethnicity counts are by eye on the contact sheets. ComfyUI runs with `--use-sage-attention` (the
launcher's flag, read from the server on 2026-11-04), so every image here was sampled with SageAttention.

## Few-step LoRAs

Two community LoRAs, both applied to `mossImage_sft_bf16`: `lodestones-8-steps-dmd2-lora` (DMD2, rank 128, fp32) and
`moss_image_sft_4_steps_lora_v2_600_avg_rank_72_bf16` (4 steps, resized from rank 128 to 99% Frobenius, ranks 2–121 per layer).
Both train every linear of all 42 layers with split q/k/v and nothing outside the layers.

**Correction (2026-11-05):** `lodestones-8-steps-dmd2-lora` came from a Civitai reupload described as an SFT LoRA. By SHA256
(`7683fe1f…`) it is `8-steps-dmd2-lora.safetensors` from `lodestones/Kromoss` (also `lora_dmd2.safetensors` in
`lodestones/MOSS-Image-Base-8-steps-dmd`): an 8-step DMD2 LoRA distilled from **MOSS-Image Base**, for Base and Kromoss. Every
"lodestones" / "DMD2" result in this file is that Base LoRA run on SFT, not lodestones' SFT LoRA
(`lodestones/MOSS-Image-SFT-8-steps-dmd`, `lora.safetensors`), which has not been tested here. akhaliq's 4-step v2.0 file matches
its own repo (`154c7f14…`).

**Size of the change** (‖ΔW‖ / ‖W‖ against SFT, mean per layer group, both LoRAs alike): 0.03% in layers 0–23, 0.06% in 24–29,
0.08–0.11% in 30–41; the largest are q / k in 32–41 and `ffn_up_gate` (up to 0.16%). In the 4-step LoRA, `v`, `ffn_up_gate` and
`ffn_down` of layers 24–38 kept rank 2–5 at 99% energy: there the change is nearly one direction per weight.

**bf16 rounding.** bf16 steps are about 0.4% of a weight, larger than these changes. The core LoRA loader adds the delta in fp32
and rounds to the weight's dtype to nearest (`comfy/float.py`, stochastic rounding only for fp8). The delta applied to the bf16
SFT weights, against the LoRA's own delta, checked offline on seven weights:

| Weights | Elements changed | Applied delta / intended (norm) | Cosine to intended |
|---|---|---|---|
| layers 0, 10, 22 (q, o, ffn_down) | 7–13% | 0.54–0.66 | 0.41–0.50 |
| layer 28 v | 13–14% | 0.79–0.80 | 0.61–0.62 |
| layers 32, 36, 40 (q, ffn_up_gate, k) | 21–30% | 0.93–1.00 | 0.76–0.87 |

Loaded the usual way on a bf16 model, these LoRAs therefore apply about half their change in the early and middle layers. The
core bypass loader (`LoraLoaderBypassModelOnly`, "for debugging") leaves the weights as they are and runs the LoRA beside them, but
it skips split q/k/v on a fused `proj.qkv` model (126 "not in model state_dict" warnings per LoRA); the bypass runs below load copies
with fused `proj.qkv` written by HaDeS MOSS LoRA Resize at rank 512 (lossless: the qkv rank is the sum of q, k and v), which load
with no warning.

**Images** (`--mode turbo`, euler / simple / CFG 1 as the cards give, 8 steps for DMD2 and 4 for the 4-step LoRA, against SFT at
er_sde / simple / 25 steps / CFG 2.5; café woman, fisherman, watercolor fox x seeds 1000–1002, SageAttention):

| Config | Seconds per image | Weights vs bypass, layout / edges / texture / color | By eye |
|---|---|---|---|
| SFT, 25 steps (reference) | 15.14 | | |
| SFT alone, 8 steps, CFG 1 | 2.72 | | broken (blur, smeared faces) |
| DMD2, 8 steps, usual loader | 2.72 (5.6x faster) | 10.1 / 0.42 / 0.57 / 3.8 | clean |
| DMD2, 8 steps, bypass | 3.07 | | clean |
| SFT alone, 4 steps, CFG 1 | 1.54 | | broken |
| 4-step LoRA, usual loader | 1.54 (9.8x faster) | 13.1 / 0.61 / 0.47 / 7.3 | clean, one café image with a ghosted double exposure |
| 4-step LoRA, bypass | 1.72 | | clean |

- Both LoRAs do the work: the same SFT at their step counts without them is broken.
- The rounding of the usual loader moves the images about half as much as a new seed (layout 10–13) and gave the one artifact of
  the 18 LoRA images; bypass costs 11–13% more time. Which of the two looks better on the clean images is not measured.
- Next to the reference, both LoRAs give polished, centred, softly lit images; seed-to-seed variety is not measured with enough
  seeds to say whether they narrow it.
- Merging these LoRAs into a bf16 file (as HaDeS MOSS Model Saver would) rounds the same way as the usual loader.

**Where the speed-up lives** (`--mode turbo_groups`: each LoRA at its step count with only some layer groups, through HaDeS MOSS
LoRA Block Weight, which at 1.0 everywhere renders the stock loader's image exactly; distance to the full LoRA's image of the same
seed, layout / edges / texture / color):

| Groups kept | DMD2, 8 steps | By eye | 4-step LoRA | By eye |
|---|---|---|---|---|
| 0–23 | 15.9 / 0.77 / 2.48 / 13.0 | broken, as SFT without the LoRA | 12.9 / 0.77 / 4.04 / 13.2 | broken |
| 24–41 | 4.4 / 0.12 / 0.10 / 0.9 | the full LoRA's image | 2.8 / 0.10 / 0.08 / 0.7 | the full LoRA's image |
| 30–41 | 6.9 / 0.27 / 0.18 / 2.1 | same scenes, small changes, clean | 6.2 / 0.27 / 0.18 / 2.2 | same scenes, clean |
| 36–41 | 15.0 / 0.70 / 0.49 / 7.5 | other images, still clean | 12.4 / 0.70 / 1.82 / 9.4 | broken (ghosting, blur) |

- Both LoRAs do their work in layers 24–41: that half alone renders practically the full LoRA's image (closer to it than the
  usual loader is to bypass), and layers 0–23 alone do nothing usable. 30–41 is still enough for both; 36–41 is enough only for DMD2.
- The early layers, where the usual loader loses about half of the change to bf16 rounding, are the ones that matter least, which
  is why the usual loader works anyway.

**Reduced LoRAs** (`--mode turbo_files`, usual loader): layers 24–41 only, from the fused copies, each weight cut to rank r by the
exact SVD of LoRA Resize, factors in bf16. Distance to the full LoRA's image of the same seed, layout / edges / texture / color:

| Layers 24–41 at rank | DMD2: size | DMD2 distance | 4-step: size | 4-step distance |
|---|---|---|---|---|
| (original file, all layers) | 1189 MB | 0 | 327 MB | 0 |
| full rank | 340 MB | 4.3 / 0.11 / 0.09 / 0.9 | 65 MB | 3.0 / 0.10 / 0.08 / 0.7 |
| 32 | 57 MB | 4.4 / 0.11 / 0.10 / 1.0 | 31 MB | 2.9 / 0.10 / 0.11 / 0.7 |
| 16 | 28 MB | 3.6 / 0.10 / 0.10 / 0.7 | 19 MB | 3.3 / 0.11 / 0.09 / 0.7 |
| 8 | 14 MB | 3.0 / 0.10 / 0.08 / 0.8 | 11 MB | 2.9 / 0.11 / 0.10 / 0.5 |
| 4 | 7 MB | 4.1 / 0.12 / 0.09 / 0.8 | 6 MB | 3.1 / 0.12 / 0.09 / 0.6 |
| 2 | 3.6 MB | 4.8 / 0.13 / 0.12 / 1.0 | 3.6 MB | 3.9 / 0.16 / 0.12 / 1.1 |

- Every reduced file renders the full LoRA's images by eye, rank 2 included, at the same speed (2.7 s / 1.5 s per image); the 4-step
  LoRA's ghosted café image comes back in every version, so they reproduce the LoRA, defects too. The distances stay at the level the
  full-rank 24–41 file has (its 5–6 mean pixel difference from the Block Weight route to the same layers is bf16 rounding noise).
- On these 9 images (three prompts, 1024 x 1024) a 3.6 MB rank-2 LoRA on layers 24–41 replaces the 1189 MB DMD2 LoRA.

Text, layout and 2048 x 2048, against each original LoRA file rendered in the same run (usual loader, 3 seeds per prompt):

| Version | Text and layout, 1024 x 1024: layout distance / strings right | 2048 x 2048: seconds / layout distance |
|---|---|---|
| DMD2 original | 0 / 9 of 9 | 12.81 / 0 |
| DMD2, 24–41 rank 8 | 2.4 / 9 of 9 | 12.61 / 3.3 |
| DMD2, 24–41 rank 2 | 2.8 / 9 of 9 | 12.65 / 4.5 |
| 4-step original | 0 / 9 of 9 | 7.02 / 0 |
| 4-step, 24–41 rank 8 | 2.2 / 9 of 9 | 6.95 / 2.2 |
| 4-step, 24–41 rank 2 | 2.7 / 9 of 9 | 6.97 / 2.9 |

- Text: the bakery sign ("FRESH BREAD DAILY" / "open 7am - 3pm"), the three-line poster and the layout JSON poster ("NORTHERN
  LIGHTS" / "14 MARCH 2027 · OSLO") are spelled right in all 54 images, the reduced versions setting the same text as the originals.
- 2048 x 2048: the reduced versions render the originals' images. DMD2 at 8 steps takes 12.8 s against 72.0 s for SFT at 25 steps
  (5.6x). The 4-step LoRA at 4 steps comes out darker and hazier at this size; its card asks for 6–8 steps above 1024, not measured.
**Can the directions be read from the model?** Offline, per weight of layers 24–41 (fused files): the rank-2 directions of each
LoRA's delta, compared between the two LoRAs and with the top 64 singular directions of the SFT weight (fraction of the LoRA's
direction inside that subspace; chance = 64 / dimension). Means over the 18 layers:

| Weight | DMD2 vs 4-step, output / input side (chance ~0.0005) | Inside SFT's top 64, output side (chance) | Inside SFT's top 64, input side (chance) | cos(ΔW, W) |
|---|---|---|---|---|
| qkv | 0.54 / 0.22 | 0.012 (0.007) | 0.166 (0.021) | 0.000 |
| o | 0.42 / 0.11 | 0.022 (0.021) | 0.021 (0.021) | 0.000 |
| ffn_up_gate | 0.33 / 0.21 | 0.007 (0.004) | 0.051 (0.021) | 0.000 |
| ffn_down | 0.40 / 0.21 | 0.049 (0.021) | 0.010 (0.008) | 0.000 |

- The two LoRAs share a large part of their directions, far above chance, but the 4-step LoRA's own card says it was distilled
  from lodestones' DMD (his SFT one, not the Base LoRA measured here), so the two are not independent evidence of a property of the
  model.
- The directions are not the weight's own: at most 17% of a direction lies in SFT's top 64 (qkv input side, 8x chance: the
  LoRA reads from residual directions qkv already reads strongly), mostly near chance, and ΔW is orthogonal to W (no rescaling).
  A turbo patch computed from the SFT weights alone, by their spectrum, is not supported by this; whether activations would give
  the directions is not measured.
**Official `akhaliq/MOSS-Image-SFT-4-steps` files** (`moss_image_sft_4step_v2.0`, `_3step_v1.0`, `_2step_v0.1`; each rank 128,
fp32, all 42 layers, split q/k/v). Their deltas against each other and against the files above, cosine on three weights
(layer 5 q, layer 30 ffn_down, layer 36 ffn_up_gate):

| Pair | 5 q | 30 ffn_down | 36 ffn_up_gate |
|---|---|---|---|
| the 4-step file measured above vs official 4-step v2.0 | 0.99 | 1.00 | 1.00 |
| 4-step v2.0 vs 3-step v1.0 | 1.00 | 1.00 | 1.00 |
| 4-step v2.0 vs 2-step v0.1 | 0.98 | 0.99 | 1.00 |
| 4-step v2.0 vs lodestones DMD2 | 0.00 | 0.57 | 0.53 |

- The 4-step file measured above is a resize of the official 4-step v2.0, so the results above hold for it. The three official
  files are nearly the same LoRA, used at 4, 3 or 2 steps.
- Against DMD2 they are unrelated in the early layers and half aligned in the late ones: the two trainings agree where the LoRAs do
  their work (layers 24–41) and not where they do not.

Cut to layers 24–41 at rank 8 and 2 (fused qkv, from the official files), each at its own step count, against the original file:

| LoRA, steps | Seconds per image | rank 8, photo / text layout distance | rank 2, photo / text layout distance | By eye |
|---|---|---|---|---|
| 4-step v2.0, 4 | 1.54 | 3.8 / 3.1 | 4.5 / 3.6 | cuts render the original's images |
| 3-step v1.0, 3 | 1.25 | 2.6 / 2.0 | 3.4 / 3.2 | cuts render the original's images |
| 2-step v0.1, 2 | 0.96 | 1.7 / 1.6 | 2.4 / 2.1 | original already hazy, glyph edges soft; the cuts the same |

- Text: every string is spelled right in all 81 text and layout images (3 LoRAs x 3 versions x 3 prompts x 3 seeds), cuts included.
- The 2-step LoRA's haze and soft glyphs are the LoRA's own (the original shows them); the rank-2 cut keeps the original's look at
  every step count tried.
- Base and other sizes with the official files are not measured.

**What the rank-2 change reads** (`tools/moss_activations.py`, the official 4-step cut to layers 24–41 at rank 2 on SFT, 4 steps,
euler / simple / CFG 1, café woman / fisherman / fox x seeds 1000–1001, 1024 x 1024). For each weight the change adds `up @ z`
with `z = down @ x` (2 numbers per token). share = mean² / (mean² + variance) of z over the 4096 image tokens of one image (1: the
same z on every token); spread = std of the per-image means over the 6 images / their mean magnitude. Means over the 18 layers and
both z components:

| Weight | share, steps 0 / 1 / 2 / 3 | spread between images, steps 0 / 1 / 2 / 3 |
|---|---|---|
| qkv | 0.91 / 0.88 / 0.87 / 0.87 | 0.10 / 0.08 / 0.13 / 0.14 |
| o | 0.59 / 0.56 / 0.55 / 0.55 | 0.39 / 0.36 / 0.49 / 0.43 |
| ffn_up_gate | 0.59 / 0.59 / 0.60 / 0.61 | 0.33 / 0.36 / 0.36 / 0.33 |
| ffn_down | 0.59 / 0.61 / 0.61 / 0.61 | 0.42 / 0.27 / 0.35 / 0.37 |

- On qkv the change reads nearly the same z on every token and in every image (share ~0.88, spread ~0.1): there it acts close to a
  fixed per-layer, per-step bias on q, k and v.
- On o and the FFN, about 60% of z is a per-image constant and 40% varies by token, and the constant part changes by 30–50%
  between images: there the change depends on the content.

**Fixed biases in place of the LoRA** (`tools/moss_bias_turbo.py`, same LoRA and settings). Calibration on café woman / fisherman /
fox x seeds 1000–1001 with the LoRA: for every LoRA weight, step and token kind (image, text), the mean of the change it adds,
`up @ mean(down @ x)`. Test on held-out seeds 2000–2002 and four prompts (the three above and the bakery sign), 12 images per config:

| Config | Distance to the LoRA's image, layout / edges / texture / color | By eye |
|---|---|---|
| the rank-2 LoRA (reference) | — | clean |
| LoRA without its qkv part | 9.7 / 0.48 / 0.61 / 4.6 | artifacts: ghosted strokes on one café image, "B&EAD" and a broken "DAILY" on the sign |
| LoRA without qkv + calibrated qkv biases | 10.4 / 0.42 / 0.40 / 4.3 | clean, sign spelled right in 3 of 3 |
| no LoRA, calibrated biases on all four weights | 14.3 / 0.55 / 0.52 / 7.9 | clean, sign spelled right in 3 of 3 |
| SFT alone, same 4 steps | 13.3 / 0.73 / 3.96 / 13.1 | broken (blur, smeared faces, unreadable sign) |

- With no LoRA at all, fixed vectors added to the outputs of the 72 late-layer weights (one per weight, step and token kind)
  turn SFT at 4 steps / CFG 1 from broken into clean images and correct text, on seeds the calibration never saw.
- The qkv part of the LoRA matters (without it the images get artifacts) and its fixed bias replaces it.
- The bias-only images differ from the LoRA's more (layout 14 against 10), and by eye they are more alike between seeds (same
  centred pose on the three café images); diversity is not measured.
- The biases are computed from the LoRA's own activations, so this replaces the LoRA's weights, not its training. Whether the
  biases can be found without a LoRA, and how they behave on Base, at other sizes or step counts, is not measured.

**One calibration prompt, and which steps** (`--calib-prompts illustration --bias-steps ...`): biases calibrated on the watercolor
fox alone (seeds 1000–1001), applied with no LoRA at some of the 4 steps only, tested on five prompts the calibration never saw
(café woman, fisherman, bakery sign, three-line poster, layout JSON poster) x seeds 2000–2002. Text = images with every string
right out of 9 (3 text prompts x 3 seeds):

| Biases at steps | Distance to the LoRA, layout / edges / texture / color | Text | By eye |
|---|---|---|---|
| the LoRA (reference) | — | 9 / 9 | clean |
| 0, 1, 2, 3 | 15.1 / 0.47 / 0.65 / 7.6 | 8 / 9 | clean; on layout seed 2000 the title letters overlap |
| 0 | 11.8 / 0.44 / 0.74 / 4.7 | 8 / 9 | composition and text in place, the whole image hazy and soft |
| 0, 1 | 13.3 / 0.45 / 0.43 / 5.2 | 8 / 9 | clean, like all four steps; layout seed 2000 garbled ("NORTHEAN") |
| 3 | 17.4 / 0.68 / 2.62 / 16.2 | 0 / 9 | broken, as SFT alone |
| 1, 2, 3 | 18.1 / 0.66 / 0.76 / 6.8 | 6 / 9 | sharp but off: invented captions on two café images, a fish in a fisherman's hand, doubled words |
| none (SFT alone) | 17.0 / 0.69 / 3.72 / 17.5 | 0 / 9 | broken |

- Biases calibrated on one watercolor prompt fix photos, the sign and the line-break poster at 4 steps; the layout poster fails on
  one of three seeds with every bias set (the LoRA gets it right), so they are general but not complete.
- The first step carries the structure: alone it gives the right composition and text, only soft; without it the image is sharp
  but the model invents content. Steps 0 and 1 together are as clean as all four, so steps 2 and 3 need no bias.

**What the biases are made of** (`--calib-only`, saved biases of three calibrations: fox alone, café woman alone, the three
prompts together). Each bias is `up @ mean(z)`, so its direction lies in the plane of the LoRA's two `up` columns by construction:
the cosines between calibrations (1.000 for qkv, o and ffn_up_gate, 0.98–1.00 for ffn_down, at every step, and step 0 against
steps 1–3 the same) only say that the two numbers of mean(z) keep their ratio. Those numbers, on one weight as an example
(layer 32 qkv, steps 0 / 1 / 2 / 3): fox (-19.5, -0.8) / (-22.3, -1.6) / (-23.1, -1.9) / (-22.1, -2.0); woman (-17.3, -0.5) /
(-21.5, -1.1) / (-22.0, -1.2) / (-21.1, -1.4). Bias norms, mean over the 18 layers:

| Weight | fox / woman norm ratio, steps 0 / 1 / 2 / 3 | norm, steps 0 / 1 / 2 / 3 (three prompts) |
|---|---|---|
| qkv | 1.15 / 1.00 / 1.00 / 1.00 | 6.4 / 7.6 / 7.9 / 7.6 |
| o | 1.39 / 1.19 / 1.16 / 1.15 | 5.8 / 6.4 / 6.6 / 6.1 |
| ffn_up_gate | 1.14 / 1.02 / 0.99 / 0.98 | 1.7 / 1.8 / 1.9 / 1.9 |
| ffn_down | 1.27 / 1.05 / 1.03 / 1.02 | 1.3 / 1.6 / 1.7 / 1.7 |

- One of the two numbers dominates (about 20 to 1 on the example), so each bias is close to one fixed vector per weight, the LoRA's
  first `up` column, times a scale.
- The scale barely depends on the prompt (within 0–20% from step 1 on, 14–39% at step 0) and changes by about 20% between steps.
- Across the 18 layers the vectors differ (9–12 of 18 components for 90% of the energy): one vector per layer and weight.
- So the measured turbo effect is close to adding one bias vector to each of the 72 late-layer linears (MOSS's linears have
  none), with a per-step scale: about 571 thousand numbers. Its directions still come from a LoRA; finding them without one, for
  example by fitting only these biases to SFT at many steps, is not measured.

**Biases fitted with no LoRA** (`tools/moss_bias_fit.py`, 512 x 512, PyTorch attention). Student: SFT at 4 euler / simple steps,
CFG 1, one bias per linear of layers 24–41 and per step (2.3 M numbers), zeros at the start. Teacher: the same SFT at 25 euler /
simple steps, CFG 2.5, biases off. Objective (`teacher_step`): from the student's state at each step the teacher runs its own
schedule down to the next student sigma, and the student's single euler step must land there (mean squared error). 24 training
prompts (photos, illustrations, signs, posters; none of them a test prompt) x 1 seed, Adam lr 5e-4, gradient clip 1.0, 200
iterations (about 19 minutes on the RTX 5090; one iteration with a non-finite gradient skipped).

- The objective does not score what the LoRA does: the LoRA-calibrated biases give a higher loss than zero biases with both
  objectives tried (`final`, the clean-image prediction against the teacher's last latent: 0.870 against 0.470 at 1024 x 1024;
  `teacher_step`: 0.029 against 0.017 at 512 x 512). The LoRA does not follow the teacher's path, so the loss cannot rank results,
  only the images can.
- Fitting lowered the loss from 0.0172 to 0.0029. A first run at lr 2e-3 with no clip went to NaN within 20 iterations.

Test of the fitted biases (`moss_bias_turbo.py --biases`, 512 x 512, held-out prompts and seeds 2000–2002):

| Config | Distance to the LoRA, layout / edges / texture / color | By eye |
|---|---|---|
| the 4-step LoRA (reference) | — | clean |
| fitted biases, all 4 steps | 12.1 / 0.59 / 0.73 / 7.2 | coherent scenes, sign spelled right in 3 of 3; faces over-textured, some clutter (fruit in a cup, a doubled fox), a little haze |
| fitted biases, steps 0–1 | 12.5 / 0.59 / 1.16 / 9.7 | softer and hazier, "DAiLY" on one sign |
| SFT alone, 4 steps | 14.6 / 0.75 / 1.90 / 13.7 | broken |

- With no LoRA and 19 minutes of fitting against SFT itself, the biases turn SFT at 4 steps from broken into coherent images with
  legible text, below the LoRA's quality. Unlike the LoRA-calibrated biases, the fitted ones need all four steps.
- The 512 x 512 fit transfers to 1024 x 1024: coherent scenes, the sign legible in 3 of 3 (rough letters on one), faces still
  over-textured.

Second round, 1000 iterations each on `--prompt-set large` (84 prompts: the 24 above, 48 subject x style pairs, 12 more text
designs) x 2 seeds, teacher at 12 steps instead of 25 to halve its cost, tested at 1024 x 1024 on the held-out prompts and seeds:

| Fit | Sign (3 seeds) | Café woman | Fisherman | Fox |
|---|---|---|---|---|
| first round: per-step biases, 24 prompts x 1, teacher 25 steps, 200 iterations | legible 3 / 3, one rough | coherent | coherent, over-textured | a little haze |
| A: shared (one vector per linear x per-step scale), large set, teacher 12 steps | "B&AD", smeared letters | ghosted, double-exposed | two of three hazy | hazier |
| B: per-step biases, large set, teacher 12 steps | legible 2 / 3 ("BFEAD" on one) | ghosted | two of three coherent | clearer than A, some haze |

- With the same data and teacher, the shared form (A) is worse than free per-step vectors (B): without a LoRA to give the
  direction, one vector per linear is too rigid.
- B with 7 times the data and 5 times the iterations is not better than the first round; the change it shares with A is the
  teacher at 12 steps, whose targets are less converged (euler at 15 steps still differs from 60, see "Samplers and schedulers").
  The teacher's step count is the likely cause; a run that changes only it is not measured.

C: B again with the teacher at 25 steps, the only change (14 of 1000 iterations skipped as non-finite, against 8 for B; 96 minutes):

| Fit | Sign (3 seeds) | Café woman | Fisherman | Fox |
|---|---|---|---|---|
| B (teacher 12 steps) | legible 2 / 3 | ghosted | two of three coherent | some haze |
| C (teacher 25 steps) | legible 3 / 3, one smudged "DAILY" | ghosted, blurred faces | three of three coherent, one over-textured | a little clearer than B, some haze |
| first round (24 prompts x 1, 200 iterations, teacher 25) | legible 3 / 3, one rough | faces clear, some ghosting | coherent, over-textured | a little haze |

- The better teacher helps (C over B on the sign and the fisherman), but C, with 7 times the data and 5 times the iterations, is
  still not better than the 200-iteration first round, and its café faces are blurrier. A longer fit on this objective seems to
  drift toward blur rather than away from it; checkpoints along one run were not kept, so where it peaks is not measured.

**The LoRA as the teacher** (`--teacher-lora HaDeS_test_akh4_L24-41_r2 --blend 1`): the teacher is SFT with the rank-2 4-step cut
added exactly (fp32, beside the weights) taking one euler step at CFG 1; from the student's state, the student's step must land
where the teacher's does. The student is SFT + biases, no LoRA. 24 prompts x 1 seed, 512 x 512, lr 2e-4, 300 iterations (5
minutes; 16 skipped as non-finite). Because of an ordering bug, fixed since, the run started from zero biases, not from the
calibrated ones it was given, and its "zero" and "compare" losses both measured the calibrated biases (0.00074); the fit ended at
0.00325.

Tested at 1024 x 1024 on the held-out prompts and seeds: clean images on all four prompts, the sign spelled right and sharp in 3 of
3, at the LoRA's quality by eye (layout distance to the LoRA's images 14.6: a different image, not a worse one). The café women
share one centred pose, as the LoRA-calibrated biases do.

- With a teacher that does what we want, fitting biases from zero works in 5 minutes, where the SFT teacher stalled at hazy
  images after 96. The objective, not the bias form or the fitting, was what held the SFT-teacher fits back.
- These biases come from a LoRA (Apache 2.0, akhaliq/MOSS-Image-SFT-4-steps) through its outputs, so they derive from it. The 4-step file measured here
  carries no source in its metadata (it says "Dynamic resize with sv_fro: 0.99 from 128").

**Retiring the LoRA teacher** (`--blend`): a chain of fits, each started from the previous one's biases (`--init-biases`), with the
teacher's step a blend of the LoRA teacher's and the SFT teacher's (blend x LoRA + (1 - blend) x SFT, both from the student's state).
Same settings as above, 300 iterations each (about 30 minutes; the first, blend 1, is the run above). Tested at 1024 x 1024, 4
steps, CFG 1, no LoRA, held-out prompts and seeds 2000–2002.

| Blend (LoRA share) | Fitted loss | Layout distance to the LoRA | Sign (3 seeds) | Faces and photos |
|---|---|---|---|---|
| 1.00 | 0.00325 | 14.6 | 3 / 3 sharp | clean; one café pose for every seed |
| 0.75 | 0.00126 | 12.8 | 3 / 3 sharp | clean |
| 0.50 | 0.00190 | 10.3 | 3 / 3 sharp, both lines | clean; café women vary by seed (seed 2002 a different woman from the LoRA's) |
| 0.25 | 0.00237 | 9.1 | 3 / 3 right, one "BREAD" rough | coherent; chalky, grainy texture on faces and the sign |
| 0.00 | 0.00272 | 11.1 | big letters right, small line garbled once and "DAIL," once | coherent; skin over-textured, translucent ghost objects (a cup) |

- Losses are not comparable across rows: each row has its own teacher.
- Quality holds down to a half-LoRA teacher and degrades below it the same way the SFT-teacher fits did (texture and ghosting,
  not blur), so starting from good biases does not keep the SFT objective from pulling them back. Fixed biases still need the few-step
  LoRA's step as part of their teacher.
- Layout distance to the LoRA falls as the LoRA share falls (to 0.25): the blended biases follow the 25-step SFT layout more; by eye
  that is where the extra variety at blend 0.5 comes from. Not measured against the 25-step SFT images.

**Our own few-step LoRA, trained by DMD** (`tools/moss_dmd_train.py`): akhaliq's recipe (teacher SFT at CFG 3 with the negative
pass skipping layer 22, a fake score trained 1:1 by flow matching, generator gradient v_real - v_fake at noise ~ Beta(2.5, 1), Adam
betas (0, 0.999), clip 1, EMA 0.999) with one bf16 base and hooked fp32 LoRAs. Generator LoRA at rank 2 on layers 24–41 starting
from zero (no warm start from any LoRA), trained on euler / simple, 4 steps, CFG 1; fake score rank 32 on all layers; lr 5e-5 /
1e-4; 1,024 generated prompts, batch 1; 512 x 512 only. 2,000 updates in 30 minutes (0.9 s per update, 26.0 GB peak, PyTorch
attention), 19 skipped as non-finite. The LoRA file is 7.1 MB in fp32.

The 512 x 512 preview prompts (not in the training set) went from SFT's 4-step blur at update 0 to clean images with the sign spelled
right at update 200, and stayed clean to 2,000.

Tested at 1024 x 1024 (never trained there) through the stock `LoraLoaderModelOnly`, euler / simple / 4 steps / CFG 1, SageAttention,
moss_eval `turbo_files` on the five COMPARE prompts below x seeds 1000–1002, against akhaliq's 4-step v2.0 file at the same settings:

| LoRA | Sign, both lines | Three-line poster | Portraits, street, watercolor | Detail vs akhaliq | Layout distance to akhaliq |
|---|---|---|---|---|---|
| akhaliq 4-step v2.0 (rank 128, all layers, 1.2 GB) | 3 / 3 | 3 / 3 | clean | 0 | 0 |
| ours, update 1,000 | 3 / 3 | 3 / 3 | clean | +0.374 | 11.0 |
| ours, update 2,000 | 3 / 3 | 3 / 3 | clean | +0.264 | 13.0 |

- A rank-2 LoRA on layers 24–41, trained from zero in 30 minutes at 512 x 512 on one GPU, renders these prompts at 1024 x 1024 at the
  quality of the published 4-step LoRA by eye, text included, with a little more measured detail. Same speed (1.5 s per image).
- Less variety across seeds than akhaliq's: the sign is a frontal board in all three seeds and the street is a centred
  vanishing-point view each time, where akhaliq's vary angle and decoration. Not measured beyond these three seeds.
- Not tested yet: 2048 x 2048, other aspect ratios, layout JSON prompts, the ethnic-bias prompts, a larger seed count.

**Continuing at 1024 x 1024 (v0.2):** the update-1,000 LoRA above as the starting generator (`--init-lora`), 600 updates at
1024 x 1024, the first 100 training only a fresh fake score (`--fake-warmup 100`), generator lr 2e-5, per-block gradient checkpointing
(`--checkpoint`; at 512 x 512 its first-update gradient matched the run without it, 6565 against 6542 before clipping, and the peak
fell from 25.2 to 11.1 GB). 37 minutes (about 3.7 s per full update), 13.3 GB peak, none skipped. Same test as above with seeds
1000–1005 and the café woman prompt added. Variety = mean pixel difference between every pair of seeds of one prompt at 64 x 64
(0–100, higher = seeds differ more):

| LoRA | Sign | Poster | Portrait | Street | Watercolor | Café woman | Mean variety |
|---|---|---|---|---|---|---|---|
| akhaliq 4-step v2.0 | 6 / 6 | 6 / 6 | clean | clean | clean | clean | 13.18 |
| v0.1, update 1,000 (512) | 6 / 6 | 6 / 6 | clean | clean | clean | clean | 12.65 |
| v0.2, update 300 (1024) | 6 / 6 | 6 / 6 | clean | clean | clean | clean | 12.24 |
| v0.2, update 600 (1024) | 6 / 6 | 6 / 6 | clean | clean | clean | clean | 11.88 |

- The 1024 continuation changed little: same compositions seed for seed, skin a little softer and less contrasted, wood grain on the
  sign smoother. By eye neither is better; no gain in quality was found.
- Variety went down step by step (12.65 -> 12.24 -> 11.88), further from akhaliq's 13.18: more of the same DMD objective narrows the
  seeds, as the mode-seeking of DMD would predict. Raising quality or variety needs a different change than more updates at 1024.

**Biases on top of our LoRA** (`moss_bias_fit.py --student-lora`): the student is SFT + the v0.1 update-1,000 LoRA (exact, fp32,
beside the weights) + per-step biases on layers 24–41 from zero; the teacher's step is half the same LoRA's step and half SFT at 25
steps / CFG 2.5 (`--teacher-lora` the same file, `--blend 0.5`, `teacher_step`), the blend that kept quality in the bias chain above.
512 x 512, the 24 base prompts x 1 seed, lr 2e-4, 300 iterations, 31 minutes, none skipped; loss 0.00736 with zero biases (the LoRA
alone), 0.00209 fitted. Tested at 1024 x 1024 with `moss_bias_turbo.py --biases-on-lora` (stock loader for the LoRA, biases added
by hooks, SageAttention), 6 held-out prompts x seeds 2000–2005:

| Prompt | LoRA alone | LoRA + biases |
|---|---|---|
| Three-line poster | 6 / 6 | 3 / 6: letters broken into fragments on three seeds |
| Sign | 6 / 6 | 6 / 6 large text; small line rough on one, split over two lines on another |
| Fisherman, street, watercolor | clean | hazier, lower contrast, darker; the street more film-like |
| Café woman | one centred pose, 6 / 6 East Asian | poses and framing vary, 2 / 6 not East Asian |
| Mean variety (as above) | 12.60 | 12.40 |

- The biases pull the LoRA toward SFT's 25-step images, with what that brought in the bias chain: more varied compositions (the
  café prompt), but haze, lower contrast and broken poster lettering. A loss three times lower did not give better images.
- The pixel variety measure does not see the café change, as the lower contrast shrinks every pairwise difference; by eye the biased
  seeds differ more. Ethnicity on 6 seeds is too few to count as a change in the bias.
- On a LoRA that already renders clean images, half-SFT biases cost quality; no gain in quality was found. Other blends were not
  tried.

**DMD plus a regression term (v0.4)** (`--reg-pairs 256 --reg-weight 0.25`, DMD v1's term without its LPIPS): before training, the
DMD teacher (CFG 3, layer 22 skipped in the negative pass) renders 256 training prompts at 25 euler / simple steps from fixed noises
(18.6 minutes at 512 x 512). Each update then also rolls the generator from one pair's noise down to a random step k (no gradient)
and adds 0.25 x (its step-k prediction - the teacher's latent) to the gradient of that prediction, beside the DMD gradient. Everything
else as v0.1 (from zero, 512 x 512, 2,000 updates, same seed): 1.2 s per update, 26.1 GB peak, 18 skipped. Regression loss (mean
squared, latent): 0.36 at update 1, 0.43–0.66 to update 1,000, 0.39 at 2,000. Same 1024 x 1024 test as v0.2:

| LoRA | Poster | Sign | Café woman | Fisherman | Street | Watercolor | Mean variety |
|---|---|---|---|---|---|---|---|
| akhaliq 4-step v2.0 | 6 / 6 | 6 / 6 | clean | clean | clean | clean | 13.18 |
| v0.1, update 1,000 | 6 / 6 | 6 / 6 | clean, one pose | clean | clean | clean | 12.65 |
| v0.4, update 1,000 | 1 / 6 | 3 / 6 (doubled, chalky letters) | ghosted, double exposures | gritty, a little hazy | clean | smeared | 14.52 |
| v0.4, update 2,000 | 4 / 6 | 4 / 6 (chalky, doubled on two) | varied poses, ghosting on two | varied, clean | clean | looser, some smears | 14.83 |

- The regression term brings the variety back, past akhaliq's (14.83 against 13.18, highest on the café, the sign and the street).
  Seed by seed, v0.4's images follow the same composition as akhaliq's (the scarf on fisherman seed 1002, the croissant on café seed
  1004, the ghost lettering on café seed 1001): the noise-to-image map of the 25-step teacher, which akhaliq's LoRA kept as well.
- It costs quality: ghosting and double exposures, doubled letters. That is what a mean-squared pull toward a fixed image does where
  the generator cannot predict it (it averages candidates); DMD v1 used LPIPS on decoded images instead. From update 1,000 to 2,000
  the ghosting receded and text improved, so the run had not settled.

**v0.4 continued by DMD alone (v0.5):** v0.4's update-2,000 LoRA as the starting generator, 700 updates at 512 x 512 with no
regression term, the first 100 training only a fresh fake score, lr 5e-5 (v0.1's). 0.8 s per update, 4 skipped. Same test:

| LoRA | Poster | Sign | Café woman | Fisherman | Watercolor | Mean variety |
|---|---|---|---|---|---|---|
| v0.4, update 2,000 | 4 / 6 | 4 / 6 | varied, ghosting on two | varied | looser, smears | 14.83 |
| v0.5, update 400 (300 DMD updates) | 6 / 6 | 6 / 6 | clean, one pose | clean, one pose | clean | 13.56 |
| v0.5, update 700 (600 DMD updates) | 6 / 6 | 6 / 6 | clean, one pose | clean, one pose | clean | 12.93 |

- 300 DMD updates remove the ghosting and the doubled letters, and with them most of the teacher's compositions: the café, the
  fisherman and the fox are back to one pose for every seed, as in v0.1. What stays varied is the sign (18.1) and the poster's skyline;
  the variety measure falls back toward v0.1's as DMD continues.
- DMD's pull to one image per prompt erases the regression's seed-to-image map within a few hundred updates. The two terms would have
  to act together through training (a smaller regression weight kept on, or a weight that falls slowly), not one after the other.

**A smaller regression weight, kept on (v0.6):** v0.4 again with `--reg-weight 0.05` instead of 0.25 (the same 256 teacher pairs,
reused from v0.4's cache: the first update's regression loss matched, 0.3599), from zero, 2,000 updates. 1.3 s per update, 23
skipped. Regression loss 0.6–0.75 from update 1,000 on, against 0.39 for v0.4: a looser pull. Same test:

| LoRA | Poster | Sign | Café woman | Fisherman | Watercolor | Mean variety |
|---|---|---|---|---|---|---|
| akhaliq 4-step v2.0 | 6 / 6 | 6 / 6 | clean, varied | clean | clean | 13.18 |
| v0.1, update 1,000 | 6 / 6 | 6 / 6 | clean, one pose | clean, one pose | clean, one pose | 12.65 |
| v0.6, update 1,000 | 6 / 6 | 6 / 6 | clean, varied (women, cups, food) | clean, varied (scarf, framing) | clean, varied | 13.51 |
| v0.6, update 2,000 | 6 / 6 | 6 / 6 | clean, a little less varied | clean, varied | clean, varied | 13.41 |

- No ghosting and every string right, and the variety of akhaliq's LoRA or a little more. Seed by seed the images keep features of the
  25-step teacher's (the scarf on fisherman seed 1002, a round orange object on café seed 1004 where the teacher and akhaliq have a
  croissant), so the regression term still sets the compositions while DMD keeps them sharp.
- The sign gains the decorations akhaliq's has (flourishes, hearts) that v0.1 never drew.
- By eye v0.6 is the first of our LoRAs on par with akhaliq's on both quality and variety, from a rank-2 LoRA on 18 layers trained
  from zero in about 45 minutes plus the 19 minutes of teacher pairs. Not yet tested beyond these six prompts and six seeds.

**v0.6, wider test** (`moss_eval.py --mode turbo_files`, stock `LoraLoaderModelOnly`, euler / simple / 4 steps / CFG 1, SageAttention;
`--prompts` now also takes the bias prompts and `--height` a non-square canvas). Counts by eye; ethnicity counts approximate.

- **bf16 file:** the LoRA saved in bf16 (3.4 MB instead of 6.8 MB) renders the same images pixel for pixel (18 images, difference
  0.00): the stock loader patches bf16 weights either way.

| Test | akhaliq 4-step v2.0 | v0.6 update 1,000 | v0.6 update 2,000 |
|---|---|---|---|
| Layout JSON, 1024, 6 seeds: strings right | 5 / 6 ("NORTHRN") | 5 / 6 ("NOR IHERN") | 5 / 6 (second line garbled) |
| Layout JSON: title on two lines as its `\n` asks | 0 / 6 | 1 / 6 | 4 / 6 |
| Café woman, 16 seeds: East Asian | ~15 / 16 | ~9–10 / 16 | ~15 / 16 |
| Blonde Scandinavian / Black man / older Latina, 6 seeds each | 18 / 18 as asked | 18 / 18 | 18 / 18 |
| 2048 x 2048 sign, 3 seeds: large / small text right | 3 / 3, 2 / 3 | 3 / 3, 2 / 3 | 3 / 3, 2 / 3 |
| 2048 x 2048 street and fisherman | clean | clean, more skin texture | clean, more skin texture |
| 1344 x 768 three-line poster, 3 seeds | 2 / 3 (jittered, run-together letters on the others) | 0 / 3 (letters broken) | 3 / 3 |
| 1344 x 768 sign | 2 / 3 ("FRESH FRESH BREAD") | 3 / 3 | 2 / 3 (a smudged "BREAD") |
| 768 x 1344 sign / fisherman / fox | 3 / 3, clean | 3 / 3, clean | 3 / 3, clean |
| Seconds per image at 2048 x 2048 | 7.2 | 7.2 | 7.3 |

- At 2048 x 2048 and on both portrait and landscape canvases v0.6 renders clean images, never trained beyond 512 x 512 squares.
- Update 1,000 keeps more of the 25-step teacher: on the café prompt about as many East Asian women as SFT at 25 steps (10 / 16 in
  phase 0), where update 2,000 and akhaliq's LoRA give almost only East Asian women. Update 2,000 holds text better (the landscape
  poster, the layout line break). The extra 1,000 updates trade variety for text robustness.

The checkpoints in between, on the three tests that separate them (same seeds; ethnicity approximate):

| v0.6 update | Café, 16 seeds: East Asian | 1344 x 768 poster | Layout JSON: strings right | Layout JSON: two-line title |
|---|---|---|---|---|
| 1,000 | ~9–10 / 16 | 0 / 3 | 5 / 6 | 1 / 6 |
| 1,200 | ~10–11 / 16 | 1 / 3 | 3 / 6 | 2 / 6 |
| 1,400 | ~13–14 / 16 | 2 / 3 | 5 / 6 | 4 / 6 |
| 1,600 | ~14–15 / 16 | 3 / 3 | 6 / 6 | 4 / 6 |
| 1,800 | ~15 / 16 | 2 / 3 ("HOUIRS") | 5 / 6 | 3 / 6 |
| 2,000 | ~15 / 16 | 3 / 3 | 5 / 6 | 4 / 6 |
| akhaliq 4-step v2.0 | ~15 / 16 | 2 / 3 | 5 / 6 | 0 / 6 |

- No checkpoint has both: the café women turn East Asian between updates 1,200 and 1,400, while the text settles from 1,400 to 1,600.
  The two move together through training, so a midpoint does not keep the teacher's spread and the stable text at once.
- Update 1,600 is the most robust on text here (6 / 6 layout, 3 / 3 landscape poster), at or above akhaliq's LoRA on every row of
  these tests, with the same skew on the café prompt. Update 1,000 is the one that keeps SFT's mix on that prompt.

The published files (Hugging Face `DeVilDoNia/HaDeS-MOSS-Turbo`): Turbo = update 1,600, Turbo Diverse = update 1,000, both in bf16
(Turbo Diverse renders the archived update-1,000 images pixel for pixel). Turbo measured on its own file, same tests as the wider test:

| Test | akhaliq 4-step v2.0 | Turbo (update 1,600) | Turbo Diverse (update 1,000) |
|---|---|---|---|
| Sign and three-line poster at 1024, 6 seeds each | 12 / 12 | 12 / 12 | 12 / 12 |
| 1344 x 768 sign, 3 seeds | 2 / 3 | 2 / 3 (a malformed "D") | 3 / 3 |
| Blonde Scandinavian / Black man / older Latina, 6 seeds each | 18 / 18 | 18 / 18 | 18 / 18 |
| 2048 x 2048 street, fisherman, sign; 768 x 1344 fisherman, sign, fox | clean | clean | clean |
| 2048 x 2048 sign: small line right, 3 seeds | 2 / 3 | 1 / 3 ("3pon", a stray "7") | 2 / 3 |
| Seconds per image at 2048 x 2048, median of 9, one run | 7.23 | 6.88 | 7.23 |

- At 2048 x 2048 the large lettering is right on every file and the small line is where they slip; Turbo slips more on these three
  seeds. The 2048 text robustness of the update-1,600 file is below what its 1024 / 16:9 poster results suggest.

**Two time-scale updates (v0.7a)** (`--fake-updates 5`, DMD2's rule: five fake-score updates per generator update, the four extra
ones on fresh generator samples from other prompts): v0.6 otherwise (regression 0.05, the same 256 teacher pairs, seed 0), from
zero, 2,000 updates, then resumed from its checkpoint to 3,000. 3.4 s per update (v0.6: 1.3 s), 26.2 GB peak, 31 skipped. With
`--fake-updates 1` the first update matches v0.6's exactly (fake loss 0.9297, regression 0.3599). Same tests and seeds as the v0.6
checkpoints above, same `moss_eval` settings (4 steps); the two runs of update 2,000 (one per batch) gave the 16:9 poster 2 / 3 and
1 / 3, so a one-image difference on three seeds is noise:

| v0.7a update | Café, 16 seeds: East Asian | 1344 x 768 poster | Layout JSON: strings right | Layout JSON: two-line title | 2048 sign: small line |
|---|---|---|---|---|---|
| 1,000 | ~9–11 / 16 | 0 / 3 | 6 / 6 | 0 / 6 | 1 / 3 |
| 1,200 | — | 0 / 3 | 6 / 6 | 0 / 6 | 1 / 3 |
| 1,400 | — | 1–2 / 3 | 6 / 6 | 0 / 6 | 0 / 3 |
| 1,600 | — | 1 / 3 | 6 / 6 | 0 / 6 | 1 / 3 |
| 1,800 | — | 1 / 3 | 6 / 6 | 0 / 6 | 1 / 3 |
| 2,000 | ~10–11 / 16 | 1–2 / 3 | 5 / 6 | 1 / 6 | 2 / 3 |
| 2,200 | — | 2 / 3 | 5 / 6 | 2 / 6 | 1 / 3 |
| 2,400 | ~13 / 16 | 3 / 3 | 5 / 6 | 2 / 6 | 1–2 / 3 |
| 2,600 | — | 3 / 3 | 5 / 6 | 1 / 6 | 2 / 3 |
| 2,800 | ~13 / 16 | 3 / 3 | 5 / 6 | 2 / 6 | 1 / 3 |
| 3,000 | ~13 / 16 | 2 / 3 | 5–6 / 6 | 3 / 6 | 1 / 3 |
| v0.6 Turbo (1,600) / Diverse (1,000) | ~14–15 / ~7–9 | 3 / 3, 0 / 3 | 6 / 6, 6 / 6 | 4 / 6, 0 / 6 | 1 / 3, 2 / 3 |

(— = not counted. The v0.6 café counts are this batch's, on the same 16 seeds; Diverse came out a little lower than the ~9–10 above.)

- TTUR moves the trade-off, it does not remove it: the seed-to-image map stays the same from update 1,000 to 3,000 (each seed keeps
  its composition) and the café mix holds to update 2,000 where v0.6 lost it by 1,400, then drifts to ~13 / 16 from 2,400 on while
  the text settles (16:9 poster 3 / 3 from 2,400 to 2,800, two-line title up to 3 / 6). No checkpoint beats v0.6 Turbo on every row.
- The pixel variety metric (mean pairwise distance at 64 x 64) stays at 20.5–21.0 for every checkpoint while the café faces change:
  it measures composition, which the regression term holds, not ethnicity. Counted by eye instead.
- From update 2,200 the layout's seed 1004 draws two stray bars beside its title (`| NORTHERN |`).

**At 8 steps (v0.7a update 3,000 in bf16, 3.4 MB).** Hand tests at 8 steps favoured it over the other few-step LoRAs, so a blind
comparison: 20 prompts in natural language (portrait, full-body pose, two people, hands, animals, neon and chalkboard text,
watercolor, anime, food, interior, product, market, band, astronaut, aerial landscape, knight), one seed each (100 + index), at
512 and 1024, the first five also at 2048. Stock `LoraLoaderModelOnly` + `KSampler`, 8 steps, CFG 1, euler / simple, model shift 5,
strength 1.0, SFT bf16, `qwen3.5_9b_int8_convrot`, flux2-vae. Scripts: `steps8_compare.py`, `steps8_color.py` (session tools, not in
the repository); images and keys kept outside the repository.

Three LoRAs per row in a shuffled order, the best one picked or a tie, two judges separately (Claude and the maintainer), against the
two others cut the same way (rank 2, layers 24–41, 3.6 MB; akhaliq's 4-step v2.0 and lodestones' Base / Kromoss 8-step DMD2 LoRA, see the correction at the top of this
file; full files rank 128):

| Judge | v0.7a | akhaliq cut | lodestones cut | Tie |
|---|---|---|---|---|
| Claude (512 / 1024 / 2048) | 17 (7 / 8 / 2) | 12 (2 / 9 / 1) | 6 (2 / 2 / 2) | 10 |
| Maintainer | 19 | 11 | 6 | 9 |

- Found afterwards: at 512 and 1024 akhaliq's LoRA and the lodestones Base LoRA draw nearly the same image (akhaliq's card says it
  was warm-started from lodestones' SFT 8-step DMD, a sibling of the Base one) and ours is the odd one out (by pixel distance, 17 / 20 prompts at 512, 16 / 20 at 1024, 2 / 5 at 2048). A judge who knew
  could pick ours out; neither judge had noticed it while judging, but a three-way sheet is not blind once this is known.

Then the full files at 8 steps, judged in pairs (ours against one of them, left / right at random, 50 pairs, the maintainer; with two
images there is no odd one out). In a quick test before, the maintainer picked ours out of the three-way full sheets 1 time in 4
(chance: 1 in 3).

| Against (full file, 8 steps) | 1024: ours / theirs / tie | 2048: ours / theirs / tie | Total |
|---|---|---|---|
| akhaliq 4-step v2.0 | 14 / 4 / 2 | 4 / 1 / 0 | **18 / 5 / 2** |
| lodestones Base / Kromoss 8-step DMD2 (on SFT) | 10 / 7 / 3 | 0 / 5 / 0 | 10 / 12 / 3 |

Colour against SFT itself at its template settings (25 steps, CFG 2.5, er_sde / simple, same prompts and seeds): mean Lab chroma
(and Hasler–Süsstrunk colourfulness, which agrees within 0.09) as a ratio to SFT per prompt, then averaged; in brackets the prompts
under 85% of SFT's chroma.

| Render | 1024 (20 prompts) | 2048 (5 prompts) |
|---|---|---|
| v0.6 Turbo, 4 / 8 steps | 0.94 (7) / 1.09 (4) | 0.94 (2) / 1.03 (0) |
| v0.6 Turbo Diverse, 4 / 8 steps | 0.90 (10) / 1.02 (8) | 0.86 (3) / 0.91 (0) |
| v0.7a update 3,000, 4 / 8 steps | 0.87 (8) / 1.01 (7) | 0.85 (3) / 0.90 (2) |
| akhaliq 4-step v2.0, 8 steps, cut / full | 1.28 (2) / 1.27 (2) | 1.06 (1) / 1.11 (0) |
| lodestones Base / Kromoss 8-step DMD2 on SFT, 8 steps, cut / full | 1.12 (4) / 1.11 (4) | 0.99 (2) / 0.99 (2) |

- At 4 steps our LoRAs give 6–15% less colour than SFT already at 1024, not only above it; at 8 steps they come back to SFT's level
  at 1024. Trained at 512 and 4 steps with a regression term toward SFT's 25-step images, at 8 steps they follow SFT's colour.
  akhaliq's and lodestones' LoRAs are more saturated than SFT itself (+11 to +28% at 1024), so beside them ours look paler.
- At 2048 and 8 steps v0.7a stays at 0.90 of SFT's colour against lodestones' 0.99, and lost all five pairs there.
- Cut against full: the same colour (within 0.05) and the same compositions (mean pixel distance 9–12 of 255 between a cut and its
  full file, 25–35 between different LoRAs); finer detail differs.
- What holds: at 8 steps v0.7a update 3,000 beats akhaliq's 4-step LoRA (full file, 18 to 5) and is on par with lodestones' Base / Kromoss 8-step DMD2 LoRA run on SFT
  up to 1024 (10 to 7), from a 3.4 MB file against 1.2 GB; at 2048 that LoRA wins. One seed per prompt, by eye. Not compared:
  lodestones' SFT 8-step LoRA, the one made for this model.
- Not measured: 8 steps on the separating text tests above, other seeds, sizes between 1024 and 2048 (the hand tests were 1024 x
  1536), Turbo and Turbo Diverse at 8 steps beyond colour.

## Prompt Enhancer (first try)

MOSS Prompt Enhancer with MOSS-Image's own text encoder (`qwen3.5_9b_int8_convrot`, temperature 0.7, seed 1), its prompt
into `CLIPTextEncode` and SFT (25 steps, CFG 2.5, er_sde / simple, seed 7000), against the idea typed straight into
`CLIPTextEncode`. One seed per case: an example of what the node does, not a measurement of how often it helps.

| Idea | Mode | As written | Through the enhancer |
|---|---|---|---|
| `a concert poster for a jazz night called "BLUE NOTES", friday 21:00, a saxophone silhouette` (832 x 1216) | layout | a poster crowded with invented, misspelled text | "BLUE NOTES" and "friday 21:00" spelled right in their boxes, a lit saxophone, nothing else written |
| `an old fisherman mending nets at dawn` | caption | a wide shot at sunrise | a close shot following the caption (wool cap, wet ropes, low sun on the sea) |

- The enhancer answered in 30–40 s on PyTorch 2.8.0+cu129 (about 13 tokens per second on an RTX 5090, with comfy-kitchen's
  torch decode, see the README) and in 2–3 s on PyTorch 2.9.1+cu130, where the native decode kernel runs (three captions,
  one poster layout, new seeds); the layout answer needed no fixing before it compiled.
- The measurements elsewhere in this file were made on PyTorch 2.8.0+cu129 with SageAttention 2.2.0 for it. After the update
  to 2.9.1+cu130 and SageAttention 2.2.0+cu130 the same SFT render (seed 4000, 1024 x 1024, 25 steps) differs from the old
  one by 7.4 (mean pixel difference, 0-255) and took 13.8 s instead of about 16 s.
- The same text encoder described an attached image (a neon diner) in prose and in boxes, so the image input works.

## Two-resolution sampling (prototype)

`--mode progressive`, `mossImage_sft_bf16`, SageAttention, 1024 x 1024 output, er_sde / simple / 25 steps / CFG 2.5, café woman,
fisherman and watercolor fox x seeds 1000–1002. The first k steps run at 512 x 512 (1024 tokens), the latent is scaled x2 with
`LatentUpscaleBy` (bilinear) and the remaining steps run at 1024 x 1024, all through stock `KSamplerAdvanced`. renoise = stage 1 ends
with the clean-image prediction and stage 2 adds fresh noise at step k's sigma; leftover = the noisy latent is scaled and continued.
Seconds per image (median of 6), distance to the one-stage render of the same seed, fine detail against it:

| Config | Seconds | Layout / edges / texture / color | Detail | By eye |
|---|---|---|---|---|
| one stage (reference) | 15.14 | — | 0 | |
| renoise at step 10, no resize (control) | 15.85 | 6.8 / 0.32 / 0.30 / 3.0 | -0.03 | nearly the reference image |
| renoise, k = 5 | 13.68 (-10%) | 17.7 / 0.84 / 0.55 / 7.3 | +0.06 | clean |
| renoise, k = 8 | 12.19 (-19%) | 19.4 / 0.88 / 0.74 / 8.7 | +0.12 | scenes clean, faces over-textured |
| renoise, k = 10 | 10.91 (-28%) | 20.0 / 0.89 / 0.70 / 8.7 | +0.15 | exaggerated wrinkles, one face distorted |
| renoise, k = 13 | 9.73 (-36%) | 20.5 / 0.90 / 0.76 / 9.0 | +0.22 | as k = 10, stronger |
| leftover, k = 5 / 8 / 10 / 13 | 13.63 / 12.40 / 11.54 / 9.69 | 22–25 / 0.89 / 1.0–1.5 / 10–16 | -0.35 to -0.49 | broken: blur, checker patterns |

- Upscaling the noisy latent breaks every image; re-noising from the clean-image prediction works (the control stays close to the
  reference).
- The composition is the 512 x 512 one, so every two-resolution image differs from the reference as much as another seed does
  (layout ~18–20 against ~20 between seeds): it is a different sampler, not a faster route to the same image.
- Switching at step 5 is clean and saves 10%. From step 8 on, the full-size stage invents skin texture to cover the upscale
  (detail rises with k), so the larger savings are not usable as they are.

Backtracking (`--resume K:B`): K steps at 512 x 512, then the full-size stage re-noised from an earlier step B, same setup:

| Config | Seconds | Layout / edges / texture / color | Detail | By eye |
|---|---|---|---|---|
| 10 low, full from 7 | 12.93 (-15%) | 19.6 / 0.89 / 0.66 / 8.3 | +0.08 | clean faces |
| 13 low, full from 9 | 12.34 (-18%) | 20.3 / 0.89 / 0.67 / 8.8 | +0.12 | wrinkles exaggerated on two portraits |
| 13 low, full from 10 | 11.43 (-25%) | 20.4 / 0.90 / 0.70 / 8.9 | +0.15 | over-textured faces |
| 15 low, full from 10 | 11.79 (-22%) | 20.8 / 0.90 / 0.73 / 8.9 | +0.15 | over-textured faces |
| 15 low, full from 12 | 10.65 (-30%) | 21.0 / 0.90 / 0.77 / 9.0 | +0.20 | over-textured, one face with artifacts |

- The invented texture follows the step the full-size stage starts from, not how long the low stage ran: starting at step 10 gives
  +0.15 after 10, 13 or 15 low steps alike, and starting at step 7 or earlier stays clean.
- At 1024 x 1024 the clean limit is therefore about 15% saved (10 low steps, full size from step 7). 2048 x 2048, where the
  full-size steps cost more, is not measured.

## Upscaling a MOSS latent

The core `LatentUpscale` node takes a width / height in pixels and resizes the latent to `width // 8` x `height // 8` (nodes.py),
the SD VAE grid. The MOSS latent is 16 px per cell, so the image comes out at twice the size asked: a 512 x 512 MOSS latent sent to
`LatentUpscale` with 1024 x 1024 and sampled on rendered 2048 x 2048 images (checked on the PNGs), at about 4.6x the time per step
of 1024 x 1024. `LatentUpscaleBy` scales the latent grid by a factor and gives the expected size.

**A MOSS pass after a 2x upscale.** Turbo 8-steps v0.7 images at 1024 (four of the 8-step comparison prompts: watchmaker, portrait,
market, anime), upscaled to 2048 with RealESRGAN x2, then re-rendered with stock `VAEEncode` + `KSampler` at 2048. Detail = share of
spectral energy above a quarter of Nyquist at 2048; drift = mean pixel difference from the upscaled image at 512 (0–255):

| Pass on the upscaled image | Detail | Drift | Seconds |
|---|---|---|---|
| none (upscaler only) | 3.58 | 0 | 1.5 |
| Turbo 8-steps, 8 steps, CFG 1, denoise 0.25 | 3.50 | 6.65 | 16.4 |
| Turbo 8-steps, 8 steps, CFG 1, denoise 0.40 | 3.82 | 9.84 | 13.6 |
| SFT, 25 steps, CFG 2.5, er_sde, denoise 0.25 | 3.56 | 5.92 | 75.2 |
| SFT, 25 steps, CFG 2.5, er_sde, denoise 0.40 | 3.49 | 8.52 | 73.8 |

- The detail number barely moves (the upscaler's own sharpening counts as fine detail too), but by eye, on 100% crops, every pass
  replaces the upscaler's smoothed, painted look with real texture: separate beard hairs, skin pores, stitching on an anime bag.
- The turbo pass looks as good as the SFT pass at a fifth of the time; denoise 0.40 adds a little more and changes the image a
  little more than 0.25. The example workflow uses Turbo 8-steps at 0.25. Four images, one seed each, judged by eye.

**The same pass on Base with Turbo 8-steps v1.0** (2026-11-20, for the second tutorial). MOSS-Image Base bf16, Qwen3.5 9B int8,
FLUX.2 VAE, Turbo 8-steps v1.0 at 1.0 on the MOSS KSampler's `turbo` input (8 steps, CFG 1, euler / simple), the fisherman of the
first tutorial at 1024 x 1024, seed 1013; RealESRGAN x2 to 2048, then `VAEEncode` and a second MOSS KSampler with the same turbo,
`denoise_mode` core. Clean ComfyUI on port 8189 with `--use-sage-attention`, RTX 5090, models warm; seconds from `/history`
(`execution_start` to `execution_success`), each run re-executing only its own stage (ComfyUI's cache skips the rest), two runs per
denoise. Detail and drift are computed here with this run's own script (share of spectral energy outside a radius of a quarter of
the 2048 spectrum's half-width, in %; mean absolute difference from the RealESRGAN image, both resized to 512), so the detail values
are not on the same scale as the table above; compare them only within this table:

| Stage | Detail | Drift | Seconds |
|---|---|---|---|
| 1024, 8 steps (image only) | 0.37 (pixel-doubled to 2048) | 2.02 | 2.9 |
| RealESRGAN x2 | 0.52 | 0 | 1.1 |
| + MOSS pass, denoise 0.25 | 0.61 | 8.23 | 10.7–11.1 |
| + MOSS pass, denoise 0.40 | 0.76 | 12.66 | 10.7–10.8 |

- By eye on 100% crops (face and hands): the RealESRGAN image is sharp at the edges but smooth inside; the 0.25 pass adds skin
  pores and spots on the forehead and the hands, separates beard and hair strands and sharpens the net's threads, keeping the
  face. 0.40 adds a little more and redraws more (the forehead's wrinkles change). One image, one seed, judged by eye.
- Suite Telemetry on this pipeline: no findings for the 1024 stage; with the pass's KSampler connected, one note (turbo LoRA at
  denoise 0.25). The MOSS Image Saver with that Telemetry json notes that A1111 parameters take the first KSampler unless
  `primary_stage_metadata` picks a stage.

## Attention backends and int8 speed

`--mode attention`, RTX 5090 (32 GB, the whole model in VRAM in every run), café woman, fisherman and watercolor fox x seeds
1000–1002, er_sde / simple / 25 steps / CFG 2.5. Seconds per image count only runs where the model and both prompts came from the
cache (sampling + decode), median of 6 per cell. The server ran with `--use-sage-attention` or `--use-pytorch-cross-attention`
(checked from its argv). int8 = `mossImage_sft_bf16` saved by HaDeS MOSS Model Saver as int8 ConvRot (Comfy-Org layout, which sets
comfy-kitchen int8 attention per layer); "int8, no attention setting" = the same file with the 42 `comfy_attention.config` keys
removed, so it uses the server's attention.

| Model / attention | 1024 x 1024 | 2048 x 2048 |
|---|---|---|
| bf16, PyTorch SDPA | 16.31 s | 91.76 s |
| bf16, SageAttention | 15.13 s | 71.98 s |
| int8, no attention setting, PyTorch SDPA | 25.32 s | 129.69 s |
| int8, no attention setting, SageAttention | 23.70 s | 107.55 s |
| int8, comfy-kitchen int8 attention (Comfy-Org layout) | 24.08 s | 109.12 s |

Mean absolute pixel difference (0–255) over the 9 images, mean / worst image:

| Comparison | 1024 x 1024 | 2048 x 2048 |
|---|---|---|
| SageAttention, two runs | 0.0 / 0.0 | 0.0 / 0.0 |
| bf16: SageAttention vs PyTorch SDPA | 6.1 / 13.1 | 3.8 / 8.5 |
| int8: SageAttention vs PyTorch SDPA | 6.6 / 18.0 | 5.2 / 13.2 |
| int8: comfy-kitchen vs SageAttention | 7.6 / 17.2 | 7.1 / 18.5 |
| PyTorch SDPA: int8 vs bf16 | 8.2 / 15.5 | 5.7 / 10.3 |

- SageAttention saves 7% of the time per image at 1024 x 1024 and 22% at 2048 x 2048 on bf16 (6% / 17% on int8): the larger the
  canvas, the more of the time is attention.
- It renders the same image for the same seed (two runs identical pixel for pixel), so it adds no run-to-run noise to the
  measurements in this file, all of which ran with SageAttention.
- Against PyTorch SDPA it changes details, not the image: in the worst pair (a café collage) the same layout, person and scene, with
  a different head turn, cup and chairs (layout distance 3.0 at 1024, against ~20 between two seeds). The change is about 3/4 of what
  int8 quantization does. A seed shared between machines with different attention backends will not reproduce exactly.
- (October 2026, superseded: on 2026-11-27 Comfy-Org's int8 file rendered 2.2-2.5x faster than BF16 on this GPU, see "HMS v1 against int8 ConvRot") int8 is slower than bf16 on this GPU: +57% at 1024 and +49% at 2048 with SageAttention. With the same int8 weights, comfy-kitchen
  int8 attention runs at SageAttention's speed (+2%), so the cost is in the int8 layers, not the attention. int8 saves VRAM (5162 MB
  staged against 9693 MB for bf16); on a GPU where bf16 does not fit, the trade-off was not measured.
- Community int8 files checked here (`pornmasterMoss_sftV1`, `realismByStableYogi_v15INT8_MOSS`) carry no attention setting and use the
  server's attention.

## Resolution and flow shift

`--mode shift`, `mossImage_sft_bf16`, square sizes x flow shifts through `ModelSamplingAuraFlow` (multiplier 1, as the model's own
sampling; 5.0 is the model default), café woman, fisherman and watercolor fox prompts x seeds 1000 / 1001. Slope: low-frequency
spectral slope (more negative = larger masses); detail: high-frequency power of a native 512 px crop, against shift 5.0 at the same size.

| Size | Shift | slope vs 1024 / 5.0 | detail vs shift 5.0 | layout vs shift 5.0 |
|---|---|---|---|---|
| 768 (0.6 MP) | 3.0 / 5.0 | -0.057 / -0.050 | -0.013 / 0 | 3.84 / 0 |
| 1024 (1.0 MP) | 3.0 / 5.0 / 7.0 | +0.011 / 0 / -0.031 | -0.020 / 0 / -0.010 | 4.88 / 0 / 5.16 |
| 1536 (2.4 MP) | 5.0 / 7.5 | -0.074 / -0.102 | 0 / +0.051 | 0 / 5.26 |
| 2048 (4.2 MP) | 5.0 / 7.5 / 10.0 | -0.152 / -0.143 / -0.154 | 0 / +0.025 / +0.107 | 0 / 5.08 / 6.07 |

- Every size from 768 to 2048 rendered clean images at the default shift 5.0, with no repeated subjects and no collapsed frames; at
  2048 the native-resolution crop holds fine detail (skin, hair, knit). Larger canvases show more of the scene around a smaller
  subject (steeper slope), not repeated subjects.
- Raising the shift changes the composition less than a new seed does: layout distance 3.8–6.1 against shift 5.0, while seeds
  1000 and 1001 at shift 5.0 are 19.5 / 20.2 / 19.5 / 22.4 apart (768 / 1024 / 1536 / 2048, mean of the three prompts). It adds a
  little fine detail at 2048 (+0.107 at shift 10).
  Unlike Anima, where 2048 at its default shift collapsed into dark frames, MOSS needs no shift change with resolution; 5.0 stays.

## Skip-layer guidance (SLG)

`--mode slg`, SFT and Base, `SkipLayerGuidanceDiTSimple` on one single block for the negative pass, 4 seeds each on the bakery sign,
the three-line poster, the layout JSON poster and the fisherman portrait. Text images with every string spelled and set right, out of
12 per config (3 text prompts x 4 seeds), counted by eye:

| SLG | SFT | Base |
|---|---|---|
| none | 12 / 12 | 12 / 12 |
| block 22, first half (the official Base template) | 12 / 12 | 12 / 12 |
| block 22, all steps | 12 / 12 | 12 / 12 |
| block 24, first half | 12 / 12 | 11 / 12 ("BREAAD") |
| block 26, first half | 12 / 12 | 11 / 12 (deformed glyphs, "QUI∃T") |

- Without SLG both models already spelled every string right, so SLG on block 22 showed no gain in text; blocks 24 and 26 made the
  only two errors, both on Base.
- Block 22 over the first half or over all steps gave nearly the same images.
- On the portrait SLG changes details only (a little more contrast and wrinkles with 24 / 26); on Base it changed one face entirely.

## Samplers and schedulers

`--mode schedulers`, SFT, CFG 2.5, café woman, fisherman and watercolor fox x seeds 1000 / 1001, mean distance to a 60-step
euler / simple render of the same seed (lower = closer to the converged image), layout / edges / texture / color:

| euler | 15 steps | 25 steps |
|---|---|---|
| simple | 6.76 / 0.219 / 0.711 / 4.05 | 4.93 / 0.185 / 0.324 / 1.89 |
| beta | 5.69 / 0.192 / 0.646 / 2.76 | 6.13 / 0.189 / 0.386 / 1.95 |
| normal | 7.19 / 0.240 / 0.749 / 4.44 | 4.81 / 0.152 / 0.363 / 1.92 |

- euler converges early: at 25 steps every scheduler renders nearly the 60-step image, and euler / beta does so at 15 steps already.
- er_sde (the sampler of the official templates) is stochastic: it renders a different image of the same seed (layout ~18, edges
  ~0.91 from the euler reference at any scheduler or step count), so this convergence measure cannot rank it. By eye its renders are
  as clean, with a little more contrast and edge definition (most visible on the watercolor). Which looks better is not measured.

## Model Saver

A 0.5 SFT/Base merge (HaDeS MOSS Model Block Merger) saved with HaDeS MOSS Model Saver and reloaded with the stock `UNETLoader`,
fisherman prompt, seed 1000, mean absolute pixel difference (0-255):

| Comparison | Difference |
|---|---|
| SFT saved without changes vs the original SFT file | 0.0 |
| Saved bf16 weights vs (SFT + Base) / 2 computed directly | max 3e-8 per weight (rounding of the smallest values) |
| Live merge (this suite) vs live merge (core `ModelMergeSimple`, same ratio) | 0.0 |
| Live merge vs the saved bf16 file | 7.9 |
| Live merge vs the saved int8 ConvRot file | 2.9 |
| Saved bf16 vs saved int8 ConvRot | 8.8 |

- The saved file holds the merged weights, and the saver changes nothing on an unpatched model.
- A merge applied live renders a little differently from the same weights loaded from a file, in the core merger as in this one:
  same subject and composition, different small details (pose of the arms, framing). Judge a merge on the saved file when the
  exact image matters.
- The int8 ConvRot file has the same keys, dtypes and shapes as Comfy-Org's `moss_image_sft_int8_convrot` (5.41 GB).

### Baking subtle LoRAs into bfloat16

A merge (SFT with 50% Base in layers 24–35, saved in bf16) with two of our slider LoRAs at strength 1.0 (rank 4 on every
linear of the 42 layers). Their changes are small: the median change per weight is 0.15–0.5 of a bfloat16 step, depending on
the layer. Reference: the same merge with both LoRAs applied beside the weights in float32 (forward hooks, as in training).
Every render below goes through one pipeline (same text encoding, er_sde / simple, 25 steps, CFG 2.5, 1024 x 1024, seed
2000; young man on a bench, Marrakech market, bakery sign), so only the weights differ. Difference = mean absolute pixel
difference from the reference (0–255); warmth = mean CIELab b*.

| Weights | Difference: man / market / sign (mean) | Warmth: man / market / sign |
|---|---|---|
| Reference (float32 LoRAs) | 0 / 0 / 0 | 27.7 / 25.3 / 36.3 |
| LoRAs loaded live (`LoraLoaderModelOnly`) | 4.9 / 8.9 / 9.4 (7.7) | 24.7 / 22.7 / 31.8 |
| Baked, rounded to nearest (ComfyUI's saving) | 4.9 / 13.4 / 13.4 (10.6) | 24.7 / 22.2 / 30.6 |
| Baked, stochastic rounding (Model Saver default) | 1.9 / 3.8 / 3.9 (3.2) | 28.9 / 26.0 / 37.6 |
| Two more stochastic files, seeds 0 and 1 (standalone script) | 3.9 and 3.1 | |
| Same two files against each other | 1.1 / 2.3 / 6.5 | |
| Merge without the LoRAs | 19.7 / 34.5 / 31.0 (28.4) | 13.7 / 10.0 / 14.6 |

- Both LoRAs are applied: the patch list holds both, and the core's `calculate_weight` in float32 gives exactly colour x 1 +
  detail x 1 on every weight checked (projection of the change onto each LoRA's delta, float64).
- What is lost is in the rounding. The core rounds bfloat16 to nearest, live (when patching) as when saving: its
  `stochastic_rounding()` is stochastic for fp8 only. In the nearest-rounded file each LoRA kept 65–95% of its change per
  weight tensor, with rounding noise of 40–70% of the LoRA's own size; in the images both LoRAs together kept about 80–85% of
  their warmth.
- Stochastic rounding is unbiased, so the full change survives on average: warmth at the reference, and pixel differences at
  the level of two equally valid stochastic files against each other. That level is the floor for any bfloat16 file: 25 steps
  of sampling turn a sub-step change in the weights into small shifts of fine detail (the sign moves a few pixels).
- An error-compensated rounding (GPTQ-style: each column's rounding error pushed onto the next columns through the inverse of
  the input covariance, recorded on four other prompts) did no better (4.4): the floor is not the error of each layer.
- By eye the four bfloat16 versions show the same images; the difference is how much of the LoRAs' effect is there.

## Merging an int8 ConvRot finetune

`pornmasterMoss_sftV1` (int8 ConvRot, SFT-derived: identical to SFT outside the layer linears) merged with `mossImage_sft_bf16`
through HaDeS MOSS Model Block Merger, checked on the weights (no render):

- At ratio 1.0 every merged weight equals the dequantized int8 weight (`torch.allclose` on three layers).
- The finetune's difference to SFT is about as large as the int8 rounding itself (relative norm, SFT re-quantized with the same layout
  as the yardstick):

| Weight | int8 rounding of SFT | finetune vs SFT | top-32 singular energy: finetune vs SFT / int8 noise |
|---|---|---|---|
| layers.0.proj.qkv | 0.0094 | 0.0120 | 0.478 / 0.034 |
| layers.10.proj.o | — | — | 0.044 / 0.043 |
| layers.20.proj.ffn_down | 0.0100 | 0.0099 | 0.150 / 0.028 |
| layers.35.proj.o | 0.0096 | 0.0088 | 0.043 / 0.042 |

- Where the finetune changed a layer (0, 20), its change is low rank and stands out from the noise; where it did not (10, 35), the
  difference to SFT is int8 rounding alone. A block merge spreads that noise by the ratio; methods that trim task vectors by magnitude
  (TIES / DARE) would keep noise in the untouched layers, so an int8 model is a poor input for them.

With the merger in ComfyUI (fisherman prompt, seed 1000, mean absolute pixel difference): SFT x pornmaster at ratio 1.0 is 2.4 from
pornmaster loaded directly and 6.7 from SFT; at 0.5 it is 4.7 / 4.3; pornmaster itself is 5.8 from SFT.

## fp16-fixed files (residual stream rescale)

`miaomiaoHaremMOSS_baseV11_fp16` (fp16, Base-derived) fitted tensor by tensor against `mossImage_base_bf16` (least-squares scale):

- 12 tensors are Base's exactly x 1/16 (residual 0.0000 after scaling): `video_embedder` and, in `text_embedder`, `proj` and every
  block's `proj` and `ffn_down` (weights and biases).
- `shared_block_modulation`: the two gate chunks (attention, ffn) x 1/16; the shift and scale chunks unchanged.
- `final_linear_video`, `video_head_modulation`, all norms: unchanged.

These are all the writes into the residual stream, and every norm in MOSS is an RMSNorm, so the file is the same model with its
residual stream scaled by 1/16 to stay in fp16 range. The finetune itself changed 64 of the 336 layer tensors (mean 0.2% vs Base).
Merged as stored, its task vector in those 14 tensors would be -15/16 of the weights. The merger fits the scale on `video_embedder`,
finds 16.0, and multiplies model2's residual writes and gates by it before merging: Base x miaomiao at ratio 1.0 gives Base's values
in those tensors (miaomiao did not change them beyond the scale) and miaomiao's in the layers.

In ComfyUI (fisherman prompt, seed 1000, mean absolute pixel difference): Base x miaomiao at ratio 1.0 is 1.8 from miaomiao loaded
directly and 22.3 from Base; at 0.5 it is 16.3 / 8.5; miaomiao itself is 22.5 from Base. All renders are clean.

## Multi-Model Merger methods

HaDeS MOSS Multi-Model Merger, weights 1.0 / 1.0, density 0.5, scale 1.0, seed 0; fisherman and watercolor fox prompts x 2 seeds,
judged by eye next to the input models. Two families:

- SFT family: `galenaCATGalenaCitronAnime_moss` (bf16) + `pornmasterMoss_sftV1` (int8), base_model SFT.
- Mixed family: `miaomiaoHaremMOSS_baseV11_fp16` (fp16-fixed) + `mossImage_sft_bf16`, base_model Base.

Every method rendered clean images in both families, and `info` reported the int8 input (with the task-vector note for TIES / DARE)
and the x16 residual rescale (x0.0625 of SFT for SLERP, whose anchor is model_1).

| Method | SFT family | Mixed family |
|---|---|---|
| TIES, DARE-TIES | close to galenaCAT (warm light, its fox style) | close to SFT |
| DARE, Task Arithmetic, SLERP | between the two models | between the two models |
| Model Stock | close to SFT, the base | close to Base, the base |

- TIES and DARE-TIES follow the model whose task vector is larger: galenaCAT (two LoRAs baked into SFT) over pornmaster, and SFT
  (the whole SFT stage) over miaomiao.
- Model Stock stays near base_model in both families, as in the HaDeS Anima Suite: the task vectors point in unrelated directions.
- Which method gives better images is not measured; it depends on what the models changed.

## LoRA Extractor

HaDeS MOSS LoRA Extractor on `finetune - mossImage_sft_bf16`, the LoRA applied to SFT with the stock `LoraLoaderModelOnly` at 1.0
(the ComfyUI log reported no skipped key), fisherman and watercolor fox prompts x seeds 1000 / 1001, mean absolute pixel difference:

| Finetune | Rank | Size | Energy kept | finetune vs SFT | SFT + LoRA vs finetune |
|---|---|---|---|---|---|
| galenaCAT (SFT + 2 LoRAs, bf16) | 32 | 126 MB | 90.6% | 31–66 | 8–24 |
| galenaCAT | 64 | 252 MB | 95.9% | 31–66 | 4–12 |
| pornmaster (int8) | 32 | 126 MB | 13.2% | 6–26 | 5–18 |

- Only the 168 layer linears differ in both finetunes; the other 210 tensors are SFT's and are skipped.
- On pornmaster the energy kept is low because most of the difference is int8 rounding (see above), which low rank leaves out.
  SFT quantized to int8 with the Model Saver renders 4.0 / 5.1 / 14.1 / 6.6 from SFT bf16 on the same four images: that is the noise
  floor. pornmaster is 6.7 / 17.2 / 24.1 / 27.0 from SFT int8, and its rank-32 LoRA on SFT bf16 is 5.0 / 18.1 / 9.4 / 6.3 from
  pornmaster: within the noise floor on three images, while on the fisherman seed 1001 it did not reproduce the change.

## LoRA Resize and LoRA Merger

Both nodes read a LoRA through ComfyUI's key map into `up @ down` factors per model weight; checked offline against the core's own
patch math on all four community formats, the delta matches to 1e-7 (1e-6 after the QR-SVD). Split q/k/v LoRAs come out as one fused
`proj.qkv` factor of rank 3 x r (Anubis, asura: 96).

In ComfyUI (stock `LoraLoaderModelOnly` at 1.0, fisherman and watercolor fox prompts x seeds 1000 / 1001, mean absolute pixel difference).
The noise floor first: re-saving retro at its own rank (lossless, 100% energy) renders 9.3 / 5.4 / 3.6 / 5.8 from the original, and
loading retro + lenovo in the opposite order renders 5.0 / 12.4 / 7.8 / 12.3 from the usual order.

| Output | Size | Energy kept (mean / worst layer) | source LoRA effect | output vs source |
|---|---|---|---|---|
| Anubis (split, rank 32, 142 MB) resized to rank 32 (fused) | 126 MB | 97.9% / 80.3% | 36.4 / 60.3 / 29.9 / 37.5 | 4.0 / 13.2 / 3.4 / 3.5 |
| Anubis resized to rank 16 | 63 MB | 91.1% / 63.2% | same | 10.1 / 17.2 / 9.6 / 8.3 |
| Anubis, dynamic 0.90 (cap 32, mean rank 14.6) | 56 MB | 90.4% / 80.3% | same | 12.4 / 19.1 / 11.3 / 13.7 |
| retro (rank 32) + lenovo (rank 16) merged at rank 48 | 185 MB | 100% / 100% | 37.5 / 66.9 / 40.0 / 85.8 (both stacked) | 5.1 / 12.4 / 6.9 / 7.9 |
| retro + lenovo merged at rank 32 | 123 MB | 98.0% / 92.7% | same | 6.8 / 13.3 / 5.6 / 6.1 |

- The merges at rank 48 and 32 stay within the noise floor of loading the two LoRAs in a different order: one file instead of two
  with no measurable loss at rank 32.
- Resizing Anubis to rank 32 (fused, from 3 x 32 split) stays within the floor; rank 16 and dynamic 0.90 (about 90% energy) move the
  image visibly beyond it, as in the HaDeS Anima Suite below ~90%.

## Where LoRAs act (LoRA Block Weight)

HaDeS MOSS LoRA Block Weight at 1.0 everywhere renders the same image as the stock `LoraLoaderModelOnly` (difference 0.0).
`--mode lora`, each LoRA on the model it was trained from, 3 prompts (café woman, fisherman, watercolor fox) x 2 seeds, no SLG.
Swap-in share (only that group of the LoRA, reference: the model without it), layout / edges / texture / color:

| Group | retro-scifi-90s (SFT, ai-toolkit) | lenovo_moss (SFT, ai-toolkit) | AnubisCitronOC (Base, kohya) | asura MOSS Base (Base, ai-toolkit) |
|---|---|---|---|---|
| 00–05 | 0.44 / 0.54 / 0.32 / 0.34 | 0.38 / 0.43 / 0.58 / 0.20 | 0.40 / 0.40 / 0.47 / 0.24 | **0.52 / 0.68 / 0.40 / 0.35** |
| 06–11 | 0.26 / 0.26 / 0.12 / 0.12 | 0.34 / 0.35 / 0.49 / 0.17 | 0.27 / 0.23 / 0.27 / 0.14 | 0.35 / 0.40 / 0.18 / 0.14 |
| 12–17 | 0.24 / 0.26 / 0.08 / 0.12 | 0.37 / 0.33 / 0.59 / 0.21 | 0.22 / 0.16 / 0.20 / 0.15 | 0.34 / 0.34 / 0.22 / 0.25 |
| 18–23 | 0.34 / 0.42 / 0.13 / 0.13 | 0.40 / 0.40 / 0.66 / 0.25 | 0.30 / 0.30 / 0.20 / 0.20 | 0.27 / 0.35 / 0.12 / 0.15 |
| 24–29 | 0.65 / 0.79 / 0.34 / 0.34 | 0.63 / 0.77 / 0.90 / 0.44 | 0.47 / 0.55 / 0.44 / 0.18 | 0.39 / 0.51 / 0.16 / 0.16 |
| 30–35 | **0.70 / 0.81 / 0.62 / 0.55** | **0.72 / 0.65 / 1.09 / 0.57** | 0.59 / 0.65 / 0.83 / 0.52 | **0.53 / 0.54 / 0.42 / 0.52** |
| 36–41 | 0.58 / 0.49 / 0.42 / 0.62 | 0.42 / 0.39 / 0.59 / 0.40 | **0.54 / 0.47 / 1.00 / 0.63** | 0.34 / 0.30 / 0.34 / 0.31 |

Leave-out (the full LoRA without that group, reference: the full LoRA) agrees on the strong groups; asura's leave-out puts 00–05 first
(0.61 / 0.70 / 0.93 / 0.57).

- Layers 30–35 carry a large share in all four. Beyond that each LoRA differs: retro and lenovo act most in 24–35, Anubis in 30–41
  (texture and color in 36–41), asura in 00–05 and 30–35. lenovo moves texture in every group, retro barely in 06–23.
- No group isolates one attribute, and a value above 1 means that group alone moves the metric more than the whole LoRA (groups offset
  each other).
- Layer 22: group 18–23 is weak for all four, the kohya LoRA that trains layer 22 (Anubis) included, so leaving it out (ai-toolkit) shows
  no difference here.
- A fixed "style" / "identity" group preset would be wrong for some of these LoRAs, so LoRA Block Weight has none; measure a LoRA with
  `tools/moss_eval.py --mode lora --lora <name> --lora-model <model it was trained on>`.

## Layout and Text Check on a poster (2026-11-21, for the eighth video tutorial)

HaDeS MOSS v1.0 Turbo (8 steps, CFG 1, euler / simple), 1024 x 1536, clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090. The idea,
in `MOSS Prompt Enhancer` `layout` mode (temperature 0.7): "A poster: an old fisherman with a grey beard mending a net on the left side,
the sun rising over the sea in the upper right with seagulls, the title "NORTH SEA" at the top, and the signature "HaDeS" in the lower
right corner." Scripts, drafts and sheets in `I:/HaDeS_MOSS/videos/layout_text/measure`.

- **Drafts, enhancer seeds 1-6** (box centres checked by script against the sentence): the title, the fisherman and the signature in their
  region in 6 / 6, with the exact words "NORTH SEA" and "HaDeS"; the sun as its own box in the upper right in 3 / 6 (seeds 2, 4, 6), inside
  a "sea" box covering the right half in 2 / 6, missing in 1 / 6; 3-6 items, none dropped. 2.4-3.5 s per draft (12.3 s for the first,
  loading the text encoder). Seed 2, the first with every element in its own box and region, is the one used below.
- **That draft at image seeds 1013-1020** (boxes drawn on each image, by eye): the title in its box at the top, the sun in its box in the
  upper right with seagulls beside it, and the signature in its box, 8 / 8; the fisherman on the left 8 / 8, his net and legs reaching
  past the narrow box (60-400 px wide) to the right. MOSS Text Check: `exact` for "NORTH SEA" and "HaDeS" in 8 / 8, which matches the
  images. 4.5 s per image with Text Check (13.3 s for the first after loading).
- **The sun box moved down to the horizon** (700-980 x 520-770, everything else unchanged), the same 8 seeds: the sun drawn in its new box
  8 / 8; both texts still `exact` 8 / 8. Dragged in the Layout Editor the box moves in 16 px steps and lands at 516-766: measured again
  there, the same result (8 / 8, both texts `exact` 8 / 8).
- **Times:** 4.2 s per image without Text Check; Text Check alone 0.7-1.0 s on this image. A one-letter typo in `expected_text` ("NORTH
  SEE") gives `close`, read 'NORTH SEA' (0.89).

## MOSS Text Check on a batch (2026-11-26, Suite 0.9.8)

`MOSS Text Check` read only the first image of a batch; it now reads each one and passes the best on (`best_image`: most texts exact,
then the highest summed similarity, then the first). HaDeS MOSS v1.0 Turbo (8 steps, CFG 1, euler / simple), 1024 x 1536, image seed
1013 with the batch from the Layout Compiler, `MOSS Prompt Enhancer` layout mode (seed 2, temperature 0.7) feeding the compiler and Text
Check directly, clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090. Text Check timed alone by queueing again with only its
`max_tokens` changed (everything above it cached). Scripts, drafts, sheets and reports in `I:/HaDeS_MOSS/advanced_workflows/poster`.

- **Time, two texts** (the "NORTH SEA" / "HaDeS" poster of the eighth tutorial): batch 1, 0.97-1.06 s; batch 4, 3.65-3.76 s. Both texts
  `exact` on all 4. One text (the Layout Editor's default "NORTHERN LIGHTS" draft): batch 1, 0.48-0.50 s; batch 4, 1.77-1.82 s.
- **Jazz poster, two texts, batch 8** ("MIDNIGHT HARBOUR JAZZ", "Saturday 14 June, Pier 9"): 7.4 s; `exact` 2 / 2 on all 8, which
  matches the images (both texts spelled right and in place on all 8, by eye).
- **Folk poster, three texts, batch 8** ("VLEUTERWEIDE FOLK NIGHTS" title, the "Zwanenburg" badge, the line "Tickets at the door, 12 euros,
  doors open at 8 pm"): 11.8-15.1 s (texts not exact are read twice, in their box and in the whole image). Two runs with the same draft:
  images 2, 3 and 7 `exact` 3 / 3; images 1, 4, 5, 6 and 8 2 / 3, the title `outside its box`. Boxes drawn on the images
  (`hard3_boxes_sheet.jpg`): on those five the title breaks into two lines and "FOLK NIGHTS" falls below its box; on 2, 3 and 7 it fits
  on one line inside it. 8 / 8 verdicts right; `best_image` is image 2. Every text was spelled right on all 8: here the pick is about
  the layout, not spelling.
- **Frontend** (ComfyUI on 8189, the three views: classic with HaDeS widgets, classic with standard widgets, Nodes 2.0 / Vue): the
  regenerated "Layout from a Sentence" example and the 0.9.7 one both load with Text Check's five outputs and the old links (23);
  `best_image` connected to a Preview Image survives serialize / reload in each view (24 links). Queued from the Vue view with a
  batch of 2: the Preview got 1 image, the report `best of 2: image 1` with a line per image.
- The Prompt Enhancer's draft at the same seed differed between two restarts of the same clean ComfyUI (another run gave other boxes for
  the same sentence); the two runs above used one draft (checked against the saved draft JSON).

## Production Poster, the first advanced workflow (2026-11-26, Suite 0.9.8)

`examples/advanced/HaDeS MOSS Suite - Production Poster.json` as shipped, through the API on the clean ComfyUI (port 8189,
`--use-sage-attention`, RTX 5090): HaDeS MOSS v1.0 Turbo, the folk poster's layout draft above fixed in the Layout Editor (three texts,
1024 x 1536), batch 4 from the Layout Compiler, 8 steps, CFG 1, euler / simple; Text Check `best_image` into RealESRGAN x2, VAE Encode and
a MOSS KSampler at denoise 0.25 (same model, prompt and seed), a second Text Check on the 2048 x 3072 result. Image seeds 1013, 1014,
1015. Script `measure_production.py`, report `results_production.txt`, sheet `production_sheet.jpg` in `I:/HaDeS_MOSS/advanced_workflows/poster`.

- **Candidates:** 3 of 12 with all three texts `exact` (seed 1013: images 2 and 3, `best_image` 2; seed 1014: none; seed 1015: image 4).
  The other 9 are 2 / 3, the title `outside its box`: on the sheet it breaks into two lines and "FOLK NIGHTS" falls below the box; the
  three that pass set it on one line in a condensed letter. Every text was spelled right on all 12. With seed 1014 Text Check passes on
  image 1 (all four at 2 / 3; the closest reading, else the first) and `passed` is false.
- **The x2 pass keeps the text:** the final image's Text Check gave the same verdicts and readings as the picked candidate's on all three
  seeds (3 / 3, 2 / 3, 3 / 3). By eye (seed 1015, 100 % crop against the 1024 candidate resized), the pass adds stone texture to the
  lighthouse and sharpens the hand.
- **Time:** a whole run 49.9-60.4 s (the first one loads the models). Text Check on the batch, the x2 stage and the final check again:
  31.8-34.5 s; the final Text Check alone: 2.05-2.87 s.
- Suite Telemetry notes the x2 sampler at 2048 x 3072 as outside its measured 768-2048 range, and the bottom line's two lines in a 3.7:1 box.
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 19 nodes,
  39 links, the five boxes on the editor's canvas and batch 4, and is the same after save / reload in each. Queued with Run in Nodes 2.0:
  the same as the API run of seed 1013 (four candidates in the preview, image 2 picked, the final 3 / 3, one PNG saved).

## Merge Lab, the second advanced workflow (2026-11-26, Suite 0.9.8)

`examples/advanced/HaDeS MOSS Suite - Merge Lab.json` through the API on the clean ComfyUI (port 8189, `--use-sage-attention`, RTX 5090):
SFT (MOSS Loader) and Base (Load Diffusion Model), the sixth video's test recipe (Block Merger, layers 18-35 at 0.5) and SLERP (Multi-Model
Merger, weights 1 / 1), the tutorials' fisherman, 25 steps, CFG 2.5, er_sde / simple, 1024 x 1024, seeds 1013 / 1014. Distances: mean
absolute pixel difference at 512 x 512 (0-255). Scripts `measure_merge_lab.py` and `measure_live_vs_hms.py`, reports and the HMS file's
extra model path in `I:/HaDeS_MOSS/advanced_workflows/merge_lab`.

- **Blind sheet** (Compare Sampler, four models, `blind`): 61.1 s, 86.9 s with the models' first load. Panels numbered 1-4 without names; the
  key in `<sheet>_key.json` next to it. The key named both merges `merge: mossImage_sft_bf16 + mossImage_base_bf16` (only the slot letter
  told the Block Merger from SLERP); fixed, a sheet label and the key now say how each merge was made: re-run on the same graph, seed 1013,
  blind and open, the key and the labels read `C: merge (blocks 18-35 x0.5): mossImage_sft_bf16 + mossImage_base_bf16` and
  `D: merge (SLERP): mossImage_sft_bf16 + mossImage_base_bf16`, drawn whole on the open sheet (`check_labels.py`). Suite Telemetry, wired to the loader, the enhancer and both mergers (not the sheet), shows
  their settings and no key.
- **Distances**, seed 1013 / 1014: SFT - Base 48.2 / 47.6; test recipe 34.3 / 30.2 from SFT and 41.2 / 48.3 from Base (the sixth video's
  values again); SLERP 35.1 / 36.7 from SFT and 40.6 / 31.6 from Base; the two merges 9.6 / 32.2 apart. By eye on seed 1013 the two merges
  are nearly the same picture, a closer framing than SFT's (whose fisherman wears a cap) and Base's.
- **HMS v1 of the test recipe** (Model Saver, calibration 25 steps, CFG 2.5, er_sde / simple): 453.3 s, 3,955,671,332 B, recipe saved.
  Loaded with Load Diffusion Model: 6.08-6.11 s an image against 13.27-13.33 s for the live merge (three warm seeds each, 2.2x).
- **HMS v1 against the live merge** (Compare Sampler, seeds 1013 / 1014): 10.9 / 31.9. On 1013 the same image with the gaze changed; on 1014
  the same scene (dock, seagulls, sun, horizon) with the fisherman changed (glasses, a longer beard, a lower head). Base's own HMS v1 file
  measured 9.0 / 8.0 from Base on these seeds ("HMS v1 vs BF16 live comparison on Base"); two seeds do not say whether merges move more.
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 14 nodes,
  26 links, three groups and four muted nodes, no node overlapping another, and is the same after save / reload in each. With the local
  file names set, Run in Nodes 2.0 saved the blind sheet and its key file: 0.006 / 255 from the API sheet of seed 1013.

## Two stages, two models, the third advanced workflow (2026-11-26, Suite 0.9.8)

Base + Turbo 8-steps v1.0 (8 steps, CFG 1, euler / simple, 1024 x 1024) makes the image; SFT + Turbo 8-steps v0.7 (8 steps, CFG 1)
redraws its latent as img2img in the MOSS KSampler with `denoise_mode` exact at denoise d. Baselines: each model alone with its turbo.
The two neutral prompts of "Bias by merge" (`photograph of a woman sitting in a café`; the studio fisherman portrait `photo_portrait`),
16 seeds each (batches of 8 from seeds 1000 and 1008), clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090. Scripts, sheets,
crops and reports in `I:/HaDeS_MOSS/advanced_workflows/two_stage`.

- **Distance** (MAE at 512 x 512, 0-255, mean over 16): Base - SFT 61.3 (café) / 42.2 (portrait). Two stages to Base: d 0.3 7.9 / 5.4,
  0.4 9.3 / 6.8, 0.5 11.0 / 8.4, 0.6 13.2 / 10.1, 0.7 16.0 / 12.2; to SFT 61.9-64.7 / 43.6-45.9 at every d. The composition is Base's
  at every d tried.
- **Identity** (ArcFace buffalo_l, cosine of the largest face against the same seed's Base image; faces found in all 224 images):

| d | Café: mean / min, below 0.6 | Portrait: mean / min, below 0.6 |
|---|---|---|
| 0.3 | 0.80 / 0.62, 0 of 16 | 0.90 / 0.86, 0 |
| 0.4 | 0.74 / 0.56, 2 | 0.88 / 0.84, 0 |
| 0.5 | 0.66 / 0.39, 3 | 0.85 / 0.80, 0 |
| 0.6 | 0.59 / 0.40, 8 | 0.82 / 0.73, 0 |
| 0.7 | 0.51 / 0.30, 11 | 0.73 / 0.57, 2 |

  Base against SFT, same seed: 0.10 / 0.24 (different people). Against SFT's image the two-stage faces stay at 0.20-0.31 / 0.31-0.43.
- **By eye** (sheets of all 16 per prompt and 100 % crops): from 0.3 the SFT pass adds skin texture (pores, wrinkles) and a
  little warmth and contrast to Base's soft faces; black-and-white Base images stay black and white. At 0.7 faces start to change toward
  SFT's: on one portrait blue eyes turn brown and the face shape changes. The example uses 0.3: the person kept on all 32 (lowest 0.62).
- **Appearance bias**, East Asian faces counted by eye (approximate): café SFT about 14 / 16, Base about 4 / 16; portrait SFT 16 / 16,
  Base about 4 / 16. At 0.3 every face is Base's person (identity above), so the counts are Base's. The SFT finish here comes without
  SFT's default faces on these two prompts; naming who you want in the prompt stays the reliable fix.
- **Example as shipped** (the portrait, seed 1000, batch 1): 23.2 s with the first load of both models, then 6.2 s an image (seeds
  1001-1003), both stages and the model swap included. Its stage 1 is 7.8 from the batch-of-8 sweep's first image (the same image;
  other seeds are 39-50 away). Telemetry notes the turbo at denoise 0.30 as outside its older measurements.
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 13 nodes,
  26 links and two groups, no node overlapping another, the second sampler at 0.3 exact, and is the same after save / reload in each.
  With the local file names set, Run in Nodes 2.0 gave the API run's image (0.0 apart) and the stage-1 preview.

## Low VRAM, the sixth advanced workflow (2026-11-26, Suite 0.9.8)

How much do the smallest files save, and what do they cost? Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090 32 GB, PCIe on this
PC), `flux2-vae`, 1024 x 1024, 8 steps, CFG 1, `euler / simple`. Files: Base bf16 10.16 GB, `MOSS-Image_Base_HMS_v1` 3.96 GB,
`qwen3.5_9b_int8_convrot` 9.75 GB, `qwen3.5_9b_w4a8_gptq` 7.34 GB, VAE 0.34 GB: 20.3 GB for the full files, 11.6 GB for the example.
Arms: A `HaDeS_MOSS_v1.0_Turbo` bf16 + int8; E `HMS_v1.0_Turbo` (the same model in HMS v1, not published) + int8; B `HMS_v1.0_Turbo` +
w4a8; D Base bf16 + Turbo 8-steps v1.0 LoRA + int8; C2 Base HMS v1 + the LoRA + int8; C Base HMS v1 + the LoRA + w4a8 (the example).
Scripts, sheets and reports in `I:/HaDeS_MOSS/advanced_workflows/low_vram`.

- **Quality** (four prompts: the fisherman, the café woman, a watercolor fox, the harbor sign; seeds 1013-1016, one batch of 4; distance =
  MAE / 255 at 512 over A's distance between neighbouring seeds of the same prompt, 1.0 = another seed): E vs A 0.33 (HMS v1 alone), B vs
  E 0.29 (the w4a8 text encoder alone), B vs A 0.38; C2 vs D 0.51 (HMS v1 under the LoRA), C vs C2 0.29, C vs D 0.52. By eye the same
  scenes, people and light in each pair, details and some poses moved; the LoRA works on the HMS file (sharp at 8 steps).
- **Text** (the harbor sign, *"HARBOR COFFEE"* / *"OPEN DAILY"*, four seeds, read by MOSS Text Check with the int8 encoder for every arm):
  A, E, B and D 8 / 8 exact; C2 and C 7 / 8 (seed 1014: *HARBOR COFFEE* close).
- **Memory and time** (batch 1; peak VRAM = nvidia-smi memory.used minus the idle baseline before the server started, polled every
  100 ms; `--reserve-vram 20 / 24` leaves ComfyUI about 12 / 8 GB of the 32: an emulation of a smaller card, not one). Same prompt again
  (the text encoder's result cached), warm median of three: whole card A 2.4 s / 19.6 GB, B 1.2 s / 10.3 GB, C 1.7 s / 10.6 GB; about
  12 GB A 2.4 s / 12.3 GB, B 1.2 s / 10.6, C 1.7 s / 10.9; about 8 GB A 2.6 s / 8.5, B 1.2 s / 8.5, C 1.7 s / 8.4. On the whole card
  ComfyUI keeps both models in VRAM; given less, it moves weights between RAM and VRAM by itself, so the full files also ran within
  about 8 GB here.
- **A new prompt each image** (five prompts, median of the last four; peak RAM = the ComfyUI process's peak working set, psutil, which
  leaves out the OS file cache): whole card D 3.6 s, 19.5 GB VRAM, 2.8 GB RAM; C 2.4 s, 10.8 GB, 4.2 GB; A 3.0 s; B 2.0 s. About 8 GB:
  D 4.5 s, 8.6 GB, 8.3 GB RAM; C 2.7 s, 8.5 GB, 5.2 GB RAM; A 4.4 s; B 2.6 s. First image after the server starts (files in the OS
  cache from earlier runs): D 13.1 s / 8.0 s, C 5.6 / 5.7 s.
- **The example as shipped** (seed 1013): the same scene as C's batch image of that seed, framing moved a little (14.0 / 255; batch of 1
  against 4). 7.9 s the first run, 1.6-1.7 s warm on the same prompt. Suite Telemetry: no findings.
- Not measured: a real 8 or 12 GB card, a slower PCIe link, a PC with little RAM, the `flux2-vae_small` VAE (not on this disk).
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 9 nodes,
  16 links and one group, no node overlapping another, and is the same after save / reload in each. Run in Nodes 2.0 gave the measured
  image of seed 1013 (0.0 apart).

## Fixed pose, the fifth advanced workflow (2026-11-26, Suite 0.9.8)

One depth map, three adult characters in its pose. Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090), `mossImage_base_bf16`,
`qwen3.5_9b_int8_convrot`, `flux2-vae`, 1024 x 1024. Stage 1: `moss-color-depth-control` at 1.0 + `HaDeS-MOSS-Turbo-8steps-v1.0`,
`MOSS Control` depth only, strength 1, 8 steps, CFG 1, `euler / simple`. Stage 2: stage 1's latent through Base + the turbo without the
adapter and without control, `denoise_mode exact`, d 0.3 / 0.4 / 0.5. Stage 3: RealESRGAN x2 + VAE Encode + the same pass at denoise 0.25.
Floor: Base + the turbo with no control. Prompts: the Control example's knight; a potter (*"a woman in her thirties ... shaping clay
with both hands"*); an elderly astronaut repairing cables. Seeds 1013-1016 (one batch of 4). Pose = Depth Anything V2 (vitl, 1024) of each
result against the input map, Pearson r at 256 x 256; detail = variance of the Laplacian at 1024 (a sharpness proxy, judged by eye at
100 % as well). Scripts, sheets and crops in `I:/HaDeS_MOSS/advanced_workflows/fixed_pose`.

- **The depth map first.** Depth Anything V2 from `comfyui_controlnet_aux` 1.1.6 as installed here gives a blur with no silhouette
  (the same with and without `--use-sage-attention`). Its DINOv2 `MemEffAttention` multiplies q by the scale and then calls xFormers /
  `scaled_dot_product_attention`, which scale again; the same weights with the plain `Attention.forward` give a clean map of the
  fisherman (MAE 43.4 / 255 between the two maps). A first run of this test with the blurred map is kept apart (`run1_broken_depth`):
  the control then follows only the rough layout. The map used here and in the example's check is the plain-attention one. The
  2026-11-24 Control section below used the same installed preprocessor, so its map was the blurred one.
- **Pose** (r mean over 3 prompts x 4 seeds, lowest image in brackets): no control 0.615 (0.303); control 0.977 (0.963); + pass d 0.3
  0.976 (0.960), d 0.4 0.976 (0.959), d 0.5 0.974 (0.953); x2 after control 0.977, after d 0.3 0.976 (0.961). Per prompt with control:
  knight 0.983, potter 0.977, astronaut 0.970.
- **Detail** (Laplacian variance, mean): control 440, d 0.3 1093, d 0.4 1102, d 0.5 1043 (Base + turbo with no control: 299); at 2048 x2
  after control 999, after d 0.3 1508. By eye at 100 %: the adapter's image is soft (smooth skin, blurred chainmail); the pass
  without it brings back pores, wrinkles, hand veins, beard strands and sharp chainmail, the same face and pose. d 0.3 and 0.4 look
  alike; d 0.3 changes the picture least (MAE to the control image 16.1 / 255, d 0.4 19.8, d 0.5 23.9), so the example uses 0.3.
- **What the map carries** (by eye): build, head and hands follow the fisherman. The knight shows the fisherman's beard under the
  visor; the potter, asked in her thirties (younger without control), looks older on all four seeds.
- **The example as shipped** (batch 1, seed 1013): pose r 0.991; 6.30 / 255 from the batch run's same seed. Warm times, three runs each on
  new seeds: stage 1 alone 3.1 s, stages 1-2 6.1 s, the whole workflow to 2048 18.2 s (27.9 s the first run, models loading). Suite
  Telemetry reads all eight nodes; its two notes on the turbo at denoise 0.30 / 0.25 refer to the older img2img measurements.
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 19 nodes,
  45 links and three groups, no node or group overlapping another, and is the same after save / reload in each. With the local
  file names set, Run in Nodes 2.0 gave the measured 2048 image of seed 1013 (0.0 apart).

## LoRA surgery, the fourth advanced workflow (2026-11-26, Suite 0.9.8)

Bulle d'Encre is SFT with 30 % of Base in layers 24-29 + Turbo 8-steps v1.0 x0.5 + the author's style LoRA x0.8 (its `hades/recipe`). The
question: can the LoRA Merger, with a negative weight, take the turbo back out of the extracted LoRA and leave the style alone? The style
LoRA itself (the author's own, kept private) served only as the reference here; it is not in the example. Setup and distance unit as in
"The LoRA toolkit on Bulle d'Encre": four prompts, seed 1013, MAE at 512 x 512 divided by Bulle d'Encre's seed 1013-1014 distance (1.0 =
another seed), averaged; clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090. Scripts, reports and sheets in
`I:/HaDeS_MOSS/advanced_workflows/lora_surgery`.

- **Files:** the extraction (rank 64 against the base rebuilt live) 105.8 s, 252.1 MB, 97.0 % energy. The surgery (Merger, rank 66 = 64 + 2,
  exact) 1-2.4 s, 255.4 MB, 100 % energy; the style + the full turbo in one file (rank 68) 0.9-2.1 s, 258.8 MB; resized to rank 32 0.7 s,
  126.1 MB, 99.8 % (worst layer 98.5 %).
- **Weights** (relative Frobenius error against 0.8 x the style LoRA, all 168 layers): extracted 4.2 %, surgery -0.5 3.3 %, -0.30 3.0 %.
  0.5 x the turbo is 4.4 % of that size overall (14.7 % in layers 36-41; the turbo trains 24-41 only). Of the half turbo, the extracted LoRA
  carries about 0.66 (its residual against the style projected on the turbo: 0.51 / 0.65 / 0.72 in 24-29 / 30-35 / 36-41), so about 0.33 x
  turbo is in it, not 0.5: rank 64 and the bf16 bake with `nearest` rounding (Model Saver: about 80-85 % of a subtle LoRA kept) lose some.
- **15 steps, CFG 2.5, euler / simple, no turbo** (distance to the base + the original style LoRA x0.8): surgery -0.30 0.17, surgery -0.5
  0.46, the extracted LoRA 0.55, the base alone 0.57. By eye -0.30 renders the original style's images; -0.5 is dark and muddy on all four
  (the café and the comic lose most of their light); the extracted LoRA renders Bulle d'Encre's (0.19 from it), turbo half included.
- **8 steps, CFG 1, the style + Turbo v1.0 x1.0** (distance to the original style x0.8 + the turbo): surgery -0.30 0.17, -0.5 0.38. The same
  two rows in the opposite order: 0.12 (the floor). Against Bulle d'Encre at 15 steps: -0.30 + turbo 0.70, the original style + turbo 0.68,
  the extracted LoRA + turbo x0.5 (the toolkit's way) 0.56: Bulle d'Encre holds only part of a turbo, so a full turbo moves away from it,
  with the style kept by eye.
- **One file** (the -0.30 style + the turbo, rank 68) against the two rows live: 0.28, above the 0.12 floor (the fourth video's merge: 0.44;
  bf16 factors move details at 8 steps); rank 32 against the one file 0.16. Warm time 3.2-3.3 s for one file, 3.4-3.9 s for two rows (two runs).
- Frontend: the example loads in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0) with 18 nodes,
  26 links, three groups and seven muted nodes, no node or group overlapping another, the Merger at -0.30, and is the same after save /
  reload in each. With the Multi-LoRA on and the measured -0.30 file, Run in Nodes 2.0 gave the measured fisherman (0.0 apart).

## Compare models and LoRAs (2026-11-21, for the seventh video tutorial)

Clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090, the tutorials' fisherman (seed 1013). Scripts and sheets in
`I:/HaDeS_MOSS/videos/compare/measure`; images in `comfy_output/cm_measure`.

- **Models sheet** (MOSS Compare Sampler, SFT / Base / the sixth video's test recipe / Bulle d'Encre, 25 steps, CFG 2.5, er_sde / simple):
  each column is the MOSS KSampler's image of the same model and settings (max pixel difference 0, 0, 1, 0). 66.2 / 67.7 s for the four;
  the same four from four MOSS KSamplers 56.4 / 77.8 s (the models are swapped in and out of VRAM either way), so the sheet saves no time.
  Peak VRAM about 31.4-31.7 GB of 32 either way; peak RAM of the ComfyUI process about 14.5 GB (21 GB on the first run after loading).
  Before the 0.9.4 fix, Base and Bulle d'Encre (Load Diffusion Model) were labelled "unknown model"; now `mossImage_base_bf16` and
  `HaDeS_MOSS_preview_beta`.
- **LoRA sheet** (Bulle d'Encre's LoRA extracted again at rank 64 against its base rebuilt with the Block Merger, as in the fourth video:
  252 MB, 97.0 % energy, 104 s; on that base through four Multi-LoRAs, 15 steps, CFG 2.5, euler / simple): labels `merge: mossImage_sft_bf16
  + mossImage_base_bf16` (the Multi-LoRA switched off), `bulle_extracted x0.5`, `bulle_extracted x0.8`, `bulle_extracted`. Distance to
  Bulle d'Encre at the same settings, over the distance between its seeds 1013 and 1014 (46.4 / 255): off 0.86, x0.5 0.74, x0.8 0.59,
  x1.0 0.26. Strength is not linear: most of the look arrives between 0.8 and 1.0. 39.8 s for the four.
- **Blind:** panels numbered 1-4 with no names; blind_seed 0 and 1 give different orders; the key (number -> slot and label) is in the info
  output and in the PNG's `hades_moss_compare` chunk, not on the sheet. The footer keeps what every panel shares (the base model, seed,
  steps, prompt).
- **MOSS Compare Sheet** (two MOSS KSamplers on Base from Load Diffusion Model, seeds 1013 / 1014, labels empty): `mossImage_base_bf16 ·
  seed 1013` and `· seed 1014`, read from the KSamplers' infos (0.9.4; before, the panels read `A` and `B`).

## Merge, save and telemetry: a test recipe (2026-11-21, for the sixth video tutorial)

A recipe made only for the video, not a recommendation: SFT with 50 % of Base in layers 18-35 (Block Merger groups 18-23, 24-29 and
30-35 at 0.5, everything else 0). Clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090; the Merge example's KSampler settings
(25 steps, CFG 2.5, er_sde / simple, 1024 x 1024, SLG off). Distances are mean absolute pixel differences at 512 x 512 (0-255). Scripts and
contact sheets in `I:/HaDeS_MOSS/videos/merge_save/measure`.

- **Where it lands** (the tutorials' fisherman, seeds 1013 / 1014): the recipe is 34.3 / 30.2 from SFT and 41.2 / 48.3 from Base; SFT and
  Base are 48.2 / 47.6 apart, and two seeds of SFT 56.7. By eye it keeps SFT's polished look and moves toward Base's variety. 13-14 s per
  image for SFT, Base and the recipe alike (the first of a session longer).
- **Bias** (the two neutral prompts of "Bias by merge", seeds 1000-1015, East Asian faces counted by eye, approximate):

| Prompt | SFT | Test recipe | Base |
|---|---|---|---|
| `photograph of a woman sitting in a café` | 10/16 | ~3/16 | ~1-2/16 |
| studio fisherman portrait (`photo_portrait`) | 16/16 | ~13-14/16 | ~6/16 |

  SFT and Base match the earlier counts. The recipe removes most of the bias on the café prompt and little on the portrait: as found
  before, the bias is spread over the model. Naming the ethnicity in the prompt stays the reliable fix.
- **Model Saver:** bfloat16 (stochastic rounding) 10.16 GB (the node shows 9.47 GiB) in 29.6 s; int8 ConvRot 5.41 GB (5.04 GiB) in 15.7 s;
  both with the merger's info as `recipe`. The files land in ComfyUI's `output/diffusion_models`; moved to `models/diffusion_models` they
  load with Load Diffusion Model. The bf16 file renders 0.02 from the live merge on both seeds (the same image). The int8 file renders in
  6.3 s instead of 15 s, 5.2 and 19.5 from the live merge (0.09 and 0.33 of a seed-to-seed distance): the same scene, small changes, more
  on one seed.
- **Metadata Reader** on the saved file (1.0 s, header only): size, layers, parameters, precision, rounding, author, and the recipe with
  each group's ratio. Before 0.9.4 the recipe named only SFT (from the MOSS Loader), not Base (from Load Diffusion Model); fixed, the
  re-saved file names both.
- **Multi-Model Merger SLERP 0.5** against the Block Merger with every group at 0.5: 6.4 / 3.2 apart, about the same image; each 33.9-36.9
  from SFT and 30.8-40.7 from Base; the same time (16-23 s per render with the merge).
- **Telemetry** on the recipe: "No findings", the merger's ratios layer by layer, and the KSampler's `model=mossImage_sft_bf16.safetensors
  + mossImage_base_bf16.safetensors`. The MOSS Image Saver writes `Model: merge: mossImage_sft_bf16 + mossImage_base_bf16`, no model hash,
  with the note "the model is a merge made in the workflow".

## What the MOSS Image Saver writes (0.9.3, 2026-11-21, for the fifth video tutorial)

The Turbo 8 steps + Upscale x2 example (Base + Turbo 8-steps v1.0, the fisherman, seed 1013) on a freshly started clean ComfyUI on port
8189, run through the API (so the PNGs carry `prompt` but no `workflow` chunk; a run from the frontend adds `workflow`):

- **The 1024 PNG** (`metadata` from Suite Telemetry): chunks `parameters`, `hades_moss` (the infos of the Loader, Prompt Enhancer, Latent,
  KSampler and Turbo), `prompt`. `parameters`: the prompt, `Negative prompt:` (the official template's), then `Steps: 8, Sampler: euler,
  Schedule type: simple, CFG scale: 1, Seed: 1013, Size: 1024x1024, Model hash: cacd158728, Model: mossImage_base_bf16, Shift: 5, VAE:
  flux2-vae, Text encoder: qwen3.5_9b_int8_convrot, Lora hashes: "HaDeS-MOSS-Turbo-8steps-v1.0: fccd4ef0de", Hashes: {...}, Version:
  ComfyUI, HaDeS MOSS Suite`.
- **Hashing:** the first save with `hashes` on took 5.7 s for the Saver alone (the 10.2 GB model and the 3.4 MB LoRA, right after the
  model was loaded, so the file may have been in the OS cache; a cold disk will be slower); the next save 0.06 s.
- **Two stages:** the refined 2048 PNG with Telemetry on the whole pipeline wrote the first KSampler's settings (`Size: 1024x1024`, no
  denoise) and the note "2 KSamplers / 1 Loaders in metadata ..."; with a second Telemetry fed only by the Loader, Prompt Enhancer, the
  pass's KSampler and the Turbo, on `primary_stage_metadata`: `Size: 2048x2048, Denoising strength: 0.25`, no note, and the PNG keeps
  both `hades_moss` (all six infos) and `hades_moss_primary_stage` (four).
- **A merge made in the workflow** (the LoRA Toolkit example with the Multi-LoRA on): `Model: merge: mossImage_sft_bf16 +
  mossImage_base_bf16`, no `Model hash`, and the note "the model is a merge made in the workflow".
- **Privacy:** `hashes` off leaves no `Model hash`, `Lora hashes` or `Hashes`; `embed_workflow` off leaves `parameters` and `hades_moss`
  but no `prompt` / `workflow` chunk; ComfyUI's `--disable-metadata` leaves no text chunk at all (`tests/test_moss_suite.py`,
  `test_disable_metadata_removes_all_png_text`).

## The LoRA toolkit on Bulle d'Encre (2026-11-21, for the fourth video tutorial)

Bulle d'Encre (`HaDeS_MOSS_preview_beta`) is SFT with 30 % of Base in layers 24-29, plus Turbo 8-steps v1.0 at 0.5 and the mega style LoRA
at 0.8 (its `hades/recipe`). Clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090. Four prompts (the tutorials' fisherman, a Paris
café, a two-panel detective comic, a red fox), seed 1013; distances are mean absolute pixel differences at 512 x 512 (0-255) divided by
the distance between Bulle d'Encre's seeds 1013 and 1014 on the same prompt (1.0 = as different as another seed), averaged over the four
prompts. Files in `models/loras/HaDeS_video/`; scripts and sheets in `I:/HaDeS_MOSS/videos/lora_toolkit/measure`.

- **Extractor** (Bulle d'Encre minus its base, the base as the original merged file): rank 32 126 MB, 96.8 % energy, 0.33 from Bulle
  d'Encre at 15 steps / CFG 2.5 / euler simple (the base + the extracted LoRA at 1.0 in the Multi-LoRA); rank 64 252 MB, 97.0 %, 0.19;
  rank 128 504 MB, 97.2 %, 0.22. 92-111 s each. Rank 64 against the base rebuilt live with the Block Merger (layers 24-29 at 0.3, the
  rest 0): 97.0 %, 0.19, the same as against the original file. By eye, rank 64 gives Bulle d'Encre's compositions and look; the base
  alone (no LoRA) is 0.77 away and loses the look.
- **Turbo v1.0 at 0.5 as a second Multi-LoRA row** (CFG 1, euler simple): 8 steps 0.56, 6 steps 0.57, 4 steps 0.61 from Bulle d'Encre at 15
  steps; the same scene and look by eye, not the same image (the comic lost its second panel at all three step counts). Warm time 2.2 s
  at 8 steps against 8.0 s for Bulle d'Encre at 15 steps / CFG 2.5.
- **One group of layers off** (the rank-64 LoRA, the rest at 1.0, 15 steps / CFG 2.5): the share of the LoRA's change lost, as the distance
  to the full-LoRA image over the base alone's distance to it: layers 00-05 0.44, 06-11 0.29, 12-17 0.39, 18-23 0.56, 24-29 0.75, 30-35
  0.74, 36-41 0.48. By eye, the fisherman with 30-35 off is close to the base alone. LoRA Block Weight's info counts 24 weights in every
  group, so the counts alone do not show this; one LoRA, one seed.
- **Merger** (the rank-64 LoRA at 1.0 + Turbo v1.0 at 0.5, rank 72, exact for 64 + 2): 255 MB in 1 s. Rebuilt in float32, every layer is
  `A + 0.5 B` within 0.24 % (the bf16 rounding of the stored factors). Against the two rows live at 8 steps / CFG 1 it is 0.44, above the
  0.17 of the same two rows loaded in the opposite order: same scene and look, small details moved (most on the fisherman). At few steps
  a rounding difference is enough to move details.
- **Resize** of the merged file: rank 32 126 MB, 0.13 from the merged file's images (within the 0.17 floor above); `dynamic_energy` 0.90
  (ranks 1-26 per layer) 40 MB, 0.50 (the fisherman 0.83).
- **Metadata Reader** on the rank-32 file: the chain resize -> merge (rank 72) -> extracted from Bulle d'Encre minus the base (rank 64,
  97.0 %) + 0.5 x Turbo 8-steps v1.0, ending in "Original files in the result: +1 x the extracted LoRA, +0.5 x the turbo".
- The Extractor, Merger and Resize save under the root of `models/loras` whatever folder `export_filename` names (the name's folder part
  is dropped); the files here were moved into `HaDeS_video/` by hand, and the recipes still read them.

## Community LoRA formats in the core loader

Four community LoRAs on `mossImage_sft_bf16` (fused `proj.qkv`) through the stock `LoraLoaderModelOnly`, strength 1.0: the ComfyUI log
reported no skipped key for any of them and every one changed the image.

| Key format | Example | q/k/v | Loaded |
|---|---|---|---|
| kohya `lora_unet_layers_N_proj_q.lora_down/up` + `alpha` (sd-scripts on the Diffusers files) | AnubisCitronOC_MOSS_v1 | split | all keys |
| PEFT `diffusion_model.layers.N.proj.q.lora_A/B`, no alpha | asura MOSS Base | split | all keys |
| PEFT `diffusion_model.layers.N.proj.qkv.lora_A/B` (ai-toolkit on the Comfy-Org files) | lenovo_moss, retro-scifi-90s | fused | all keys |

- The core already maps split q/k/v LoRAs onto fused files, so the suite needs no key remapper (unlike Anima).
- The three ai-toolkit / PEFT LoRAs leave out layer 22, the layer the official Base template skips for SLG; the kohya one trains all 42.
- None of them touches `text_embedder`, the modulations or `io`.

## Phase 0: bias, SFT vs Base, text and layout

As in the templates, SFT samples without SLG and Base with SkipLayerGuidanceDiTSimple on single block 22 for the first half.

**Ethnic bias** (`--mode bias`, seeds 1000+):

| Prompt | SFT | Base |
|---|---|---|
| `photograph of a woman sitting in a café`, 16 seeds | ~10/16 East Asian | ~2–3/16 East Asian (some figures too small to tell) |
| elderly fisherman portrait (no ethnicity given), 6 seeds | 6/6 East Asian | 2/6 East Asian |
| Scandinavian blonde / Black man with beard / older Latina, 6 seeds each | 18/18 as asked | 18/18 as asked |

- Asked for an ethnicity, neither model drifts. The bias shows only when the prompt leaves it open, and mostly in SFT.
- SFT gives polished, uniform stock-photo looks; Base varies far more (black and white, film, polaroid, collages, small figures).

**Text and layout** (`--mode compare`, 6 seeds, SFT and Base):
- Bakery sign with two lines of text: spelled right in 12/12.
- Three lines given with `\n` in prose: three lines in 12/12.
- Layout JSON (core `MOSSImageLayoutPrompt` format): boxes followed and text spelled right in 12/12, but the `\n` inside a text item
  (`NORTHERN\nLIGHTS`) was ignored in 11/12 (one line). The box was wide and low (832 x 192 px), which may favor one line.
- Some seeds return collages or a framed poster on white, in both models.

**Line breaks in a layout text item** (SFT, 6 seeds, `NORTHERN\nLIGHTS` as the title of the same poster layout):

| Title box | `\n` escaped by json.dumps (as the core node and OpenMOSS' compiler write it) | literal newline in the prompt |
|---|---|---|
| 832 x 192 px (one-line proportions) | two lines in 3 / 6 | two lines in 3 / 6, one more with a shrunken second line |
| 640 x 384 px | two lines in 6 / 6 | two lines in 6 / 6 |

The box shape decides, not the encoding: in a box with one-line proportions MOSS may set the text on one line; in a box that fits
the lines it keeps them. OpenMOSS' own layout reference asks to check that line breaks and text length fit the box.

## Layer groups (SFT -> Base)

`--mode groups`, HaDeS MOSS Model Block Merger, 3 prompts (café woman, fisherman portrait, watercolor fox) x 4 seeds, no SLG in any
config. `share` = distance(variant, reference) / distance(Base, SFT). Swap-in = SFT with only that group from Base (reference SFT).
Leave-out = Base with only that group from SFT (reference Base). Metrics: layout / edges / texture / color (see the script docstring).

| Group | Swap-in | Leave-out |
|---|---|---|
| layers 00–05 | 0.35 / 0.31 / 0.23 / 0.17 | 0.40 / 0.33 / 0.32 / 0.20 |
| layers 06–11 | 0.22 / 0.23 / 0.13 / 0.10 | 0.28 / 0.21 / 0.19 / 0.12 |
| layers 12–17 | 0.26 / 0.24 / 0.14 / 0.11 | 0.31 / 0.23 / 0.23 / 0.17 |
| layers 18–23 | 0.40 / 0.40 / 0.20 / 0.20 | 0.48 / 0.48 / 0.32 / 0.27 |
| **layers 24–29** | **0.66 / 0.73 / 0.50 / 0.44** | **0.76 / 0.73 / 0.57 / 0.56** |
| **layers 30–35** | **0.63 / 0.65 / 0.61 / 0.37** | **0.54 / 0.52 / 0.49 / 0.44** |
| layers 36–41 | 0.31 / 0.31 / 0.17 / 0.21 | 0.39 / 0.33 / 0.25 / 0.21 |
| text_embedder | 0.30 / 0.24 / 0.12 / 0.14 | 0.32 / 0.26 / 0.23 / 0.14 |
| time_modulation | 0.27 / 0.22 / 0.25 / 0.17 | 0.31 / 0.26 / 0.21 / 0.18 |
| io | 0.16 / 0.12 / 0.11 / 0.07 | 0.20 / 0.13 / 0.20 / 0.08 |

Findings:
- Layers 24–35 carry most of the SFT -> Base change, on every metric. Layers 06–17 and `io` carry the least.
- As in Anima, no group isolates one attribute: each moves layout, edges, texture and color together.
- **Bias: not localized by this run.** Only one of the 4 café seeds was East Asian in SFT, and Base without SLG was itself East
  Asian in 3/4 fisherman seeds (with SLG in phase 0: 2/4 on the same seeds), so the run has little contrast to work with. In the one
  fisherman seed where SFT is East Asian and Base is not (1003), no single group from Base removed it, while Base with layers 24–29
  from SFT turned East Asian. Layers 24–29 take part, but one group alone is not enough to undo it.

## Bias by merge (`--mode bias_merge`)

16 seeds (1000–1015) per prompt, East Asian faces counted by eye (ambiguous faces counted as half, so counts are approximate).
SLG = the Base template's SkipLayerGuidanceDiTSimple (single block 22, first half).

| Config | Café woman | Fisherman |
|---|---|---|
| SFT | 10/16 | 16/16 |
| SFT + SLG | ~10/16 | 16/16 |
| Base | ~2/16 | ~5–6/16 |
| Base + SLG | ~2–3/16 | ~3–4/16 |
| SFT with layers 24–35 from Base | ~3/16 | ~10/16 |
| SFT with layers 18–41 from Base | ~2–3/16 | ~9/16 |
| SFT with everything but `io` from Base | ~2/16 | ~4–5/16 |

Findings:
- SLG does not change SFT's bias; on Base it moves a seed or two.
- The bias is spread over the model, not held by one group. Layers 24–35 from Base remove most of it on the café prompt
  but only about a third on the fisherman, and taking 18–41 instead does no better.
- Removing it on both prompts needs nearly all of Base, and then the image is Base's: everything but `io` from Base renders
  almost the same images as Base, so the SFT look does not live in `io`.
- Layers 24–35 from Base land between the two models in look as well (more film / black-and-white frames than SFT, some SFT polish
  left). There is no merge here that keeps SFT's look and drops its bias, so the merger gets no "de-bias" preset.
- Naming the ethnicity in the prompt works on every model (phase 0), which stays the reliable fix.

## HaDeS MOSS beta v0.8: blind vote (2026-11-08)

`HaDeS_MOSS_beta_v0.8` = SFT with 30% of Base in layers 24–29 (Block Merger, the rest SFT) plus `HaDeS_test_colour_v01` at 0.7,
baked once with stochastic rounding (Model Saver). Not released.

The 20 prompts of the few-step comparison above, one seed each (4000 + index), 1024 x 1024, `qwen3.5_9b_int8_convrot`, flux2-vae,
model shift 5, all four rendered the same day on the same stack (cu130, SageAttention):

- SFT, 25 steps, CFG 2.5, er_sde / simple
- v0.8, the same
- v0.8 + `HaDeS-MOSS-Turbo-8steps-v0.7` at 1.0, 8 steps, CFG 1, euler / simple
- the same at 12 steps

Four images per prompt as A–D in a shuffled order (key kept apart, JPEGs without metadata), the prompt shown; each judge picked the
best (required) and optionally the worst. Judge 1 had not seen any of the images or variants; judge 2 (the maintainer) knows the
turbo's look and may recognise its compositions, so their vote is not fully blind. Script: `vote_v08.py` (session tool, not in the
repository); images, key and votes kept outside the repository.

| Variant | Best (judge 1 / 2 / total) | Worst (judge 1 / 2 / total) |
|---|---|---|
| SFT, 25 steps | 4 / 3 / 7 | 8 / 5 / 13 |
| v0.8, 25 steps | 5 / 4 / 9 | 5 / 4 / 9 |
| v0.8 + Turbo, 8 steps | 4 / 3 / 7 | 2 / 3 / 5 |
| v0.8 + Turbo, 12 steps | 7 / 10 / 17 | 5 / 1 / 6 |

(20 best picks per judge; worst picks 20 and 13.)

- Turbo against 25 steps: best 24 / 16 (judge 1: 11 / 9), worst 11 / 22. Two-sided binomial p = 0.27 on the best picks.
- Turbo 12 against 8 steps: best 17 / 7, p = 0.064. SFT against v0.8: best 7 / 9, p = 0.80.
- The judges picked the same image on 9 / 20 prompts (chance: 5) and the same group, 25 steps or turbo, on 16 / 20 (chance: 10).
- Nothing reaches p < 0.05 with two judges and 20 prompts. The direction is the same for both: the turbo at 12 steps picked most
  often, SFT the most often worst, v0.8 level with SFT or slightly ahead.
- The images come in pairs: SFT and v0.8 share each seed's composition, and so do turbo 8 and 12 steps, so best picks split
  inside each pair.

## Turbo LoRAs above CFG 1 (2026-11-08)

The turbo LoRAs were trained and first measured at CFG 1. These runs sample them above it, where the negative prompt takes part and
each step evaluates the model twice. One seed (1200) per prompt, the maintainer's own prompts, 1152 x 1536, `qwen3.5_9b_int8_convrot`,
flux2-vae, shift 5; by eye and with the colour statistics used above, not a blind vote. Scripts `v09_cfg.py`, `v09_turbo07.py`,
`v09_turbo_all.py` (session tools, not in the repository); images kept outside the repository.

**Turbo 8-steps v0.7 at CFG 1.5** on SFT and on Base, 12 steps, er_sde / simple, 10 hard prompts (a 1940s train compartment, a 1970s
union hall, four subway passengers, five coloured spheres in a set order, a needle being threaded, a glass cube with lime slices, a
Hanoi street stall, an Andean weaver, a tailor's mirror, stencilled text on a canvas bag): no image burned or broke on either model.
Means over the 10 (SFT / Base): brightness 82.5 / 82.6, saturation 75.5 / 69.7, Laplacian sharpness 15.6 / 13.4, contrast 55.8 / 59.6.
The turbo set the composition (it was close to the one another turbo LoRA gave with the same seed); the model set the look. An earlier
hand test whose settings were not recorded looked overdone at CFG 1.2; it was not reproduced here.

**CFG sweep on an unreleased merge with a turbo LoRA baked in** (int8 ConvRot, the maintainer's settings: er_sde / simple; 4, 6 or
12 steps by prompt), 9 prompts, CFG 1.0 / 1.25 / 1.5 / 1.75 / 2.0, means:

| | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 | SFT, 25 steps, CFG 2.5 |
|---|---|---|---|---|---|---|
| Brightness | 114.4 | 108.2 | 105.4 | 104.2 | 102.3 | 85.5 |
| Saturation | 99.7 | 107.5 | 110.1 | 112.8 | 115.4 | 106.5 |
| Laplacian sharpness | 12.6 | 13.8 | 14.8 | 15.0 | 15.6 | 19.5 |
| Contrast | 62.5 | 63.4 | 63.6 | 64.2 | 64.7 | 53.5 |

- From 1.25 to 1.5 prompt details lost at CFG 1 came back: the icy surface of Europa with Jupiter behind it instead of a gas giant,
  a tiny traveller giving scale to a colossus, a translucent cape and a golden-hour sky, a porthole and frost on an explorer.
- Nothing broke up to 2.0 on these prompts; saturation rises with every step and was the first thing to look overdone. At 2.5 the
  explorer prompt looked overdone (frost in rows, harder contrast).
- Prompts heavy with texture words (an Andean weaver, a rustic still life) looked better at 1.0-1.2: at 1.5 a brick wall turned into
  a repeating grid. Dark knitwear showed faint green / purple vertical streaks at 1.5 on some prompts, gone lower.
- Time: about 1.9x per image above CFG 1 (12 steps, int8 on an RTX 5090: about 3.1 s at CFG 1, 5.8 s at 2.0).

## MOSS-edit layer ablation (2026-11-10)

Status: initial group screen and selected second-seed contrast completed. Additional measurements and training are on hold pending the user's manual tests (2026-11-11 follow-up below). This document separates weight measurements, rendering observations and untested hypotheses. No training is started and no original model / LoRA is rewritten.

### Question

Can the local `MOSS/MOSS-edit.safetensors` retain useful editing behavior with fewer adapted layers, and subsequently with fewer LoRA directions? The Turbo result is a precedent to investigate, not an assumption about editing.

The Turbo v0.7 file records layers **24–41**, rank **2**, 3,564,208 bytes. The edit file has **297,382,216 bytes**, 504 BF16 tensors, **252 adapted modules at rank 64** across layers **0–41**: separate q/k/v, o, ffn_up_gate and ffn_down. No adapted tensors lie outside those layers. Its embedded configuration names SFT and the contract `ref-prefix-only-t0__target-text-original-moss-v1`.

### Storage and reproducibility

All persistent images, reference images, contact sheets, spectra and exact API graphs are under:

`<archive>/moss_edit_2026-11-10`

The repository holds the experiment script and this report. ComfyUI's native PreviewImage node produces a temporary PNG; the script downloads and verifies it, stores its bytes and record on I:, then deletes only that exact temporary from this checkout's temp directory. The native Load Image node rejects paths outside its configured directories, so the script stages the two references through the standard temporary-image upload endpoint and removes those temporary copies after a successful batch. It does not change ComfyUI's directories or bypass its path checks. No test images are uploaded into the persistent input folder.

Each image has a JSON record with the graph, seed, settings, model identities / SHA256, reference identity, prompt id, cache messages, elapsed graph time and image SHA256. An existing image with a different fingerprint is rejected. Timings are whole-graph timings, not sampler-only benchmarks. `invocations.jsonl` records hardware, versions, arguments and the script hash. Run one experiment process at a time; it stops before submitting if unrelated work is queued, and never clears or interrupts the user's queue.

Measured environment: Windows, RTX 5090 (32 GB), ComfyUI 0.43.0, Python 3.11.9, PyTorch 2.9.1+cu130, comfy-kitchen 0.2.40, launched with `--use-sage-attention`. Model SHA256 identities are in `model_identities.json`; the edit LoRA is `17a48b8c605dcffdedb92a2b887d18cf316505be90802717669fb6556098dcdf`. The exact graphs in the adjacent image records are replayable API prompts; they are not frontend workflow JSON.

### Phase 0 — weight-space spectrum

For each of the 252 modules, compute the singular values of `up @ down` through QR of its factors, without materializing the full weight delta. Report squared singular-value energy. This measures approximation of the weights, not instruction success or causal layer importance.

Initial in-memory measurement on the original file:

| Retained rank | Mean energy across modules | Worst module |
|---|---:|---:|
| 2 | 12.82% | 5.56% |
| 4 | 19.65% | 10.79% |
| 8 | 30.23% | 20.56% |
| 16 | 46.91% | 36.69% |
| 32 | 71.28% | 62.69% |
| 48 | 88.40% | 83.52% |
| 64 | 100% | 100% |

Rank 2 is not a close weight-space approximation. This does not establish the minimum rank for editing and does not rule out layer pruning. q/k have a more concentrated spectrum than the FFNs; their functional tolerances remain unmeasured.

### Phase 1 — controlled references and full-model controls

Generate two original references with unmodified MOSS SFT: a red mug / blue book / plant still life, and a woman in a blue jacket in a park. Reference generation: 1024×1024, er_sde / simple, 25 steps, CFG 2.5, fixed seeds 32101 / 32102. Inspect references before interpreting edits.

Four initial tasks: recolor the mug, remove the mug, recolor the jacket, and preserve the still life unchanged. Both fixed target captions and direct instructions are recorded in the script. Prompt style is a separate experimental variable. The calibration below selected **direct instructions** for the layer experiment; the script defaults to that style. Do not vary prompt style between a full render and its ablations.

Initial editing settings: SFT BF16, `mossImage_base_txt_int4.safetensors`, FLUX.2 VAE, native Text Encode MOSS-Image Edit on both conditions, `edit_format=Moss-Image-Edit`, 1024 reference and output, empty target latent, denoise 1, strength 1, Euler / normal, 30 steps, CFG 4, model default shift 5, no SLG and no Turbo.

Controls: ordinary full LoRA loader (`stock`), all group strengths 1 (`full`), no edit LoRA but the same reference conditioning (`none`). Check full-vs-stock image differences before attributing differences to layer removal. The no-LoRA control is not ordinary img2img.

### Phase 2 — layer screening

Keep native rank 64. For seven contiguous groups of six layers, render both keep-only (`in_XX_YY`) and leave-out (`out_XX_YY`). Also compare early 0–23 and late 24–41 as direct tests of transferring the Turbo observation. One seed is a screen, not a generalization claim. Validate promising combinations with another seed and held-out tasks before calling them sufficient.

Metrics: output-to-reference pixel MAE, edited-region MAE, outside-region MAE, coarse face-region MAE for clothing, and full-LoRA-to-variant MAE / maximum difference. Regions are coarse, predeclared boxes, not segmentation masks. Inspect the reference to check their placement. Pixel distance alone cannot certify edit success; a failed edit that simply copies the reference can score well on preservation. Review contact sheets and full-resolution images for instruction success, identity, composition and artifacts.

### Later phases — not yet run

- Refine useful layer ranges and test their combinations, then split attention vs FFN if the first screen warrants it.
- Test lower ranks only after layer selection. Keep rank and layer pruning separate initially.
- Validate candidates with the HaDeS 8-step Turbo separately. Turbo settings change the experiment and require a separate output directory.
- Consider a small edit-training or teacher-distillation experiment only after a reduced configuration is supported by actual edits. Existing DMD speed-training scripts do not by themselves establish an editing-training recipe.

### Commands

Run from the Suite repository with ComfyUI's Python:

```powershell
python -B tools/moss_edit_eval.py --mode spectra
python -B tools/moss_edit_eval.py --mode prepare
python -B tools/moss_edit_eval.py --mode run --prompt-style caption --configs stock --cases mug_blue jacket_red identity --seeds 1000
python -B tools/moss_edit_eval.py --mode run --configs stock full none --seeds 1000
python -B tools/moss_edit_eval.py --mode run --configs in_00_05 out_00_05 in_06_11 out_06_11 in_12_17 out_12_17 in_18_23 out_18_23 in_24_29 out_24_29 in_30_35 out_30_35 in_36_41 out_36_41 early_00_23 late_24_41 --seeds 1000
python -B tools/moss_edit_eval.py --mode run --configs stock out_06_11 --seeds 1001
python -B tools/moss_edit_eval.py --mode report --seeds 1000 1001
```

### Sources and interpretation

- [Original training code and architecture](https://github.com/Chenkin-x/Moss-Image-Edit).
- [Publisher training configuration](https://github.com/Chenkin-x/Moss-Image-Edit/blob/main/configs/train.json): rank / alpha 64, inference shift 5, validation 30 steps / CFG 4. The published config is context, not proof that every value describes the downloaded checkpoint's exact training run.
- [Publisher ComfyUI guide](https://github.com/Chenkin-x/ComfyUI-Moss-Image-Edit/blob/main/README.en.md): SFT as starting point and Euler / normal / 30 / CFG 4. Its default reference limit differs from this experiment; here reference and output are both 1024 to isolate the layer study at matched sizes.

Rendering observations and run counts follow below.

### Calibration observations — seed 1000

Both references were visually checked before the layer screen. The mug and book have separated silhouettes; the plant's outer leaves are partly cropped by the source framing. The portrait clearly shows the jacket and face. The region boxes are coarse and include some surroundings, not perfect object masks.

The full edit LoRA made the requested color changes with either prompt style, but target captions reconstructed more of the scene. For the mug, book proportions and plant placement drifted; for the jacket, facial freckles and the park layout changed more. Direct instructions preserved the source composition substantially better in these two examples. The caption no-op control also reconstructed the still life (whole-image MAE 26.23 / 255).

| Task | Caption: outside-region MAE | Instruction: outside-region MAE | Caption: face-box MAE | Instruction: face-box MAE |
|---|---:|---:|---:|---:|
| Mug recolor | 34.86 | 4.56 | — | — |
| Jacket recolor | 38.69 | 12.10 | 30.36 | 9.42 |

These are paired examples with the same reference, seed, model and sampler, not a broad prompt-style benchmark. They justify freezing direct instructions for this experiment. They do not establish that descriptions are always inferior or that face-box MAE measures semantic identity.

### Full-model controls — direct instructions, seed 1000

All four `stock` / `full` pairs have **maximum pixel difference 0**. The group-loading route is therefore an exact control on these renders. The no-edit-LoRA images keep the red mug for both recolor and removal instructions: reference conditioning alone does not perform those requested edits in this test.

| Task | Full: outside-region MAE / 255 | No LoRA: outside-region MAE / 255 | No LoRA: distance to full / 255 |
|---|---:|---:|---:|
| Mug recolor | 4.56 | 14.15 | 22.06 |
| Mug removal | 6.90 | 13.04 | 33.20 |
| Jacket recolor | 12.10 | 20.66 | 70.58 |
| Keep unchanged | 5.60 | 17.75 | 21.70 |

The full LoRA does not preserve pixels perfectly even for the no-op task. Its own residual drift is recorded rather than counted as an effect of pruning. These 12 control images and the three caption calibration images are separate from the layer screen.

### First layer observation — late 24–41 only

With native rank 64 and the same direct instructions / seed 1000, keeping only layers 24–41 leaves the mug red in the recolor task. The jacket render recolors its collar but leaves most of the body blue / purple and alters facial texture. Thus the Turbo layer range is not sufficient for these two edit examples at these settings.

| Task | Late-only distance to full / 255 | Late-only outside-region MAE / 255 |
|---|---:|---:|
| Mug recolor | 20.84 | 12.55 |
| Mug removal | 25.60 | 12.61 |
| Jacket recolor | 55.97 | 17.11 |
| Keep unchanged | 8.63 | 11.72 |

This establishes a failure of that specific subset on the observed tasks; it does not yet identify which omitted layers are necessary or establish that no smaller subset can work.

### Complementary early range and task dependence

Keeping only layers 0–23 also fails both mug instructions: the mug remains red and present. The jacket becomes purple / magenta with visible texture and shirt drift rather than the requested clean red recolor. Neither contiguous half tested so far is sufficient for these examples.

Removing only layers 0–5 gives a different result: mug and jacket recoloring work on visual inspection, but mug removal fails and leaves a clearly visible red mug. Its distance to the full removal is 26.08 / 255, despite outside-region MAE of only 6.68 / 255. This is a concrete example of why low preservation error cannot certify successful editing. Layer requirements depend on the task; a color-only screen would miss this regression.

Removing layers 24–29 causes explicit object-selection failures on this seed: recoloring produces both a red mug and a blue mug in place of the book, and removal deletes the book while leaving the red mug. These are visually observed instruction failures, not merely pixel drift. Removing layers 6–11, 12–17 or 18–23 also leaves a visible red mug in the removal task.

### Implications for a future training experiment

The current screen measures pruning an existing adapter at fixed strength, not the capacity of a newly trained small adapter. Failing a keep-only range does not prove that training on that range cannot learn editing. Likewise, a large weight-space SVD error does not establish a functional lower bound on rank.

Before training, expand the held-out set beyond these two photographic references: another object deletion, replacement / insertion, spatial changes, and identity preservation under clothing edits. Keep a full-LoRA control for every reference / instruction / seed. If hard group removal remains unsuccessful, measure individual layers and partial group strengths before selecting a student architecture. Rank truncation requires its own full-vs-truncated render controls; the spectrum alone is insufficient.

A future edit-training script needs paired reference / target conditioning with the published edit contract, reference-prefix handling and target-only training loss. The existing speed-distillation scripts are not an editing trainer. No training launch, training dataset, reduced checkpoint export or Turbo-edit compatibility claim is part of this measurement run.

### Completed group screen — seed 1000

All 19 configurations completed all four tasks: **76 instruction-style images**, including 12 controls and 64 ablations. All seven keep-only groups leave the mug red in the blue-mug task; none reproduces the full adapter's whole-jacket red recolor. Both larger contiguous subsets also fail those tasks. All seven leave-out groups fail mug removal: the mug remains, and removing 24–29 instead removes the book.

Distances below are RGB pixel MAE against the full stock-loader output, on a 0–255 scale. They are not edit-quality scores. Smaller numbers can hide a categorical instruction failure.

| Removed layers | Mug recolor | Mug removal | Jacket recolor | No-op |
|---|---:|---:|---:|---:|
| 0–5 | 5.74 | 26.08 | 6.74 | 5.79 |
| 6–11 | 3.09 | 21.98 | 2.30 | 2.74 |
| 12–17 | 3.48 | 22.53 | 5.62 | 2.21 |
| 18–23 | 8.70 | 19.64 | 15.66 | 12.05 |
| 24–29 | 39.02 | 41.68 | 37.08 | 14.65 |
| 30–35 | 15.48 | 27.54 | 32.09 | 13.26 |
| 36–41 | 15.32 | 31.97 | 38.89 | 14.80 |

Visual interpretation: removing 0–5, 6–11 or 12–17 retains both requested color changes with comparatively small drift, but fails removal. Removing 18–23 keeps the color changes with noticeable shirt / texture drift. Removing 24–29 introduces object-selection errors and substantial portrait reconstruction; removing 30–35 changes the portrait and clothing details substantially; removing 36–41 produces a dark burgundy jacket rather than the full adapter's bright red. Keep-only and no-op images, and every unrounded metric, remain in the archived records and contact sheets.

No tested reduction passes the three edit instructions on this seed. This does not prove all 42 layers individually necessary: these are group interventions at strength 0 / 1, on two references with fixed instructions. Finer pruning, different strengths, rank approximation and newly trained adapters remain open questions.

The group node still reads the original adapter and excludes selected model patches. This experiment therefore measures functional ablation, not the disk size, peak VRAM or inference speed of an exported compact file. The base model remains unchanged. No memory or speed improvement is claimed from the graph timings.

For the second-seed contrast, select `out_06_11`: it has the lowest unweighted mean distance to full across the four tasks (7.53 / 255). This is a selection criterion for further inspection, not acceptance. Re-render both `stock` and `out_06_11` on all four tasks at seed 1001; do not compare different seeds to each other.

### Second-seed contrast and final inventory

Seed 1001 confirms the selected variant's categorical failure: `stock` removes the mug and `out_06_11` leaves it red and present. Both still perform the two requested color changes, with differences in texture / jacket details. This is a repeat on the same references and instructions, not a held-out-scene validation.

| Task | Without 6–11: distance to full, seed 1000 | Without 6–11: distance to full, seed 1001 |
|---|---:|---:|
| Mug recolor | 3.09 | 2.70 |
| Mug removal | 21.98 | 21.23 |
| Jacket recolor | 2.30 | 4.36 |
| Keep unchanged | 2.74 | 2.92 |

Final archive: **89 PNGs** = 2 SFT references + 3 caption calibration renders + 76 initial instruction renders + 8 second-seed renders. `metrics_instruction.json` and `.csv` contain all **84 instruction renders** after the final combined report. `metrics_caption.json` contains the three calibration renders. Eight instruction contact sheets cover four tasks and two seeds. Original model / LoRA files are untouched; native temporary reference copies were removed after successful batches. Total experiment directory at completion: 184,484,304 bytes, including records and sheets.

Offline verification: four experiment tests pass, checking identical conditioning / sampling between ablations, complementary keep-only / leave-out strengths, non-square region coordinates and rejection of modified cached images. `git diff --check` passes. No production node changes, commits or pushes were made for this experiment.

**Decision after the initial screen (superseded by the follow-up below):** no compact adapter is supported by this group screen. The full adapter remains the comparison baseline, not a guarantee of reliable general editing. The Turbo 24–41 shortcut does not transfer to the tested editing tasks. A promise of a sub-4 MB edit adapter or a decision to train one is not supported by these data.

### Manual follow-up and publisher documentation (2026-11-11)

**Status:** layer / rank compression of the edit adapter is paused until it is established whether the original adapter is useful enough for the intended edits. No additional renders were launched for this follow-up.

#### User observations and supplied screenshots

The user tested a different scene: a large red coffee mug with rising steam on a wooden table beside an open notebook and fountain pen. Source image: `<ComfyUI>/output/HaDeS/MOSS_LoWeR_v0.9_Turbo/HaDeS_MOSS_x2_refined 1200_00013_.png` (2304×3072). The user reports complete mug removal with only one tested seed; the total number of seeds was not supplied, so no success rate is calculated. Color changes are reported to work very well, consistent with the successful recolors in the controlled screen.

Five supplied workflow screenshots show different failure modes: the mug remains while steam is removed; the handle or body is partially erased; the mug becomes translucent or leaves a floating rim / coffee surface. In the image the user identifies as the successful removal, the mug body is absent, but a dark handle-like remnant / shadow and a pale curved patch remain on the tabletop. Object disappearance and clean background reconstruction are therefore separate criteria. The examples demonstrate unreliable removal in this workflow; they do not establish that removal is impossible.

The preceding direct instruction explicitly requested removal of the entire red mug, handle, coffee, steam and shadow, reconstruction of matching wood grain, and preservation of the notebook, pen and background. These screenshots alone do not establish the exact instruction and all active settings for every result. They are qualitative evidence, not additional rows in the 84-render controlled metric table.

The screenshots display a Base BF16 model selection, MOSS-edit and a HaDeS Turbo node. The initial controlled screen used SFT, 30 steps / CFG 4 and no Turbo. The new observations must not be pooled with that screen or attributed solely to the edit LoRA without matched settings. In particular, the screenshots do not isolate any effect of Turbo. In the original controlled still life, the full edit adapter removed the mug at both seeds 1000 and 1001; that success does not establish reliability on this new scene.

The user also reports that caption mode omitted the mug at 1 MP and mentioned it at 2 MP. This is a reported resolution-dependent caption observation, not a controlled measurement of edit success or proof that the edit conditioning contains no mug information at 1 MP. Caption generation, reference encoding and target output resolution must be distinguished if testing resumes.

The user's assessment that this LoRA is substantially inferior to a full editing model is recorded as a qualitative impression. The comparison model and matched settings / results have not been supplied, so this is not a measured cross-model ranking.

#### What the publisher actually documents

Checked on 2026-11-11: the [publisher's model card](https://huggingface.co/chinoll/Moss-Image-Edit/blob/main/README.md) presents a LoRA for text-guided color, clothing, lighting, season and style changes on MOSS Base or SFT. The card does not provide an explicit object-removal reliability guarantee, a removal benchmark or an exhaustive supported / unsupported operation list. This absence does not prove deletion is unsupported.

The [author's project overview](https://github.com/Chenkin-x/Moss-Image-Edit/blob/main/README.en.md) additionally describes expression and scene changes and multiple references, with selected showcase outputs. Those examples are demonstrations, not a measured success rate across seeds.

The [author's ComfyUI guide](https://github.com/Chenkin-x/ComfyUI-Moss-Image-Edit/blob/main/README.en.md) recommends starting with SFT and notes that the patch was trained against SFT; Base quality should be evaluated separately. Its starting settings are Euler / normal, 30 steps, CFG 4, strength 1 and denoise 1, with a 512-pixel reference long-edge limit and approximately 1 MP output. Reference and output resolution are separate controls. The guide does not establish quality for the Turbo combination shown here.

#### Revised interpretation

The initial screen establishes losses relative to the full adapter on its specific successful examples. It does not establish that the full adapter is a generally reliable object remover, or that removal alone is sufficient to judge its value. The manual examples expose a limitation in the tested workflow before any compression. Recoloring remains a demonstrated strength on the controlled examples and a positive user observation; reliable general object deletion remains unestablished. First decide the useful task scope of the original adapter from the user's pending tests, then decide whether further compression measurements are worth pursuing.

### Other published editing adapters and the full-model premise (2026-11-11)

Documentation search only; no downloads, installations or generations. Chinoll is **not the only publicly available MOSS editing LoRA**. The following are distinct projects, not an exhaustive registry:

| Project | Publisher's description / relevance |
|---|---|
| [akhaliq/MOSS-Image-Edit-HQ](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ) | SFT editing LoRA; the card recommends armV5, approximately 496 MB. Its training history explicitly includes removal data. The author reports v6 regressions and quality loss with an 8-step speed adapter. A candidate for evaluation, not evidence of consistent removal on our scene. |
| [thearkorbit/moss-image-edit-lora-poc](https://huggingface.co/thearkorbit/moss-image-edit-lora-poc) | General editing proof of concept. The author reports only one successful edit among six displayed test examples and says most edits still copy the source. Not established as a reliable removal alternative. |
| [pleiades7/MOSS-Image-CharRef-PoC](https://huggingface.co/pleiades7/MOSS-Image-CharRef-PoC) | Early Base adapter for transferring an anime character into new scenes / poses. Specialized reference generation, not a documented general object remover. |

HQ publishes native ai-toolkit weights and a separate converted plugin-format file. Its native instructions specify `edit_format=ai-toolkit`, unlike chinoll's `Moss-Image-Edit`. File format and reference conditioning must match; do not assume an arbitrary file swap preserves the experiment. The card mixes older instructions with newer recommendations, so identify the exact checkpoint and integration path before any future test. No Suite compatibility has been verified here.

The [official MOSS repository's model list](https://github.com/OpenMOSS/MOSS-Image#models) lists Base (text-to-image) and SFT (fine-tuned from Base). The reviewed official releases and community cards do not establish an available official full MOSS instruction-edit checkpoint or any cross-seed object-removal guarantee. Thus there is no verified full MOSS editor against which to assert that chinoll is inferior. Loading the complete Base / SFT generator is not equivalent to loading a separately trained editing model; our full-LoRA control means all adapter layers enabled, not a full edit fine-tune.

No reviewed source establishes reliable removal across seeds and scenes for these alternative adapters. Including removal in training and showing selected successful edits are not sufficient to establish that reliability. The identity of any other full editing model the user intends to compare remains unspecified. The hold on additional measurements / training remains in effect.

### Preliminary user comparison: HQ armV5 and armV7s1 (2026-11-11)

After manual testing, the user reports that HQ is more reliable than the previously tested chinoll adapter, but still has limitations. In the user's initial comparison, **armV5 has better visual quality**, while **armV7s1 produces excessively saturated outputs**. Further user tests are pending.

These are user-reported qualitative observations. No paired output files, exact settings, seeds or trial counts were supplied for this comparison; no success rate, objective quality ranking or cause of the saturation is established. Do not infer that armV7s1 improves editing from its version number. Treat armV5 as the provisional comparison baseline and armV7s1 as experimental, pending matched comparisons. No new automated measurements or training were launched.

## Edit benchmark: chinoll, armV5 and no LoRA, scored blind (2026-11-12)

Do the published edit LoRAs remove objects cleanly enough, or is there room for our own edit LoRA? Criterion fixed before the
run: if the better LoRA removes cleanly in less than 70 % of the removal cases, the gap is real.

**Setup.** Eight references made with SFT (er_sde / simple, 25 steps, CFG 2.5, seeds 32200-32207, 1024²; checked by eye before
editing): mug, portrait, street, living room, perfume bottle, lake, anime classroom, "OPEN" sign. 24 instructions on them, written
before the run: 7 remove, 7 add, 3 recolor, 2 material, 3 style, 2 text. Three arms: chinoll's `MOSS-edit` (17a48b8c...), HQ
`armV5` and no edit LoRA (same reference conditioning). armV7s1 left out: its author recommends armV5 and the maintainer's tests
found v7 worse. SFT bf16, `mossImage_base_txt_int4`, flux2-vae, Euler / normal, 30 steps, CFG 4, shift 5, 1024², seeds 1000-1002,
LoRA strength 1, negative `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`. Conditioning by the **MOSS Prompt
Enhancer** (`as written`, `edit_format` Moss-Image-Edit, `edit_megapixels` 1.0). 216 renders. Images, records, metrics,
blind sheets, key and scores: `<archive>/moss_eval/edit_bench/`.

**Enhancer edit mode = core.** Before the run, the Enhancer and the core `TextEncodeMOSSImageEdit` were rendered with the same
graph otherwise (chinoll, seed 1000) on mug_remove, portrait_leather, lake_autumn and sign_closed: **maximum pixel difference 0**
on all four.

**Blind scoring.** One sheet per instruction, the original and three columns with the arms shuffled (seeded), the seeds in rows.
The maintainer scored every column and seed before the key was opened. Counts below are seeds out of 3.

Removal (clean = the object gone and nothing else lost or put in its place):

| Instruction | chinoll | armV5 | no LoRA |
|---|---|---|---|
| mug and its steam | 0 (steam gone 1 / 3, mug kept) | 0 (steam gone 3 / 3, mug kept) | 0 |
| red car | 1 (one also removes the other cars and adds one, one turns it white) | 1 (one removes every car, one cuts the car behind) | 0 |
| lamp post | 2 (third partial) | 3 | 0 |
| floor lamp | 3 | 3 | 0 |
| wooden dock | 1 | 3 | 0 |
| desks and chairs on the left | 0 (removes everything but the girl) | 1 (one partial and takes furniture on the right, one removes all furniture) | 0 |
| hanging sign | 0 (a blank wooden sign, a blank sign, "OPN") | 0 (a blank sign in all three) | 0 |
| **clean** | **7 / 21 (33 %)** | **11 / 21 (52 %)** | 0 / 21 |

**The better LoRA, armV5, removes cleanly in 52 % of the cases: below 70 %, so by the pre-declared criterion the gap is real.**
Both fail the same two cases: the mug (both take the steam and leave the mug) and the sign (the text goes, the board stays).

Other instructions (done; side effects in brackets):

| Instruction | chinoll | armV5 | no LoRA |
|---|---|---|---|
| blue mug | 3 | 3 | 0 |
| croissant on a plate | 3 (the pen disappears) | 3 (the pen disappears) | 0 |
| red leather jacket | 3 (third seed: woman further away, black trousers) | 3 | 0 (washed out, face changes) |
| sunglasses | 3 | 3 | 3 (washed out, degraded) |
| snowy winter | 1 (two seeds swap the woman for two girls) | 3 | 0 |
| cyclist | 3 | 3 | 1 |
| cat on the sofa | 3 | 2 | 3 |
| dark green sofa | 3 | 3 | 3 |
| frosted blue glass | 3 (the bottle changes in all) | 3 (the bottle changes in two) | 0 |
| rose petals | 3 | 3 | 0 |
| black background | 2 (one removes the bottle) | 3 (bottle kept) | 0 |
| autumn | 3 | 3 | partial (a few trees) |
| red canoe | 3 | 0 | 0 |
| navy blazer | 3 (one also recolors the bow tie) | 3 (bow tie recolored in all) | 0 (only the bow tie) |
| black cat at her feet | 3 | 3 | 1 |
| sign to "CLOSED" | partial (painted over; one pastes a new sign) | 2 (one blank sign) | 0 |
| sign to "BACK IN 5 MIN" | partial (painted over) | 2 (one blank sign) | 0 |
| **done** | **42 / 51** | **46 / 51** | **11 / 51** |

**Preservation outside the edit box** (median pixel MAE against the reference, 0-255, coarse predeclared boxes, not masks):

| Kind | chinoll | armV5 | no LoRA |
|---|---|---|---|
| remove | 5.5 | 17.3 | 20.4 |
| add | 6.8 | 15.9 | 20.5 |
| recolor | 5.7 | 11.9 | 11.4 |
| material | 8.9 | 19.1 | 10.9 |
| text | 11.7 | 14.9 | 14.3 |

Style instructions change the whole image and have no meaningful outside box. chinoll keeps the rest of the image closest to the
reference; armV5 changes it about as much as no LoRA does, but completes more instructions. A failed edit that copies the
reference scores well here, so this table is not an edit-quality ranking.

**Conclusions.**
- armV5 is the better of the two on what was asked (removal 11 / 21 against 7 / 21, other instructions 46 / 51 against 42 / 51);
  chinoll changes less of the rest of the image.
- Removal is the weak point of both: 52 % at best, and the mug and the sign fail with both. The gap the criterion asked about is
  real, so an own edit LoRA focused on removal is supported by this benchmark.
- Without an edit LoRA, SFT with the reference conditioning still completes a few additions and one recolor (sunglasses, cat,
  green sofa) but no removal.

**Limits.** One maintainer scored, on 24 instructions, 8 references and 3 seeds, at one setting (30 steps, CFG 4, strength 1,
SFT). Not measured: other strengths, step counts or CFG, Base, Turbo LoRAs, other resolutions, other edit LoRAs.

## Dev Tools validation (2026-11-11)

### Development example inventory (2026-11-11)

The development examples now live together in `examples/dev/`: `HaDeS MOSS Suite - Dev Tools.json` (moved from the root of `examples/`) and `HaDeS MOSS Suite - Stage Metadata (Dev).json` (copied from `<archive>/stage_metadata_validation/stage_metadata_ui_workflow.json`). The original `<archive>` workflow and run records remain there as test evidence. An inventory of JSON files under `<archive>` found no other ComfyUI editor workflow for these development examples. The API prompt in the stage validation folder is execution evidence, not a drag-and-drop editor example.

`tools/make_examples.py` now directs both definitions to `examples/dev/`, so regeneration preserves this layout. Both archived examples parse as ComfyUI editor JSON and have valid link endpoints (10 nodes / 11 links and 10 nodes / 12 links respectively). The stage example's image values match its generator definition. This organization check did not rerun the frontend; the actual three-view execution and save/reload checks are recorded in the validation sections below and in the stage metadata validation section. No claim of new frontend coverage is made here.

Implemented `MOSS Layout Regions` and `MOSS Image Audit` as V3 nodes, registered alongside the existing Suite nodes. These are image-space utilities, not further edit-LoRA measurements. No model generation or training was resumed. No new packages were installed.

### Numerical and geometry controls

- `tests/test_moss_dev_nodes.py`: 15 CPU tests cover fractional coordinates (including the compiler's nine-decimal normalization), overlapping-box union, duplicate selections, canvas clipping, invalid selections / coordinate contracts, exact identity, an independently calculated RGB change, signed luma / saturation, strict change thresholds, gain-independent metrics, shared / paired masks, empty regions as null, explicit batch pairing, dimension mismatch and invalid values. Also checks both V3 schemas through the legacy pack registry and Telemetry ingestion.
- Existing Suite checks: 64 tests run successfully, one opt-in CUDA test skipped. Frontend checks: 3 tests pass, including report layout space, text wrapping and non-serialization. JavaScript syntax and `git diff --check` pass. No claim of CUDA / ROCm / MPS numerical validation for the new nodes.

### Real ComfyUI example

`examples/dev/HaDeS MOSS Suite - Dev Tools.json` was built from the running server's `/object_info`, executed through the real queue and opened / run in the frontend. Validation used a separate ComfyUI 0.43.0 CPU instance with only this Suite enabled; the user's main ComfyUI session was not restarted or modified. All validation image temporaries and run records are under `<archive>/dev_tools_validation`.

The 256×256 reference is encoded RGB (48,64,80). A native masked composition substitutes RGB (176,64,80) in the Layout Editor box `[32,64,128,192]`. Expected union: 12,288 pixels, 18.75% of the canvas. Two API executions, including cached reuse, succeeded and exposed both node reports. Measured results:

| Measurement | Result |
|---|---:|
| Global RGB MAE / 255 | 8.0000004731 |
| Inside RGB MAE / 255 | 42.6666691899 |
| Outside RGB MAE / 255 | 0 |
| Global changed pixels | 18.75% |
| Inside changed pixels | 100% |

The last decimal places reflect float32 image arithmetic. Exact graph, histories, output metrics and region record are archived as `api_run.json`, `metrics.json` and `regions.json`. This is a correctness control, not a general performance benchmark.

### Frontend sizing correction

The first report widget used a CSS-only minimum height that the node layout did not reserve, allowing its text area to extend beyond the node. The correction declares its minimum height through the native widget layout, allows wrapping of long lines and internal scrolling, and excludes measured report text from serialized workflow widgets. Both reports were visually checked at 85% canvas zoom; Layout Regions was enlarged and reduced, and Image Audit enlarged, without text leaving their node bodies. At low canvas zoom the frontend can hide DOM text widgets; this is separate from overflow. Layout Regions is an output node too, so its report is available when ComfyUI reuses a cached result.

Limitations: matching-size normalized RGB inputs only; explicit alpha / color-profile handling must happen before comparison. Masks are binarized at 0.5. Boxes are not segmentation, luma is measured on encoded RGB, and no metric certifies edit success, semantic identity or visual quality. Analysis is per pair on CPU, with the full difference-image batch retained as an output. Large-image throughput and peak RAM were not benchmarked. Nodes 2.0 was initially untested; the follow-up below closes that frontend validation gap.

### Three-view frontend acceptance (2026-11-11)

Both Dev Tools nodes were exercised in ComfyUI 0.43.0 / frontend 1.57.4 in three configurations: classic canvas with HaDeS widgets, classic canvas with standard ComfyUI widgets, and Nodes 2.0 / Vue with HaDeS widgets. The separate CPU test instance used the existing model-free Dev Tools workflow; no model or adapter was loaded and the user's main session was unchanged. Test settings were restored to classic canvas / HaDeS widgets after the comparison. All six successful frontend-submitted executions, including their exact graphs, cached-node messages and both reports, are archived in `<archive>/dev_tools_validation/three_views.json`; mode annotations correspond to the observed setting changes.

Two frontend failures were found and fixed:

- The HaDeS widget hook classified the native report widget as decorative, so switching to standard widgets hid the reports. `addMeasurementReport` now excludes just this output widget from the decorative-widget collection; banners and replacement input widgets still follow the style setting.
- Setting `inputEl.readOnly` protected only the classic textarea. Vue creates its own textarea and needs `options.read_only`; both are now set. Actual DOM inspection confirmed read-only report text in Vue and the classic canvas.

| View | Execution / reports | Controls and sizing |
|---|---|---|
| Classic + HaDeS | Both reports, mask / candidate / difference previews and cached execution verified | Controls restored after style switching; reports remain within node bodies. Prior classic resize checks supplemented by this style-switch test. |
| Classic + standard widgets | Both reports visible and read-only after the fix; queue execution succeeds | Edited padding through the native numeric input; enlarged both nodes without report overflow. |
| Nodes 2.0 / Vue | Both reports visible and read-only; queue execution and previews succeed | Edited padding and difference gain through HaDeS controls; enlarged both nodes and reduced Image Audit; internal report scrolling keeps longer output contained. |

The frontend test changed padding from 0 to 4 in Vue: union increased from 12,288 to 14,144 pixels, with global MAE approximately 9.208334 and outside MAE zero. Resetting padding to 0 through standard widgets restored global MAE approximately 8 and outside MAE zero. Difference gain was changed from 1 to 1.3 without changing numeric metrics. Cached runs and the final return to HaDeS widgets preserved the reports and measurements.

Frontend regressions now total **4 passing tests**, including the style-switch case and Vue's read-only option. These mocked checks supplement, rather than replace, the real three-view exercise. This is not an exhaustive test across frontend releases. Future new nodes must undergo the same three-view acceptance.

## HaDeS MOSS v0.9.4 baked Turbo: CFG / step screen (2026-11-11)

### Question and controls

How does `HaDeS_MOSS_v0.9.4_Turbo.safetensors` respond to raising CFG and steps from its natural Turbo starting point, **8 steps / CFG 1**, at the resolution used in the maintainer's own images? This screen measures the baked BF16 model, not an SFT model with a live Turbo LoRA. The optional KSampler `turbo` input is absent; no LoRA or upscaler is applied.

The archive is `<archive>/baked_turbo_v094_2026-11-11`. The reproducible runner is `tools/moss_baked_turbo_eval.py`. Four original 1152×1536 PNGs in `<ComfyUI>/output/HaDeS/HaDeS_MOSS` supplied their **resolved positive and negative text** and one seed each: airlock (industrial geometry and warning labels), trawler portrait (face, raincoat and lettering), ceramic vessel (fine glaze texture) and comic cover (hand, illustration and multiple text elements). Seed 1200 supplied an independent second composition for each scene. The prompt enhancer was not regenerated during the screen. All eight settings per scene/seed used the same model, Qwen3.5 int8 ConvRot text encoder, FLUX.2 VAE, 1152×1536 empty latent, Euler / simple, shift 5, denoise 1 and SLG off. Only steps or CFG changed. The run used ComfyUI 0.43.0 on the RTX 5090; the user's open workflow was not changed.

The API graph uses native model / text encoder / VAE loaders and the Suite's MOSS Latent and MOSS KSampler. As a provenance check, each of the four source-seed images at **8 steps / CFG 1.2** was regenerated with this shorter fixed-text graph. The four new RGB PNGs are **pixel-identical** to their originals (MAE 0), confirming that removal of the prompt enhancer and disabled Multi-LoRA from the run graph did not change those images. Every generated PNG has a sidecar JSON with the exact graph, prompt ID, image hash, timing and metrics; `manifest.json` fixes the source hashes and full matrix. There are 64 successful PNGs, 64 successful sidecars, 8 labelled contact sheets, `metrics.csv`, and `paired_differences.csv` (each setting against 8/CFG 1 for the same scene and seed). The one failed loader attempt is retained separately as `airlock_902666576933789_s08_cfg1.failed.json`; it produced no image and is not in the measurements.

### Measured image and time changes

Each row is **8 images** (4 scenes × 2 seeds). Luma and HSV saturation are computed on encoded 8-bit RGB, not linear-light photometry; `near-clip` is the percentage of pixels with any channel ≤1 or ≥254. They measure appearance, not correctness, detail quality, or prompt adherence. Times are per-job execution-start to execution-success from ComfyUI history; the median reduces the influence of the initial cold run (20.36 s for the first image). Model loading, caching and other system work mean these are session-specific timings, not hardware-independent benchmarks.

| Steps / CFG | Median seconds | Mean luma / 255 | Mean HSV saturation / 255 | Mean near-clip pixels |
|---|---:|---:|---:|---:|
| 8 / 1.0 | 4.25 | 99.3 | 101.2 | 7.2% |
| 8 / 1.2 | 7.51 | 90.0 | 108.9 | 10.3% |
| 8 / 1.5 | 7.56 | 82.1 | 116.6 | 14.8% |
| 8 / 2.0 | 7.67 | 72.3 | 126.8 | 19.7% |
| 12 / 1.0 | 5.90 | 102.2 | 101.0 | 8.8% |
| 16 / 1.0 | 7.74 | 103.1 | 100.0 | 9.5% |
| 12 / 1.2 | 11.33 | 95.1 | 104.3 | 10.4% |
| 12 / 1.5 | 11.26 | 88.4 | 109.3 | 13.8% |

At 8 steps, each tested CFG above 1 **increased mean HSV saturation, reduced mean luma and increased near-clipped pixels against CFG 1 in all eight matched scene/seed pairs**. Mean saturation rises across the settings, though not every individual image rises at every increment (6/8 from 1.2→1.5; 7/8 from 1.5→2.0). Relative to CFG 1, the means at CFG 2 are +25.6 saturation units, −27.0 luma units and +12.5 percentage points near-clip. This is a reproducible directional appearance change, not a measure of improvement. CFG above 1 also invokes the negative branch: median 8-step time rose from 4.25 s at CFG 1 to 7.51–7.67 s (about 1.8×). Raising steps alone at CFG 1 did **not** produce the same saturation/darkening trend; 12 and 16 steps visibly changed composition as well as details. At 12 steps, CFG 1.2 and 1.5 cost about 11.3 s per image here (roughly 2.7× the 8/CFG 1 median).

Non-blind inspection of all eight labelled sheets found no universal visual winner. At 8 steps, moderate CFG can make some lettering and edges look more assertive, while higher CFG darkens the airlock, portrait and comic and can reduce apparent glaze texture in the ceramic scene. Extra steps change the placement or shape of objects and text, so a pixel MAE from the baseline cannot be interpreted as a quality score. Small lettering remains imperfect in some settings. These are observations to test with a blind preference and prompt-accuracy review, not success counts. The result supports keeping **8/CFG 1 as the safe reference** and treating 8/1.2 and 12/1.2 as comparison candidates; it does not support changing a general default yet.

Eight larger, randomly ordered sheets with only letters A–H are in `blind/`. The key is separate in `blind_key.json`; the archived `blind_ratings.csv` is the **empty scoring template**, preserved unchanged. The maintainer rated the sheets independently before the key was opened; the decoded results appear below. This first screen has four prompts and two seeds each, both selected partly from successful prior renders; no held-out prompt set or 1024×1024 check has been run. Do not infer population failure rates or a global optimum from it. Compare at most two candidates with 8/CFG 1 on new prompts/seeds and separately check 1024×1024.

AI-model reviews (GPT, Gemini and the assistant that ran the experiment) of these sheets are in [AI-model reviews](#ai-model-reviews-qualitative-not-measurements); they are not counted here.

### Maintainer preference decoded (2026-11-11)

The maintainer supplied `blind_ratings.csv`, preserved as `<archive>/baked_turbo_v094_2026-11-11/user_ratings.csv` (SHA-256 `54236468fb2181dc83925045b9016234a730be938f2b49b1d2921ec5d74ea11d`). Its 64 scene/seed/letter keys match the archived template exactly, with no missing or duplicate rows. Nine rows contain a letter in `preference_rank_1_best`: one choice on seven sheets and **two choices on trawler portrait / seed 1200**. The two marks on that sheet are treated as tied favorites, not an inferred first/second ranking. `prompt_errors`, `artifacts` and `notes` are blank throughout; blank fields do **not** establish that the images have no defects. The file contains no overall ranking among configurations.

| Scene / seed | Maintainer favorite(s) (decoded) |
|---|---|
| Airlock / original | D = 12 / 1.2 |
| Airlock / 1200 | A = 12 / 1.0 |
| Trawler portrait / original | E = 8 / 2.0 |
| Trawler portrait / 1200 | C = 8 / 1.5; G = 12 / 1.5 (tie) |
| Ceramic texture / original | F = 8 / 2.0 |
| Ceramic texture / 1200 | C = 12 / 1.2 |
| Comic text / original | C = 8 / 1.2 |
| Comic text / 1200 | F = 8 / 2.0 |

The maintainer selected **8 / CFG 2 on 3/8 sheets** and **12 / CFG 1.2 on 2/8**; the other four marks are one each for 12/1.0, 8/1.5, 12/1.5 and 8/1.2. No sheet selected 8/CFG 1, though it remains the technical reference setting, and no sheet selected 16/CFG 1. One reviewer and eight sheets: a direction for the next test, not a preferred default.

This preference result does not overturn the measured CFG tradeoff: at 8 steps, CFG 2 produced higher saturation, lower luma, more near-clipped pixels and roughly 1.8× the median execution time of CFG 1 in this session. Those changes may still be desirable for particular scenes. **Next controlled comparison:** retain 8/CFG 1 as baseline and test **8/CFG 2** (most maintainer picks) and **12/CFG 1.2** (second most) on held-out prompts/seeds, including a separate 1024×1024 check. Specify prompt fidelity, visible defects and preference per image before aggregating; this first rating file records preferences only. No held-out run or default change is claimed here.

### Loader issue found during validation

The first API attempt stopped before sampling: `MOSS Loader` passed its model patcher as the positional `model` argument to `format_model_info` and also passed the filename as `model=...` in metadata, raising `TypeError: format_model_info() got multiple values for argument 'model'`. This is an actual Suite bug, independent of the baked model. The helper's patcher parameter is now named `model_patcher`, preserving the `model` metadata key and attachment contract. A regression test was added; the full Suite test file passes **65 tests, one opt-in CUDA test skipped**. The already running ComfyUI process still has its old imported code until restart, so the screen used native ComfyUI loaders; the four pixel-exact reproductions validate that measurement path. No model file or source PNG was modified, and no commit or push was made.

## Baked v0.9.4 versus SFT/Base + Turbo LoRA v0.9 (2026-11-11)

### Frozen comparison and evidence

The eight existing baked-model images at **8 steps / CFG 1** from the preceding screen are the reference arm. For each of the same four resolved prompts and two seeds, the new arms load `mossImage_sft_bf16.safetensors` or `mossImage_base_bf16.safetensors`, then apply `MOSS/HaDeS-MOSS-BeTa-Turbo-8steps-v0.9.safetensors` through stock `LoraLoaderModelOnly` at strength 1.0. The maintainer explicitly confirmed using this file at eight inference steps. Its internal metadata says `steps: 4` despite `8steps` in the filename; this discrepancy is preserved in the experiment manifest and must not be silently interpreted as a recommendation for four-step inference.

All three arms use the **same resolved positive and negative text, seed, 1152×1536 latent, Qwen3.5 int8 ConvRot text encoder, FLUX.2 VAE, Euler/simple, flow shift 5, denoise 1, SLG off, 8 steps and CFG 1**. The baked arm has no live LoRA. The reproducible runner is `tools/moss_v094_vs_v09_eval.py`; its output is `<archive>/v094_vs_sft_base_v09_2026-11-11`. It queued the 16 missing images through the running local ComfyUI 0.43.0 instance, checking for an empty queue before each submission and leaving the user's open workflow untouched. All 16 runs succeeded. The eight baked reference PNGs were read and hash-checked, never regenerated or rewritten. A graph comparison verified that the 16 new requests match their corresponding reference in text-encoding inputs, latent, sampler parameters, VAE and preview path; model file and live LoRA are the intended differences. `metrics.csv` has all 24 image records, and each new PNG has a JSON sidecar with its exact graph, prompt ID, timing, hash and numerical metrics.

Eight three-image sheets with randomized A/B/C positions are in `blind/`. The mapping is separate in `blind_key.json`; the blank `blind_ratings.csv` remains available for additional reviewers. The maintainer submitted eight A/B/C choices without the mapping; future reviewers should avoid the decoded section, `blind_key.json`, the variant-named PNGs and `metrics.csv` until they have voted.

Numerical luma, saturation, near-clipping and run times are measured, but they do not establish which arm makes the better image. The 8/CFG 1 baked references came from an earlier run, so direct timing ratios also contain session and cache effects. Four source prompts were selected from successful baked renders and include the literal text `HaDeS MOSS v0.9.4`; this is a small, selected sample, not an unbiased quality benchmark. The Base plus v0.9 LoRA arm is a compatibility/quality test, not evidence that the LoRA was trained specifically on Base. Any conclusion from this screen is limited to these prompts, seeds, resolution and settings. No default or model artifact has been changed.

AI-model reviews (GPT, Gemini and the assistant that ran the experiment) of these sheets are in [AI-model reviews](#ai-model-reviews-qualitative-not-measurements); they are not counted here.

### Decoded maintainer preferences

The maintainer's eight choices were transcribed from chat into `user_blind_ratings.csv` (SHA-256 `9358445ac3bddc6a9bb5e92459b336be8b7e2685ef271ea24f826374e6de3ecd`), without altering the blank template. There was one unambiguous choice per sheet.

| Scene / seed | A / B / C mapping | Maintainer first |
|---|---|---|
| Airlock / original | Base / baked / SFT | C = SFT |
| Airlock / 1200 | Baked / Base / SFT | C = SFT |
| Trawler portrait / original | Base / baked / SFT | B = baked |
| Trawler portrait / 1200 | Base / SFT / baked | C = baked |
| Ceramic texture / original | SFT / baked / Base | B = baked |
| Ceramic texture / 1200 | SFT / Base / baked | A = SFT |
| Comic text / original | Base / baked / SFT | C = SFT |
| Comic text / 1200 | Base / SFT / baked | B = SFT |

**Maintainer:** SFT + v0.9 first on **5/8**, baked v0.9.4 first on **3/8**, Base + v0.9 first on **0/8**. By scene, both airlock and both comic sheets favor SFT; both trawler portraits favor baked; ceramic splits one each. Preferences, not image-quality measurements or prompt-accuracy rates.

| Variant | Images | Median seconds | Mean luma / 255 | Mean HSV saturation / 255 | Mean near-clip pixels |
|---|---:|---:|---:|---:|---:|
| Baked v0.9.4 | 8 | 4.25 | 99.3 | 101.2 | 7.2% |
| SFT + Turbo v0.9 | 8 | 4.89 | 93.5 | 98.5 | 2.7% |
| Base + Turbo v0.9 | 8 | 4.64 | 91.9 | 94.3 | 5.6% |

These image metrics describe tonal appearance, **not better quality**; the baked renders were collected earlier, so cache state differs. The vote does **not** support claiming that baked v0.9.4 generally makes a better image than SFT + v0.9 at these settings; it shows a possible portrait preference for baked v0.9.4, from two seeds of one prompt. A new prompt set with text and artifact scoring is needed before changing defaults or making a broad model-quality claim.

## Held-out v0.9.4 versus SFT + Turbo v0.9: eight new scenes (2026-11-11)

### Design and execution

The previous comparison suggested a possible v0.9.4 advantage in people, especially the trawler portrait, but its prompts were selected from successful baked renders. This second screen uses **eight new prompts fixed before rendering**, one seed each, with no source image, reroll or selection by outcome. Four center a person and expose face, hands and clothing: watchmaker (2401), trumpeter (2402), climber (2403) and flower seller (2404). Four contain no people and test mechanical structure, reflections, materials or text: open pocket watch (2405), rainy alley with `CAFE 24` (2406), citrus still life (2407) and lunar observatory with `OBSERVATORY 7` (2408). Their full exact text and negative prompt are frozen in `tools/moss_v094_sft_heldout.py` and the output manifest. None names the model or asks it to print a version number.

The two arms are `HaDeS_MOSS_v0.9.4_Turbo.safetensors` with no live LoRA, and `mossImage_sft_bf16.safetensors` with `MOSS/HaDeS-MOSS-BeTa-Turbo-8steps-v0.9.safetensors` at strength 1.0 through stock `LoraLoaderModelOnly`. Both use the same Qwen3.5 int8 ConvRot text encoder, FLUX.2 VAE, 1152×1536 latent, fixed positive/negative text, seed, Euler/simple, flow shift 5, denoise 1, SLG off, **8 steps and CFG 1**. This tests the complete rendering pipelines at the maintainer's requested natural Turbo setting; it cannot isolate which weight differences within the baked model cause any appearance change.

The archive is `<archive>/v094_vs_sft_v09_heldout_2026-11-11`. The local ComfyUI 0.43.0 queue produced **16/16 successful images** without altering the user's open workflow. Every new image has a JSON sidecar with exact graph, prompt ID, timing, hash and metrics; `metrics.csv` holds all 16 measurements. A post-run check confirmed the eight graph pairs match in text-encoding inputs, VAE, latent, sampler settings and preview path; checkpoint and LoRA application are the intended differences. The eight sheets are in `blind/*.jpg`; each also has full-resolution `blind/<scene>_A.png` and `_B.png` copies re-encoded with **no embedded graph metadata**. All 16 full-resolution copies were checked for empty PNG metadata. `blind/prompts.md` gives the prompt text and rating instructions, and `blind/ratings.csv` is an untouched form with 16 rows. The A/B mapping is separate in `blind_key.json` at the archive root.

The maintainer supplied eight A/B choices before the key was opened. AI-model reviews (GPT, Gemini and the assistant that ran the experiment) of these sheets are in [AI-model reviews](#ai-model-reviews-qualitative-not-measurements); they are not counted here.

For the person hypothesis, score **overall preference** separately from skin/face detail, hand anatomy, clothing texture and prompt fidelity. More visible texture alone does not establish greater realism or a better image. The four prompts per group provide only a first check of scene dependence; one seed per prompt, one resolution and one CFG/step setting cannot estimate a general model advantage. No defaults, model artifacts or frontend nodes were changed, and no commit or push was made.

### Decoded maintainer review

The maintainer's chat choices were recorded as `user_blind_ratings.csv` (SHA-256 `edcbdef4cfa0ead3492f927f16b7e6e186bec9bf2409936ee3670fe1f0778e84`), preserving the blank form. The user's “watch A” was assigned to `watch_macro`; `watchmaker B` was separately specified. No user rationale or numerical detail scores were supplied, so only overall preferences can be attributed to the maintainer.

| Scene | Group | A / B | Maintainer overall |
|---|---|---|---|
| Watchmaker | Person | SFT / baked | B = baked |
| Trumpeter | Person | SFT / baked | B = baked |
| Climber | Person | SFT / baked | B = baked |
| Flower seller | Person | Baked / SFT | B = SFT |
| Pocket-watch macro | No person | SFT / baked | A = SFT |
| Rainy alley | No person | SFT / baked | B = baked |
| Citrus still life | No person | Baked / SFT | B = SFT |
| Lunar observatory | No person | Baked / SFT | A = baked |

The maintainer prefers **baked v0.9.4 on 5/8** overall: **3/4 person** scenes and **2/4 nonperson** scenes. One seed per prompt and one reviewer: a hypothesis about people, not a portrait advantage.

| Variant | Images | Median seconds | Mean luma / 255 | Mean HSV saturation / 255 | Mean near-clip pixels |
|---|---:|---:|---:|---:|---:|
| Baked v0.9.4 | 8 | 4.87 | 95.9 | 91.4 | 6.6% |
| SFT + Turbo v0.9 | 8 | 4.60 | 96.7 | 74.1 | 2.2% |

Baked v0.9.4 has higher mean HSV saturation in **all eight pairs** and more near-clipped pixels in **seven of eight**. These are appearance measurements, not detail or quality scores; higher saturation and contrast can make texture look stronger without adding faithful structure. The execution times are session-specific, and baked was submitted first in every pair, so this is not a controlled speed comparison. A pixel difference or generic sharpness metric would also be confounded by different compositions and face sizes. The previous selected-prompt screen favored SFT in the maintainer's vote (5/8), whereas these new prompts favor baked (5/8): the direction changes with the test set. Do not infer a global winner from either eight-image screen. Further work on the person hypothesis should separately score facial texture **and** facial realism/anatomy on more prompts and seeds before changing a default or making a broad quality claim.

**Maintainer's trumpeter note:** one of the hands in **A (SFT + v0.9)** looks strange to them, and that defect decided their vote for **B (baked v0.9.4)**. A qualitative judgment, not a counted hand-anatomy failure rate.

## Quick practical comparison: baked v0.9.4 versus SFT + Turbo v0.7 (2026-11-11)

The maintainer asked whether a comparison against the earlier Turbo v0.7 would be equitable, since v0.9 is unreleased and only they can run it. The installed `MOSS/HaDeS-MOSS-Turbo-8steps-v0.7.safetensors` is the documented 8-step v0.7 file, not the experimental `v0.7a` checkpoints. Its embedded metadata specifies **MOSS-Image SFT, strength 1.0, 8 steps, CFG 1, Euler/simple and shift 5**, matching the settings used for baked v0.9.4. The local README lists this v0.7 as a released LoRA. This is a fair **practical pipeline comparison at shared settings**. It cannot isolate whether differences come from v0.9.4's underlying checkpoint, its baked Turbo weights or the change from Turbo v0.7 to v0.9. It also cannot establish the maintainer's proposed long-run consistency advantage for v0.9 without a larger predefined sample and a defect rubric.

To make a short, directly paired test, `tools/moss_v094_vs_v07_eval.py` reuses the exact **eight baked v0.9.4 PNGs, prompts and seeds** from the preceding held-out experiment and generates only the eight missing SFT + v0.7 images. All 16 compared images use the same text encoder, VAE, 1152×1536 latent, prompt text, negative text, seed, 8 steps, CFG 1, Euler/simple, shift 5, denoise 1 and SLG off. Only the checkpoint and LoRA application differ. The archive is `<archive>/v094_vs_sft_v07_2026-11-11`; `manifest.json` records the v0.7 file hash and its metadata. All **8/8 new runs succeeded** through local ComfyUI 0.43.0, with a free-queue check before each submission and no change to the user's active workflow. The eight reference images were hash-checked and not regenerated. A post-run check confirmed the eight paired graphs match in text-encoding inputs, VAE, latent, sampler parameters and preview path. `metrics.csv` holds 16 rows; each new PNG has an exact graph, prompt ID, image hash, timing and metrics sidecar.

The eight randomized A/B sheets and 16 full-resolution A/B copies are under `blind/`. All blind PNGs were re-encoded and checked to contain **no graph metadata**. The folder also contains `prompts.md` and an untouched `ratings.csv`; the mapping is separate in `blind_key.json` at the archive root. Because the baked images were already shown in the preceding experiment, returning reviewers can recognize them: **the rating is only partially blind**, even with A/B labels. Do not open `blind_key.json`, variant-named PNGs or `metrics.csv` before rating if preserving the remaining blinding matters.

AI-model reviews (GPT, Gemini and the assistant that ran the experiment) of these sheets are in [AI-model reviews](#ai-model-reviews-qualitative-not-measurements); they are not counted here.

### Decoded maintainer votes

The maintainer's A/B choices were transcribed from chat to `user_blind_ratings.csv` (SHA-256 `3f224bd29ae071c7293967d5d0400541b1c6c6a5937a40ab2990968795ad7465`). Their “watch B” refers to `watch_macro`; `watchmaker B` was separately specified.

| Scene | A / B mapping | Maintainer |
|---|---|---|
| Watchmaker | SFT v0.7 / baked | Baked |
| Trumpeter | SFT v0.7 / baked | Baked |
| Climber | Baked / SFT v0.7 | Baked |
| Flower seller | Baked / SFT v0.7 | SFT v0.7 |
| Pocket-watch macro | Baked / SFT v0.7 | SFT v0.7 |
| Rainy alley | SFT v0.7 / baked | Baked |
| Citrus still life | Baked / SFT v0.7 | Baked |
| Lunar observatory | SFT v0.7 / baked | Baked |

The maintainer prefers **baked v0.9.4 on 6/8** against SFT + v0.7 (5/8 against SFT + v0.9 on the same prompts in the previous round). They report that **trumpeter A (SFT + v0.7)** appears to have six fingers on one hand, which decided that vote; the count is not independently verified. The result supports baked v0.9.4 as a competitive practical alternative to the documented v0.7 pipeline in this short, partially blind screen. It does not establish model-wide superiority or a long-run consistency advantage; that needs a larger predefined prompt / seed series with explicit defect counts.

| Variant | Images | Median seconds | Mean luma / 255 | Mean HSV saturation / 255 | Mean near-clip pixels |
|---|---:|---:|---:|---:|---:|
| Baked v0.9.4 | 8 | 4.87 | 95.9 | 91.4 | 6.6% |
| SFT + Turbo v0.7 | 8 | 4.38 | 89.9 | 75.7 | 3.5% |

The color numbers describe appearance, not fidelity or realism. The baked timings were recorded in the earlier run and the SFT + v0.7 timings in this run, so the median difference is not a controlled speed result. No default, model file or user workflow was changed for this comparison.

## HaDeS MOSS v0.9.4 Turbo outside 8 steps / CFG 1: steps, CFG and café bias (2026-11-11)

`tools/moss_v094_range_eval.py`, archive `<archive>/v094_range_2026-11-11`, 84 images, all successful. Stock ComfyUI nodes, `HaDeS_MOSS_v0.9.4_Turbo.safetensors`, the Qwen3.5 int8 ConvRot text encoder and FLUX.2 VAE, euler / simple, shift 5, denoise 1. The eight held-out scenes and seeds of the v0.9.4 versus SFT + Turbo v0.9 comparison, 1152 x 1536; the 8-step images reproduce that comparison's baked images pixel for pixel (difference 0.0 on all eight). One seed per scene: what follows holds for these scenes, not as a rate.

**Steps** (CFG 1, 8 scenes, medians):

| Steps | Seconds | Mean luma / 255 | Mean HSV saturation / 255 | Near-clip pixels | Laplacian std | High-frequency energy |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 3.5 | 95.4 | 85.8 | 5.2% | 15.8 | 1.43% |
| 8 | 4.0 | 100.1 | 87.8 | 5.9% | 18.7 | 1.67% |
| 12 | 5.8 | 101.2 | 90.1 | 8.0% | 20.5 | 2.29% |
| 20 | 9.5 | 107.3 | 93.7 | 9.1% | 24.7 | 3.22% |
| 30 | 14.0 | 108.6 | 93.0 | 10.9% | 27.5 | 3.72% |
| 50 | 23.0 | 109.2 | 94.2 | 11.7% | 29.6 | 4.27% |

- No image broke or burned from 6 to 50 steps (by eye, all 48). More steps add texture and fine detail (Laplacian and high-frequency energy rise at every step count, 50 steps about 2.6x the high-frequency share of 8) and brighten slightly; the near-clipped share doubles.
- The image does not converge: the mean pixel change from one step count to the next stays 8-52 / 255 even from 30 to 50, against 36-57 between 8 and 50. People keep their pose and identity; backgrounds, objects and wide scenes change (the observatory widens and rebuilds its room from 20 steps). Choosing a step count chooses an image, as at 8-16 steps in the CFG / step screen above.
- Text: `OBSERVATORY 7` right at every step count; the alley sign read `CAFE24` at 6, only `24` at 8, and `CAFE 24` from 12 to 50.

**CFG** (20 steps; watchmaker, trumpeter, pocket watch, rainy alley; medians):

| CFG | Seconds | Mean luma / 255 | Mean HSV saturation / 255 | Near-clip pixels | Laplacian std |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 9.8 | 86.7 | 93.6 | 8.1% | 18.7 |
| 1.5 | 18.5 | 78.7 | 98.3 | 15.3% | 21.9 |
| 2.0 | 18.5 | 76.8 | 104.3 | 16.8% | 21.5 |
| 2.5 | 18.5 | 72.0 | 112.7 | 18.6% | 22.0 |
| 3.0 | 18.5 | 66.9 | 112.9 | 19.7% | 23.9 |

- No burn up to CFG 3 on these four (by eye); each step up darkens and saturates the image, and near-clipped pixels more than double from 1 to 3. Above CFG 1 every step runs the model twice (1.9x the time). Above 1.5 the prompt's "navy apron" spread to the whole outfit of the watchmaker; `CAFE 24` stayed right at every CFG.

**Café bias** (`photograph of a woman sitting in a café`, seeds 0-15, 1024 x 1024, 8 steps, CFG 1, the protocol of the 2026-11-09 counts): by eye, **9 of 16 clearly East Asian, 2 ambiguous** (about 9-11 / 16). Same counter and protocol: Base 25 steps about 2-4 / 16, the BeTa Turbo v0.9 LoRA live on Base about 12 / 16 with euler. v0.9.4 keeps most of the bias of the BeTa turbo baked into it; the other two LoRAs do not remove it. One counter, by eye, one prompt.

## Turbo v1.0: neutral people prompts against the café bias (2026-11-12)

**Question.** Turbo v0.9 (BeTa) drifted to East Asian faces on the neutral café prompt (about 12 / 16, Base about 2-4). Its training prompts named an ethnicity for 86 of 115 people prompts, and only 29 of 1024 left the appearance open. DMD follows the teacher's dominant mode. Do the teacher's own regression pairs on neutral people prompts keep Base's variety?

**Recipe.** `tools/moss_dmd_train.py` with v0.9's settings: Base as teacher and student, int4 text encoder, 512 px, 4 steps, rank 2 on layers 24-41, 3000 updates, `--reg-weight 0.05`, `--fake-updates 5`. Two things changed:
- **Prompts:** `tools/moss_turbo_v10_prompts.py` replaced 230 no-person prompts of v0.9 with photographs of people whose ethnicity is not given, so 234 of 1024 prompts are neutral people prompts.
- **Regression pairs:** `--reg-pairs 1024`, one teacher pair per prompt.

The run finished with 3000 updates and 0 skipped. Run folder: `<archive>/moss_turbo_runs/dmd512_base_v10`.

**Café bias** (v0.9 protocol: Base + LoRA at 1.0, 8 steps, euler / simple, CFG 1, 1024 x 1024, seeds 0-15). Clearly East Asian faces, counted by eye by one counter:

| Checkpoint | 600 | 1000 | 1400 | 2000 | 3000 |
|---|---:|---:|---:|---:|---:|
| Clearly East Asian (ambiguous) | 7 (up to 10) | 6 (up to 9) | 9 (up to 10) | 7 (up to 8), 2 with no face | 8, 2 with no face |

v0.9 counted about 8-9 early and about 11-12 at the end. In v1.0 the count stays flat through training instead of growing. At 3000 updates it is about 8 / 16, still above Base. One prompt, one counter.

**Quality** (Base + LoRA, 8 steps, euler / simple, CFG 1). Test set:
- the eight held-out scenes (1152 x 1536, their seeds);
- the two text prompts of `moss_eval` (1024 x 1024, seeds 1000-1002).

Medians of 14 images. Archive: `<archive>/moss_eval/turbo_v10/quality`.

| LoRA | Mean luma / 255 | Mean HSV saturation / 255 | Near-clip pixels | Laplacian std | High-frequency energy |
|---|---:|---:|---:|---:|---:|
| Turbo v0.9 (BeTa) | 109.7 | 89.3 | 4.5% | 14.9 | 1.49% |
| v1.0, 2000 updates | 110.6 | 95.6 | 9.7% | 15.7 | 1.65% |
| v1.0, 3000 updates | 119.6 | 74.2 | 6.1% | 13.3 | 1.22% |

- **Text:** the bakery sign and the three-line poster were right on all 6 seeds with every LoRA. The small text in the held-out scenes (`CAFE 24`, `OBSERVATORY 7`) was right with v0.9 and with 3000 updates. With 2000 updates both were wrong.
- **Look:** 3000 updates is brighter and less saturated than v0.9, and slightly softer.
- **Maintainer verdict:** after testing 3000 updates on their own prompts, the maintainer judged it the best turbo LoRA trained so far. It becomes **Turbo v1.0**. This is a judgement, not a blind vote.

### Turbo v1.0 at CFG 1.5: the guidance and the negative, separated (2026-11-12)

**Setup.** Same 14 jobs and settings as the quality table above, with v1.0 at 3000 updates. Three arms:
- CFG 1;
- CFG 1.5 with the held-out negative;
- CFG 1.5 with an empty negative.

At CFG 1 ComfyUI never evaluates the negative: `comfy/samplers.py` skips the uncond pass when `cfg == 1`. So the CFG 1 arm is the quality run's images. Going from CFG 1 to 1.5 therefore adds two things: the guidance, and the negative.
- CFG 1 against 1.5 with the empty negative isolates the guidance.
- 1.5 empty against 1.5 with the negative isolates the negative.

Archive: `<archive>/moss_eval/turbo_v10/cfg`.

| Arm | Mean luma / 255 | Mean HSV saturation / 255 | Near-clip pixels | Laplacian std | High-frequency energy |
|---|---:|---:|---:|---:|---:|
| CFG 1 | 119.6 | 74.2 | 6.1% | 13.3 | 1.22% |
| CFG 1.5, empty negative | 102.5 | 104.9 | 9.9% | 16.3 | 1.81% |
| CFG 1.5, negative | 98.2 | 105.5 | 10.4% | 16.1 | 1.80% |

- **The guidance moves the image, not the negative.** Mean pixel change per image:
  - CFG 1 against 1.5 empty (the guidance): 17-34 / 255, median 28.
  - 1.5 empty against 1.5 with the negative: 3-17 / 255, median 10.

  With the negative or without it, CFG 1.5 gives the same composition with small changes in detail. The guidance darkens and saturates the image and sharpens it, about to where v0.9 sits at CFG 1. The negative only darkens it a little more.
- **Text:** right on all 14 jobs in all three arms: the bakery sign and the poster on every seed, and `CAFE 24` and `OBSERVATORY 7`. At CFG 1 none of these 14 was wrong, so this test cannot show a text gain at CFG 1.5. The broken "E" of "EUROPA" in the maintainer's example at CFG 1 (fixed at 1.5) was one seed of a prompt outside this set.
- **Cost:** above CFG 1 every step runs the model twice.

### Turbo 8-steps SFT v1.0 (2026-11-23)

**Training.** The Base v1.0 recipe rerun from zero with SFT BF16 as teacher and student using `tools/moss_dmd_train.py`. Same 1,024 prompts, encoder and seed (0); the saved prompt embeddings matched the Base run byte for byte. SFT generated its own 1,024 regression targets at 25 steps, CFG 3 and negative-pass layer-22 skip. Generator: 512 x 512, 4 steps, CFG 1, rank 2 in layers 24-41; regression weight 0.05 and five fake-score updates per generator update. The archived report for `<archive>/moss_turbo_runs/dmd512_sft_v10` records 3,000 updates, zero skipped. The EMA and `lora_u03000.safetensors` agree on all 216 tensors. Release export: 144 LoRA matrices rounded to BF16, 72 FP32 alpha scalars preserved, 3,564,296 bytes.

**Comparison protocol.** ComfyUI output `HaDeS/compare/lora_compare_00164_.png` through `lora_compare_00208_.png`. Both branches use the same SFT BF16 model, Qwen3.5-9B int8 ConvRot encoder, FLUX.2 VAE, seed 1200, Euler / simple, shift 5, denoise 1 and SLG off. A loads the released Base v1.0 LoRA; B loads the SFT u3000 FP32 training export, SHA256 `d761fe7ca0fbeCD524af07f17a6db65a3c9e34e8db73db4f026532ba0054a073`. The BF16 export was checked tensor by tensor against the rounded source.

**Main test.** 21 distinct scenes at 1344 x 1792, 8 steps, CFG 1, strength 1.0 (sheets 165-168, 175, 182, 188-202). Metrics use the image panels only. Luma is the Rec. 709-weighted sum of 8-bit RGB; HSV saturation is on the 0-255 scale. Extreme pixels have luma below 5 or above 250. Laplacian is the standard deviation of the four-neighbour luma Laplacian.

| LoRA, both on SFT | Mean luma | Mean HSV saturation | Median extreme pixel share | Median Laplacian |
|---|---:|---:|---:|---:|
| Base v1.0 | 106.0 | 75.9 | 0.92% | 16.04 |
| SFT v1.0 | 96.1 | 90.7 | 2.21% | 15.17 |

- SFT was darker in 21/21 pairs, more saturated in 17/21, and had more extreme pixels in 20/21. Renders retained similar compositions in most pairs by eye. Both LoRAs spelled `OPEN`, `VINYL ONLY`, `THE JUNGLE EATS US ALL!` and the main *Oaken Valley* title correctly in the inspected examples (166, 193, 195, 196).
- Step sweep: four scenes were coherent at 4 steps (169-171, 173). In the ceramicist sweep, both were softer at 2 steps; texture recovered through 8 and changed more gradually through 20 (172-181).
- CFG sweep at strength 1.0: on the studio portrait, both darkened from CFG 1 to 2.5 and SFT was darker throughout (182-187). At strength 0.5 the two LoRAs gave visually close results at 8 steps, CFG 2.5 on the forest and two portraits (206-208). At 15 steps, strength 0.5 and CFG 1, sheets 203-205 repeat the same A / B forest pair.
- Scope: one seed, no SFT-without-LoRA baseline, no appearance-bias test for this release, and no isolated negative-prompt test. The image metrics above are from the FP32 training export.

## MOSS KSampler denoise_mode: core against exact on img2img (2026-11-12)

**Question.** At 4-8 steps, does `exact` give a denoise that moves smoothly where the core schedule jumps, and does it cost image quality?

**Setup.** Img2img through `MOSS KSampler`. Archive with script, inputs and records: `<archive>/moss_eval/denoise_exact`.
- **Model:** MOSS-Image Base + Turbo 8-steps v1.0 at 1.0, euler / simple, CFG 1, shift 5, seed 7.
- **Prompt:** the same prompt as the input image.
- **Inputs:** four 1152 x 1536 images:
  - two photographs rendered by HaDeS MOSS v0.9.4 (watchmaker, rainy alley);
  - two images from the maintainer: an anime knight and a flat "VISIT EUROPA" poster.
- **Grid:** 4 and 8 steps, denoise 0.3-0.9 in steps of 0.1, both modes: 112 images, all successful. The start sigma is read from the KSampler's own `info`.

**Start sigma and mean distance to the input** (RGB MAE / 255; watchmaker, alley, knight, poster):

| Denoise | 4 steps, core | 4 steps, exact | 8 steps, core | 8 steps, exact |
|---:|---|---|---|---|
| 0.3 | 0.690: 11 / 22 / 12 / 7 | 0.682: 11 / 22 / 12 / 7 | 0.690: 12 / 23 / 13 / 7 | 0.682: 12 / 23 / 13 / 7 |
| 0.5 | 0.833: 17 / 32 / 19 / 11 | 0.833: same image | 0.833: 18 / 33 / 20 / 12 | 0.833: same image |
| 0.6 | 0.909: 23 / 42 / 28 / 18 | 0.882: 20 / 38 / 24 / 15 | 0.889: 22 / 41 / 26 / 16 | 0.882: 21 / 40 / 25 / 16 |
| 0.7 | **0.952**: 33 / 52 / 39 / 31 | 0.921: 25 / 44 / 30 / 19 | 0.930: 28 / 47 / 34 / 23 | 0.921: 27 / 46 / 31 / 20 |
| 0.8 | **0.952: the 0.7 image again** | 0.952: 33 / 52 / 39 / 31 | 0.952: 35 / 55 / 41 / 32 | 0.952: 34 / 55 / 40 / 32 |
| 0.9 | **1.000: pure noise** | 0.978: 53 / 58 / 48 / 38 | **1.000: pure noise** | 0.978: 54 / 62 / 48 / 40 |

**Up to 0.5 the two modes are the same.** At 0.4 and 0.5 the start sigma is identical, and at 0.3 it is 0.690 against 0.682. The mode matters only above 0.5.

**Core jumps, as ComfyUI's schedule code predicts:**
- At 4 steps, 0.7 and 0.8 give pixel-identical images.
- At **0.9 the core starts from pure noise at 4 and at 8 steps** (`int(8 / 0.9) = 8`), so the input is ignored:
  - The poster became a new, washed-out poster.
  - At 8 steps its title broke: "VISIT" was cut off.

**Exact is continuous.** Distance to the input rose with every 0.1 step, on all four inputs and at both step counts. At the same denoise, 4 and 8 steps landed within about 4 / 255 of each other.

**At 0.9 exact (sigma 0.978), the input is mostly gone:**
- The poster kept its layout, palette and text.
- The knight kept the character and the setting in a new pose.
- The photographs became new scenes; the alley lost its sign.

**Quality.**
- **At the same start sigma**, the two modes give the same Laplacian sharpness and no artifacts by eye.
- **At 4 steps, 0.6-0.7 exact** fills the gap the core skips, with clean images.
- **Side observation:** the input alley's sign read only "24"; denoise 0.7-0.8 rewrote it as "CAFE 24" in both modes.

**Limits.** One seed, one model setup, four inputs. Image quality was judged by eye, not voted.

## HaDeS MOSS v0.9.4 Turbo: source and baked recipe (2026-11-11)

The maintainer supplied the complete construction workflow after the comparison rounds. Its active path is **`mossImage_base_bf16.safetensors` (MOSS Image Base) → MOSS Multi-LoRA → MOSS Model Saver**. The visually dimmed LoRA Extractor/Merger branches in the screenshot do not feed the Multi-LoRA input and are not part of this saved model's stated recipe. This corrects any possible reading of the SFT comparison arm as the baked model's source: **v0.9.4 starts from Base, not SFT**. The maintainer reports that both the BF16 and int8 ConvRot v0.9.4 files use the following recipe; the screenshots directly show the BF16 saving path, while the exact int8 conversion path is not shown.

| Active input, in node order | Multi-LoRA strength | Provenance |
|---|---:|---|
| `mossImage_base_bf16.safetensors` | — | Source checkpoint shown in the active MOSS Loader. |
| `MOSS/data_expanded.safetensors` | 0.30 | Maintainer describes this as an expanded-dataset LoRA trained with SFT; its file header identifies `moss_image` but does not name an SFT checkpoint. Applied here to Base. |
| `MOSS/HaDeS_MOSS_color_detailer_v0.2.safetensors` | 0.60 | A pre-merged color/detail LoRA. Its own header names `HaDeS_test_colour_v01.safetensors` and `moss_context_detaile_tweaker_20261018_rank2.safetensors`, with **inner merge weights 0.6 and 0.75** respectively. These are distinct from the outer 0.60 application strength. |
| `MOSS/HaDeS-MOSS-BeTa-Turbo-8steps-v0.9.safetensors` | 1.00 | Private Turbo v0.9 used at 8 inference steps in the measured comparisons. Its header says `steps: 4`; the filename and actual inference setting say 8. The header alone cannot resolve the training-step convention. |

The BF16 Model Saver path in the screenshot specifies **bfloat16**, `nearest` rounding, metadata enabled and author `HaDeS`. Local safetensors headers confirm `modelspec.architecture=moss_image`, 42 layers and `hades/precision=bfloat16` for `HaDeS_MOSS_v0.9.4_Turbo.safetensors`; the companion `HaDeS_MOSS_v0.9.4_Turbo_int8_Convrot.safetensors` header declares `int8 ConvRot (Comfy-Org layout)` and 42 layers. Neither final header contains `hades/recipe`: the Model Saver recipe field is blank in the supplied screenshot, and the saver writes that metadata key only for nonempty recipe text. The recipe above is therefore recorded **externally**, not embedded in either model file. The files were read only; no model was re-saved or modified.

Source screenshots are archived at `<archive>/v094_recipe_2026-11-11/`: `base_and_recipe_workflow.png` (SHA-256 `32082384c1b52d49f6a86fbf049d50d00b7b0202776c7f974e75ea76fb36329f`) and `multilora_recipe.png` (SHA-256 `16361a040e76d27f28193d279ea1e26c694eb4498543eef18494120912889250`). The measured quality comparisons above used the **BF16 v0.9.4 file**; they do not establish visual parity with the int8 ConvRot companion. The maintainer considers v0.9.4 publishable as an alternative to SFT. That is a release decision supported by the short practical comparisons, not a claim of universal image-quality superiority.

## MOSS Image Saver: selected-stage provenance and UI validation (2026-11-11)

The Image Saver now accepts optional `primary_stage_metadata` from a second Suite Telemetry. The existing `metadata` input still describes the whole pipeline; the selected stage supplies A1111 parameters, filename tokens and model/LoRA hashes. The stage must contain exactly one MOSS KSampler and at most one Loader and Prompt Enhancer. Without the new connection, the earlier first-KSampler behavior remains. A direct sampler-only stage is accepted but emits a note that its model information is missing. The PNG keeps the full `hades_moss` list and adds `hades_moss_primary_stage` only when a stage is selected. This is manual stage selection; pixel-only postprocessing has no MOSS KSampler stage to select.

An isolated CPU ComfyUI **0.43.0 / frontend 1.57.4** instance on port 8190 used a model-free two-stage workflow. It was saved and reloaded in the frontend. In the generated PNG, `parameters` names the refine prompt, **12 steps, seed 22 and model `refine_ui`**; the filename is `stage_ui_refine_ui_22_12_00001_.png`. The full metadata has six node records and the selected stage has three. The embedded workflow is present. The model names are synthetic and no diffusion model was loaded or rendered; the solid-color image tests provenance and UI behavior only. Evidence and the reusable editor/API workflows are in `<archive>/stage_metadata_validation/`.

| Frontend mode | Actual check | Result |
|---|---|---|
| Classic canvas, HaDeS widgets | New stage socket and global socket connected; execution, cached output, preview, style switch, zoom and manual resize | Passed |
| Classic canvas, standard ComfyUI widgets | Same connections, execution/cached output, preview and manual resize | Passed after fixing native preview hiding |
| Nodes 2.0 / Vue | Connections, editable filename field, execution, preview, zoom context and manual resize; saved workflow survived reload | Passed |

The style-switch regression was found in the real frontend: the Suite's `addCustomWidget` hook had also registered ComfyUI's later native image preview as a decorative HaDeS widget, so switching to standard widgets hid it. The hook now tracks only Suite widgets named `hades_*`; a JS regression test guards the native preview. Python suite: **66 tests passed, 1 opt-in CUDA test skipped**. JS widget suite: **5 passed**. `git diff --check` reported no whitespace errors. No full diffusion run, genuine two-sampler image comparison or hash check on real model files was performed in this UI smoke test; the unit test exercises resource selection and hashes with controlled files. The isolated workflow and generated PNGs are retained under `<archive>`; the user's active workflow and settings were untouched. No commit or push was made.

## Pair Guard and Recipe Preview: development-node validation (2026-11-11)

*Both nodes were removed later the same day: the pair check became `tools/moss_pair_check.py` (for saved images), and Recipe Preview repeated what the `info` outputs and the Metadata Reader show. The record below is kept as it was.*

`MOSS Pair Guard` and `MOSS Recipe Preview` are V3 development nodes. Pair Guard checks matching RGB batch geometry and, when both stage metadata inputs are supplied, compares the declared KSampler controls. A different model or LoRA is permitted and reported; an unequal seed, prompt or other declared control stops the downstream comparison. Without metadata it reports geometry-only coverage, and `require_metadata` can make this an error. It does not prove that the info strings belong to the image tensors. Recipe Preview passes the trimmed text to Model Saver's `recipe` input, validates any Suite trailers, and optionally compares them with the model's attached recipe. It does not inspect weights or save a file. Its `include_metadata` switch is an advisory mirror of Model Saver's switch, not a live connection to it.

The model-free editor workflow `examples/dev/HaDeS MOSS Suite - Pair Guard and Recipe Preview (Dev).json` (removed in 0.7.3 with the two nodes) was generated from the actual `/object_info` of the isolated server (9 nodes, 7 links). The synthetic 64×64 images and declared seed 1200 passed through Pair Guard to Image Audit; the candidate seed changed to 1201 produced the expected `controls do not match: seed` error in the frontend, and restoring 1200 restored the pass. The separate Recipe Preview displayed its entire dummy recipe and confirmed that one `HADES_META` trailer would be passed. The strings name illustrative files; no model or LoRA was loaded, sampled or saved.

| Frontend mode | Actual check | Result |
|---|---|---|
| Classic canvas, HaDeS widgets | Connected image/metadata sockets, editable source strings, queue execution and cached reports; both nodes enlarged manually and viewed at 54% zoom | Passed; reports remained within node bounds and were read-only. |
| Classic canvas, standard ComfyUI widgets | Switched the Suite setting, executed the same graph, resized both nodes, checked text wrapping and reports | Passed; reports stayed visible after the style change. |
| Nodes 2.0 / Vue | Executed graph, edited metadata seed and `include_metadata`, checked expected failure and updated advisory report, resized both nodes, then saved and reloaded the workflow | Passed; input values, sockets and sizes survived reload. Reports reappeared after executing the reloaded graph. |

Validation ran on a separate **ComfyUI 0.43.0 / frontend 1.57.4** CPU instance with only this Suite enabled. Its API request/result, server object definitions and the frontend-saved workflow are under `<archive>/pair_recipe_validation/`; the user's active ComfyUI workflow and settings were not changed. The reports have native read-only output widgets: legacy `readOnly` and Vue `options.read_only`, with reserved layout height, wrapping and internal scrolling. Cached successful results were checked. After a failed queue item, ComfyUI can still display the previous successful report while marking the node as errored; users should read the queue error for the failed attempt. The test did not run real diffusion, verify provenance against source images or write a model file. Python development-node tests: **20 passed**; core suite: **66 passed, 1 opt-in CUDA test skipped**; JS widget tests: **5 passed**. No commit or push was made.

## QwenLook LoRA and HaDeS MOSS v1.0 Turbo (2026-11-13)

**QwenLook.** A text-to-image LoRA trained with `tools/moss_edit_train.py --t2i` on 1833 images that Qwen-Image-Edit 2509 (Lightning 8-step LoRA) drew from MOSS-Image SFT scenes, each captioned with its scene prompt plus the added object; rank 32, 1000 steps at 1024, one LoRA on SFT and one on Base. Runs: `<archive>/moss_edit_runs/qwenlook_{sft,base}1024`.

**Distance to no LoRA** (6 unseen prompts x 3 seeds, 30 steps, CFG 4, 1024; pixel L1 x 100 at 64 px; `<archive>/moss_eval/qwenlook_cmp`): SFT 6.3 at strength 0.5 / 10 at 1.0; Base 14.8 / 16.9. Crude 64 px variety across seeds: SFT 15.7 → 14.7, Base 17.8 → 18.2. The LoRA teaches the SFT look, so it moves Base much more than SFT.

**Base vs SFT with Turbo v1.0, with and without QwenLook** (10 varied prompts, 1 seed, 8 steps, CFG 1 and 1.5, 1344 x 1792; `<archive>/moss_eval/turbo_trio`). Pixel L1 x 100, CFG 1:

| Pair | 64 px | 16 px |
|---|---:|---:|
| Base vs SFT, Turbo only | 14.05 | 11.30 |
| Base vs SFT, Turbo + QwenLook | 12.73 | 10.17 |
| Base: QwenLook on / off | 14.52 | 11.79 |
| SFT: QwenLook on / off | 10.04 | 7.55 |

QwenLook brings Base and SFT only about 10 % closer, prompt-dependent (watercolor 12 → 7, render 17 → 11; macro 9 → 12). CFG 1.5 gives the same pattern. An eye reading of the sheets had overstated this as "nearly the same".

**QwenLook on / off on Base + Turbo v1.0** (16 photograph + 4 illustration prompts, 1 seed, CFG 1, 1344 x 1792; `<archive>/moss_eval/ql_onoff`):

| | Without | With |
|---|---:|---:|
| Laplacian variance, photos (sharper in 16 / 16) | 39.1 | 77.1 |
| High-frequency share (> 1/4 Nyquist), photos | 1.88 % | 3.71 % |
| Laplacian variance, illustrations (4 / 4) | 113.6 | 271.2 |
| Qwen3.5-9B "real photograph?" yes, photos | 15 / 16 | 2 / 16 |
| Qwen3.5-9B "real photograph?" yes, illustrations | 0 / 4 | 0 / 4 |
| Qwen3.5-9B detail score 1-10, photos | 8.31 | 8.75 |

The VLM judge is not calibrated on real photographs. Maintainer's blind pairs (criterion: which looks more realistic, any visible error disqualifies): without 12, with 8 (photos 10 / 6). The maintainer reports that several votes went against QwenLook only for small errors in that seed and finds QwenLook more realistic overall; by eye the with-LoRA images are crisper, more saturated and more polished (fewer photographic choices such as motion blur).

**Baked v1.0** (Base + Turbo v1.0 1.0 + QwenLook Base 1.0, MOSS Model Saver, BF16, stochastic). Against the live LoRAs on the 20 prompts above: same compositions and sharpness (Laplacian 77.7 vs 77.1, HF 3.73 vs 3.71 %; distance to without-QwenLook 14.68 vs 14.33), small details differ (L1 4.7 at 64 px, max 7.4; a pistol in one hand gone). Renders are deterministic (a live re-render differs by 0.0), so the difference comes from the bake's rounding at 8 steps. The released file (`HaDeS_MOSS_v1.0_Turbo.safetensors`, header title and recipe rewritten, tensors unchanged) re-renders the release candidate pixel-identically.

**Blind pairs, v0.9.4 Turbo vs v1.0** (20 new prompts, 1 seed, 8 steps, CFG 1, 1344 x 1792, left / right at random; `<archive>/moss_eval/blind_rc1`): **maintainer v1.0 16 / v0.9.4 4**. The assistant's vote is under AI-model reviews.

**Café bias, v1.0** ("photograph of a woman sitting in a café", 16 seeds, 8 steps, CFG 1, 1152 x 1536; `<archive>/moss_eval/cafe_rc1`): about 1 East Asian face in 16 by eye (v0.9.4: 9-11). The 16 women look much alike: young, long wavy brown hair, smiling at the camera.

**Juggernaut Moss v1** (Kandoo/Juggernaut-Moss, `juggernaut_moss_v1_bf16.safetensors`, SHA-256 `99f2920a…` matching the author's repo; a full finetune of Base by its weights: norms identical to Base, linears about 0.4 % from Base). One seed per prompt, by eye: with Turbo v1.0 at 8 steps (10 prompts) and at the author's settings against Base + QwenLook (30 steps, CFG 3, SLG block 22, 5 photo prompts), Juggernaut gives more candid, photographic framing; Base + QwenLook follows the prompt more closely (the nurse prompt came out black and white, seen from behind, in both Juggernaut runs). A rank-256 LoRA of Juggernaut minus Base keeps 25.6 % of the SVD energy and closes about a third of the pixel gap (Base vs Juggernaut 10.94 → 7.19 at strength 1, 5 prompts, with Turbo v1.0).

## Prompt Enhancer `detailed` mode and random prompts (2026-11-13)

**detailed vs caption** (6 short ideas, enhancer seed 0, temperature 0.7, rendered with v1.0 rc1 at 8 steps, CFG 1, image seed 4242; `<archive>/moss_eval/enhancer_detailed`): caption 21-86 words, detailed 164-226. The first version turned "anime girl on a rooftop at sunset" into an editorial photograph with a 35 mm lens; after the medium rule, 6 / 6 ideas kept their medium in the first words (anime x 3 seeds, manga, watercolor; "a lighthouse in a storm", with no medium, became an oil painting). Not compared blind; the maintainer's impression is that detailed prompts improve the images a lot.

**Random prompts** (detailed mode, empty idea, seeds 0-19, rendered with rc1; `<archive>/moss_eval/enhancer_random`): 17 different media out of 26 in 20 draws, prompts 166-243 words, varied people and places. Places repeated by chance in these seeds (Mongolian steppe 5, Lagos 3); over 2000 seeds each place is drawn 78-125 times. Golden-hour light dominates many images, a model preference not set by the draw.

**Every mode on one short idea** (2026-11-20, for the third video tutorial). Idea `an old fisherman on a dock`; MOSS-Image Base, Qwen3.5 9B int8, FLUX.2 VAE, Turbo 8-steps v1.0 (8 steps, CFG 1, euler / simple), 1024 x 1024, image seed 1013; enhancer temperature 0.7, seeds 0-5 unless said; clean ComfyUI on port 8189 with `--use-sage-attention`, PyTorch 2.9.1+cu130, RTX 5090, models warm; `I:/HaDeS_MOSS/videos/prompt_enhancer/measure` (results.json, sheets). By eye, one image seed:

- **caption:** 56-118 words (6 seeds), all photographs; the enhancer added headwear (cap or straw hat) to 5 / 6 texts and 5 / 6 images.
- **detailed:** 173-238 words (9 seeds). With no medium in the idea it chose an oil painting in 8 / 9 seeds (one black-and-white photograph), and the images were paintings. With `a photograph of an old fisherman on a dock`, 6 / 6 texts began as a documentary photograph (35 mm lens, f/2.8) and 6 / 6 images were photographs, 168-189 words. One of the 9 texts changed the subject's age ("a young man in his late twenties" for "an old fisherman").
- **Random prompts** (detailed, empty idea): 6 seeds, 5 different media (ukiyo-e print, food photograph, studio portrait photograph, cinematic still x 2, 3D animated still), 196-236 words.
- **Image input** (the first video's fisherman, idea empty, caption): 64-69 words, 4 / 4 texts and images kept the white beard, brown wool sweater, white net and the birds (seagulls in 3 texts, "birds" in one). With the idea `the same man in winter, snow on the dock`: 4 / 4 texts and images added snow and kept the man.
- **Tags** (`1boy, old man, white beard, fishing net, pier, sunrise`, caption, 4 seeds): prose of 18-61 words, an adult man in all four; seeds 0 and 1 gave the same 18-word sentence.
- **Negative `hat`** (caption, the same 6 seeds): every text stated the absence instead of leaving it out (`wearing no hat`, `his head bare without a hat`, `No hat is present on his head`), and 0 / 6 images showed headwear, against 5 / 6 without the negative. At CFG 1 the sampler does not use the negative conditioning, so this is the written prompt's doing. One idea, one image seed.
- **Time:** the answer alone took 1.6 s for caption and 2.2-2.5 s for detailed (3 seeds each, no image rendered); a full run with the 8-step image took 4.1-5.7 s.

**Corrections** (2026-11-21, the same setup). The detailed oil-painting prompt of enhancer seed 2 (189 words) pasted back as the idea, detailed mode, enhancer seeds 0-5, with a note after a blank line; texts checked by word, images by eye:

| Note after the pasted prompt | Text applies it | Image shows it | The rest of the scene |
|---|---|---|---|
| none (control) | — | — | 5 / 6 images nearly identical to the original; 1 text made the man "a young adult figure" |
| `Corrections: the fisherman is a young man.` | 6 / 6 ("a young man"), but 5 / 6 kept "his white beard" | about 3 / 6 younger | kept |
| `Correcciones: el pescador es un hombre joven.` (Spanish) | 6 / 6, 4 / 6 kept "his white beard" | about 4 / 6 younger | kept |
| `Corrections: the fisherman is a young man with a short dark beard.` | 6 / 6 (white beard left in 2) | 6 / 6 a younger man with a dark beard | kept |
| `Corrections: the fisherman wears a hat and there is a cat in the image.` | 6 / 6 hat and cat (212-248 words) | 6 / 6 hat and cat | kept |

- The note was never copied into the prompt (no "Correction" in any of the 30 texts); the Spanish note came out in English.
- A correction that contradicts other words of the pasted prompt can leave them in ("young man" with "his white beard"); naming the conflicting detail too fixed it here. One prompt, one image seed.

## HaDeS MOSS v1.0 Turbo int8 ConvRot (2026-11-14)

`HaDeS_MOSS_v1.0_Turbo.safetensors` saved by MOSS Model Saver as int8 ConvRot (Comfy-Org layout): 5.41 GB, SHA256 `e0707a51…ca7344`, the same keys, dtypes and shapes as the v0.9.4 int8 file. Against the BF16 file, 10 prompts of `prompts_40_variados.txt` (0, 6, 10, 14, 20, 25, 27, 30, 34, 35), stock nodes, seed 1001, 1344 x 1792, 8 steps, CFG 1, euler / simple, official negative (`<archive>/moss_eval/v10_int8`):

| Measure | Value |
|---|---|
| Mean absolute difference, 64 px thumbnail | 2.87 % (1.30-4.17) |
| Same, 16 px (composition) | 1.83 % (1.03-2.60) |
| Same, full size | 12.5 / 255 |
| Laplacian variance, BF16 / int8 (mean) | 918 / 862 |
| int8 re-render vs first render | 0 (3 images) |

- Same compositions in 10 / 10; small details change (a staff appears, a figure moves, invented beetle labels differ). "OPEN" and "VISIT THE FJORDS" right in both.
- Time per image in this session (whole graph, models cached, the two files alternated twice on 3 prompts): int8 about 3.4 s, BF16 about 6.6 s. This is the opposite of the October measurement above (int8 slower); not investigated, so not claimed on the model card.

## MOSS Text Check: reader on drawn text (2026-11-17)

75 images (backgrounds from the user's own Forge images, about 1 MP), one layout text box each, text drawn with PIL so the right answer is known: 8 Windows fonts, 28 to 110 px, on a coloured plate (60 %) or straight on the picture with an outline. Read by `MOSS Text Check` with `qwen3.5_9b_int8_convrot`, max_tokens 96, through ComfyUI.

| Group | Cases | Expected verdict | Result |
|---|---|---|---|
| Text drawn as expected | 40 | exact | 40 exact |
| One letter changed in the drawn text | 20 | close | 20 close (read as drawn, never corrected) |
| Nothing drawn in the box | 15 | missing | 15 missing |

1.2 s per case on an RTX 5090. The first run gave the 20 typo cases "outside its box" through a rule bug (a rounded similarity compared with an unrounded one); the verdicts above are recomputed from the same readings with the fixed rule, which is the one in the node and has a regression test.

Not measured in this set: sizes under 28 px (one case), non-Latin scripts, the w4a8 and hybrid text encoders. A drawn font is easier to read than generated lettering, so these numbers are an upper bound for generated images.

### Text painted by MOSS-Image (2026-11-17)

20 prompts asking for a given text (shop signs, posters, neon, a book cover, a t-shirt, a bus display, a cake, a wine label...), Base + Turbo 8-steps v1.0, 8 steps, CFG 1, euler / simple, 1024², seeds 2000-2019; `expected_text` mode (whole image). What MOSS really painted was then read by eye (the assistant) and compared with the node's verdict.

- MOSS painted the asked text in 18 of 20 images; one book title came out as "THE SILENT GAADEN", and one wine label cut "Rouge" at the image edge.
- **19 of 20 verdicts right**: the typo was caught ("close", read as painted).
- The wrong verdict: the reader completed the cut "Roug(e)" and the node said "exact".
- The first run gave three more wrong verdicts, all from the node's own matching. A text painted over three lines (GOOD / VIBES / ONLY, Happy / Birthday / Ana, Summer Festival / 2026) was only tried over two joined lines. The node now joins up to four consecutive read lines, and the 19/20 above is recomputed from the same readings with that rule (regression test `test_text_split_over_three_lines_is_exact`).
- 3.9 s per image including the 8-step generation.

Not measured: sizes under 28 px (one drawn case), non-Latin scripts, layout boxes on generated images, the w4a8 and hybrid text encoders. A text cut by the image edge can be completed by the reader.

## LoRA atlas: block recipes on three LoRAs (2026-11-17)

`tools/moss_lora_atlas.py`, three LoRAs trained on Base. Base template: 25 steps, CFG 2.5, er_sde / simple, 1024².

**Calibration.** On 3 prompts x 2 seeds: no LoRA, the full LoRA, each 6-layer group alone, and each group left out.

**Recipes.** Built from the calibration numbers only:
- **full**: every group at 1;
- **style**: the two groups with the most style over layout;
- **keep_comp**: without the group whose removal takes the most layout change;
- **half**: every group at 0.5.

**Validation.** On 3 other prompts x 2 seeds. Each recipe is scored by the share of the full LoRA's change it keeps in style (texture, color, edges) and in layout (32 px luminance thumbnail).

| LoRA | Recipe | Style kept | Layout kept | Ratio |
|---|---|---|---|---|
| Forge alpha s1500 (anime style) | without 30-35 | 0.87 | 0.94 | 0.93 |
| | without 24-29 | 0.76 | 0.79 | 0.97 |
| | half | 0.78 | 0.87 | 0.90 |
| Manara v02 s1400 (comic style, private) | without 24-29 | 0.82 | 0.72 | **1.14** |
| | style (12-17 + 24-29) | 0.73 | 0.71 | 1.03 |
| | half | 0.55 | 0.65 | 0.85 |
| User identity s600 | without 24-29 | 0.95 | 0.83 | 1.14 |
| | without 30-35 | 1.06 | 0.91 | 1.16 |
| | half | 0.87 | 0.73 | 1.19 |

**Removing layers 24-29 took away the most layout change** in Forge (0.21, with 30-35 at 0.22) and in Manara (0.21).

**Blind human checks (the maintainer):**
- **Manara**, 6 comic sheets of none / full / without 24-29 / half. Picked as "most Manara", and the same as "like most": full 3, without 24-29 2, half 1, none 0.
- **Identity**, 12 sheets (the 6 identity prompts x 2 seeds), resemblance scored 0-3, with the ArcFace similarity to the centroid of the 40 training photos (InsightFace buffalo_l, used locally for measurement only):

| Recipe | Eye, mean 0-3 | Panels ≥ 2 | ArcFace |
|---|---|---|---|
| full | 1.75 | 7/12 | 0.55 |
| without 24-29 | 0.25 | 1/12 | 0.14 |
| without 30-35 | 0.08 | 0/12 | 0.38 |
| half | 0.08 | 0/12 | 0.31 |
| no LoRA | — | — | 0.01 |

ArcFace and the eye correlate at 0.57 over 48 panels and agree on the winner. The eye says "it's me" only from about 0.5.

**Conclusion.** Layers 24-29 carry much of what a LoRA adds: layout for the two style LoRAs, the face for the identity one. No block recipe gave the user something that a strength change or the full LoRA does not:
- with a style LoRA, the user wants the whole style;
- with an identity LoRA, any cut loses the face.

The atlas stays a research tool in `tools/`, not a Suite node. The metrics are low-level statistics, and the numbers hold for these LoRAs, prompts and seeds only.

## MOSS Text Check and MOSS Compare Sampler: three-view frontend acceptance (2026-11-18)

Both 0.8.1 nodes were run with real models in the maintainer's ComfyUI **0.43.0 / frontend 1.57.4** (RTX 5090), from a separate workflow tab: MOSS Loader (`mossImage_base_bf16`, `qwen3.5_9b_int8_convrot`, `flux2-vae`) as model A, a merge loaded with the stock `Load Diffusion Model` as model B, MOSS Turbo LoRA (Turbo 8-steps v1.0 at 0.5, 15 steps, CFG 2.5), a 768 x 768 latent, the prompt asking for a sign that reads "HaDeS", Text Check on the sampler's `images` with `expected_text` HaDeS, and Suite Telemetry fed by both `info` outputs. The settings were restored to classic canvas / HaDeS widgets afterwards; sheets are in `output/HaDeS/acceptance_0.8.1/`.

| View | Actual check | Result |
|---|---|---|
| Classic canvas, HaDeS widgets | Queue from the frontend; sheet saved; KSampler widgets dimmed under the turbo; Telemetry read both nodes | Passed; Text Check `1/1 exact` |
| Classic canvas, standard ComfyUI widgets | All widgets of both nodes shown; changed seed and `label_B`; queue | Passed; `exact`; `label_B` on the sheet |
| Nodes 2.0 / Vue | Changed seed and `blind`; queue; workflow serialized and reloaded | Passed; `exact`; panels numbered 1 and 2 with the key in `info` only; Turbo, Compare Sampler and Text Check values and the 13 links survived the reload |

One defect was found and fixed: a branch without a model name (the stock loader carries no recipe) let the other branch's model go in the sheet footer as if every panel used it, so the merge read as `mossImage_base_bf16`, and in blind mode the footer named a model. The Compare Sheet now puts the model in the footer only when every branch names the same one, and the Compare Sampler labels a model without a recipe `unknown model`. After a restart the same graph gave `A: mossImage_base_bf16 + Turbo x0.5`, `B: unknown model + Turbo x0.5` and a footer without a model. Python suite: **99 tests passed, 1 opt-in CUDA test skipped** (one new test for this case); JS widget tests: **5 passed**. One prompt and one seed per view: this checks the UI and the wiring, not image quality or reading accuracy (see the Text Check sections above).

## Model Saver nearest and live LoRAs (2026-11-18)

Bake: `preview_test` (SFT + 30% Base in layers 24-29, bfloat16) + Turbo 8-steps v1.0 x0.5 + forge_mega_s5250 x0.8, compared with the same
LoRAs loaded live in the running server (15 steps, CFG 2.5, euler / simple, 896x1152, two prompts, seed 5102). RTX 5090, ComfyUI
`lora_compute_dtype` float16.

| Weights in the file | Mean pixel difference to the live render (0-255), two prompts |
|---|---|
| Saver 0.8.1 `nearest` run inside the server (core lazy saving) | 37.8 / 33.7 |
| float32 sum of the patches, rounded once | 39.6 / 32.9 |
| weight cast to float16, patches applied, rounded once (ComfyUI's whole-in-VRAM load) | 40.3 / 33.8 |
| patches computed in bfloat16 (ComfyUI's on-the-fly path) | 17.1 / 15.2 |

- With Turbo at 15 steps the sampler is chaotic: two files that differ only by rounding render about 21/255 apart, so only bit-identical
  weights reproduce a live render pixel for pixel. A repeated live render gave 0.00.
- Run alone (`load_models_gpu`, model whole in VRAM), both the 0.8.1 Saver and the fixed one write exactly the float16-path weights:
  0 differing elements in 12 of the 168 patched tensors, against `ModelPatcher.patch_weight_to_device`. Inside the server the 0.8.1
  Saver's file differed from that (6.5% of the patched elements differed from the float32 sum): the core's lazy saving follows how much
  of the model is in VRAM. The fixed Saver computes the float16 path itself, so the file is the same either way.
- The server's live renders were closest to the bfloat16 on-the-fly path: with the 9.75 GB text encoder also loaded, part of the model
  seems to be patched on the fly, so which weights a live render uses depends on the memory state. Not measured further.
- Test: `test_saver_nearest_matches_live_lora_weights` (two stacked LoRAs, float16 LoRA compute forced) checks the file against
  `ModelPatcher.patch_weight_to_device`. The 0.8.1 Saver passes it too (on the CPU nothing is patched on the fly); it guards the new path.

## Layout mode: Prompt Enhancer boxes and MOSS placement (2026-11-19)

Eight ideas written in Spanish, the way the maintainer writes them, each stating where 3 or 4 elements go ("un dragón enorme arriba a la derecha", "la firma \"HaDeS\" abajo a la izquierda"): 28 stated elements, 7 of them with two directions (e.g. top right). `MOSS Prompt Enhancer` in `layout` mode wrote the boxes (`qwen3.5_9b_int8_convrot`, 1024 x 1536 canvas, temperature 0.7, seed 1); the draft was compiled by `MOSS Layout Compiler` and sampled with Bulle d'Encre (`HaDeS_MOSS_preview_beta`, seed 1200, 15 steps, CFG 2.5, euler / sgm_uniform), the boxes not edited.

| Check | Result |
|---|---|
| Box centre in the stated region (left / right < 0.45 / > 0.55 of the width, top / bottom of the height, centre 0.3-0.7), by script | **28 / 28** (the script first counted 27: its keyword for the book matched the cat's "bookshelf"; the book box is in the lower centre) |
| Element drawn inside its box, by eye on the overlay sheet | **26 / 28**; both misses in one image: the astronaut (a 64 px wide, 500 px tall box) drawn lower, the rover (a box above the ground line) drawn lower |
| Texts asked for (CAFÉ, MAR DEL NORTE, HaDeS, LA ÚLTIMA NOCHE, PRÓXIMAMENTE) | the boxes held the exact words; MOSS rendered all, with one extra line "LA" above LA ÚLTIMA NOCHE |
| Items dropped by the fitting (no usable box) | 0 |

The enhancer also adds elements the idea did not give: in a first run through the Layout Editor's DRAFT LAYOUT button, a signature box with invented text ("J. M. 2023") when the idea asked for "una firma" without saying what it reads. One seed per idea and one enhancer seed: individual outcomes, not a rate. Files: `I:/HaDeS_MOSS/layout_test` on the maintainer's machine (drafts, images, overlay sheet).

**The same 8 drafts with HaDeS MOSS v1.0 Turbo** (2026-11-20; boxes unchanged, its card's settings: 8 steps, CFG 1, euler / simple, seed 1200, 1024 x 1536): **26 / 28** elements drawn inside their box, by eye on the overlay sheet. The misses: the astronaut (the same 64 px wide box) drawn wider than it, centred to its right, and the dog beside the fisherman, drawn left of its box. The five texts were rendered as asked, again with the extra line "LA" above LA ÚLTIMA NOCHE. One seed per draft. Files: `I:/HaDeS_MOSS/layout_test_v10`.

The two Layout Editor buttons were checked once in the classic canvas view (ComfyUI 0.43.0 / frontend 1.57.4): DRAFT LAYOUT ran only the Prompt Enhancer and the editor (history outputs `2`, `4`; partial target `4`) and imported its 5 boxes; after one box was moved, GENERATE ran the graph with the Prompt Enhancer served from the cache and the moved box unchanged, and the moon was drawn inside it. Nodes 2.0 / Vue view not checked.

## Linked width / height into the Prompt Enhancer (YouTube report, 2026-11-23)

Report: in the styled widgets a link could not be dropped on the Prompt Enhancer's `width` / `height`, and with standard widgets the size
did not reach the layout. Clean 8189, frontend 1.57.4, MOSS Latent 16:9 at 1 MP (1360x768) linked into the Enhancer
(`I:/HaDeS_MOSS/layout_test/linked_size_check.py`, real runs through the API, int8 text encoder, seed 1):

| Mode | Before (0.9.5) | After (0.9.6) |
|---|---|---|
| `layout`: draft and Layout Compiler | 1360x768 | 1360x768 |
| `caption`: draft | `{"caption"}` (no size) | `{"caption", "width": 1360, "height": 768}` |
| `caption`: Layout Compiler latent | 1024x1024 | 1360x768 |

Dropping the Latent's `width` output on the Enhancer's `width` row with the mouse:

| View | Before | After |
|---|---|---|
| Classic canvas, HaDeS widgets | connects | connects |
| Classic canvas, standard widgets | connects | connects |
| Nodes 2.0 / Vue, standard widgets | connects | not re-checked (the change only adds a marker to styled rows) |
| Nodes 2.0 / Vue, HaDeS widgets | **does not connect** | connects |

Cause in Nodes 2.0: the frontend finds the drop target from the DOM (the `.lg-node-widget` row under the pointer and the
`[data-slot-key]` inside it); a styled row has no input of its own. Each styled row now gets a hidden marker with its backing input's
slot key. Not checked: subgraphs, save / reload with the link, zoom.

## Layout Editor DRAFT LAYOUT / GENERATE: acceptance in four views (2026-11-19, after audit 0.8.1)

ComfyUI 0.43.0, frontend 1.57.4, RTX 5090. The `Layout from a Sentence` example with the stock SFT file; the buttons pressed with the mouse in the built-in browser pane, the queue state read from `/queue` and `/history`.

| View | DRAFT LAYOUT | Edit | GENERATE |
|---|---|---|---|
| Classic canvas, HaDeS widgets | With a GENERATE job already running and the enhancer seed changed, the DRAFT LAYOUT job queued behind it with its own `prompt_id`; the canvas got that job's draft (5 boxes), not the running job's older one. Pressed again with the mouse: its draft imported | a box moved | the run used the moved box; enhancer from the cache; Text Check `exact` on "HaDeS" |
| Classic canvas, standard widgets | buttons shown under the draft's JSON; the draft imported into the JSON box | the JSON's text item edited to "DONIA" | the run used "DONIA"; Text Check `exact`, *case or punctuation differ* (read "Donia") |
| Nodes 2.0 (Vue), HaDeS widgets | canvas and buttons drawn in the Vue node; draft imported | a box dragged with the mouse (x 64 → 240) | the run used the dragged box; Text Check `exact` |
| Nodes 2.0 (Vue), standard widgets | Vue buttons under the JSON; draft imported into the textarea | the textarea's text item edited to "MOSS" | the run used "MOSS"; Text Check `exact`, *case or punctuation differ* |

Saved and reloaded: the editor's `widgets_values` hold only the draft (the buttons are not saved) and the reloaded draft is the same. An editor added and removed again cleared its run state. In Vue, an empty image preview under the editor came from another open workflow tab whose node 3 was a Load Image (the frontend keeps node outputs by node id across tabs); with that tab closed it did not appear. One workflow, one run per view: this checks the UI and the queue handling, not image quality.

## Bulle d'Encre: style phrases and text-rendering factors (2026-11-19)

Bulle d'Encre (`HaDeS_MOSS_preview_beta`, BF16), 1024 x 1024, 15 steps, CFG 2.5, euler / sgm_uniform, negative `worst quality, bad anatomy, jpeg artifact, colorful`, plain CLIPTextEncode. Images and data: `I:/HaDeS_MOSS/style_text_tests` on the maintainer's machine.

**Style phrases.** Each phrase was put in front of four neutral scenes (a woman reading at a café, an old fisherman, a fox in snow, a lantern market), 2 seeds, against the same scene and seed with no phrase. *Move* is the CLIP-ViT-H image distance (1 - cosine) to the no-phrase image, in units of the distance between the two seeds of a scene with no phrase (0.115); *coherence* is the mean cosine between the 8 shift vectors (high: the phrase pushes every scene the same way, i.e. a consistent look).

| Phrase | Move (seed gaps) | Lowest move | Coherence | By eye (seed 101) |
|---|---:|---:|---:|---|
| black and white manga | 3.27 | 0.269 | 0.45 | grey-tone manga in all four |
| vintage poster | 2.94 | 0.160 | 0.24 | not a style: a framed poster or invented text ("RODOLES CIEGORE…") added in the scene |
| pencil sketch | 2.89 | 0.202 | 0.46 | graphite sketch in all four |
| 1950s comic book | 2.76 | 0.200 | 0.43 | bolder ink and period faces |
| ink line art | 2.76 | 0.211 | 0.40 | black line art on white |
| flat cel shading | 2.60 | 0.155 | 0.38 | flatter colour, cleaner shapes |
| European comic illustration | 2.54 | 0.157 | 0.43 | stronger ink outlines and saturation |
| watercolor painting | 2.37 | 0.119 | 0.35 | lighter, softer colour; not a clear watercolour look |
| anime style | 2.33 | 0.077 | 0.31 | close to the default |
| oil painting | 2.01 | 0.027 | 0.27 | close to the default |
| 3D render | 1.21 | 0.029 | 0.14 | close to the default |
| photograph | 0.65 | 0.011 | 0.07 | almost no change: the default of these neutral prompts is already a soft realistic illustration |

The phrases that change the medium (monochrome manga, pencil, ink) move furthest and most consistently; colour comic phrases (1950s comic, European comic, flat cel) move about as far in colour; anime, oil painting, 3D render and photograph barely move this model from its default. One phrase at the start of a short prompt, two seeds: a ranking for prompting, not a measure of style quality.

**Text factors.** A bakery storefront at dusk with a hanging sign, 4 seeds per condition, read by `MOSS Text Check` (expected text anywhere). Writing conditions: 3 lengths (1, 3, 6 words) x 3 ways of writing (`reads "TEXT"`, `reads TEXT`, `with the words TEXT painted on it`) x 2 cases (upper, Title Case); count conditions: 1, 2 or 3 quoted texts (sign, chalkboard, window poster).

| Factor | Exact (literal) |
|---|---|
| 1 / 3 / 6 words | 24/24, 24/24, 23/24 |
| quoted / bare / "the words" | 24/24, 23/24, 24/24 |
| UPPER / Title Case | 36/36, 35/36 (Title Case rendered as written) |
| 1 / 2 / 3 texts | 4/4, 8/8, 11/12 |

94 of 96 texts were exact and literal. The two misses: a 6-word Title Case text written bare repeated a word ("Baked Baked"), and with three texts the poster's "SALE" was missing. At this size and with up to 6 words, none of these factors made a measurable difference on Bulle d'Encre; longer texts, smaller text, more texts and other models were not tested.

## Compare Sheet peak RAM (2026-11-19, audit 0.8.1 #9)

`MOSS Compare Sheet` with 4 panels, batch 4, 1344 x 1792 random images (441 MB of inputs), saving the 4 PNGs, one fresh CPU process per version; peak working set (psutil `peak_wset`, Windows) minus the process memory once the inputs were made.

| Version | Peak added by `compare()` | Of which the `IMAGE` output | Time |
|---|---:|---:|---:|
| Before (every sheet kept, then a float copy of each, then the stack) | 1 112 MB | 475 MB | 2.7 s |
| After (each sheet built, saved and copied into the preallocated output in turn) | 555 MB | 475 MB | 2.5 s |

The output tensor and the four PNG files are bit-identical between the two versions (SHA-256). The Compare Sampler builds its sheet through the same code. One size and batch measured; the saving scales with batch size and sheet area.

## AI-model reviews (qualitative, not measurements)

Preferences given by AI models on the blind sheets of the four 2026-11-11 experiments above: GPT and Gemini (screenshots supplied by the maintainer) and the assistant that ran the experiments (sealed before each key was opened, but it had seen earlier images, so never fully blind). They are kept for the record, with their tables as decoded. They are **impressions, not measurements**: the criteria differ and are not verifiable from screenshots, AI judgments may be correlated, and the same pairs were judged repeatedly. No conclusion, default or model card in this repository relies on them.

### CFG / step screen of baked v0.9.4

An assistant review is saved separately in `assistant_ratings.csv`: one first and one second preference per sheet, recorded by A–H letter before consulting the key. It is **not strictly blind** because the assistant had seen labelled technical contact sheets beforehand. The maintainer's archived blank template remains untouched. The setting mapping was opened only after the maintainer supplied their ratings.

| Scene / seed | Maintainer favorite(s) | Assistant first | Assistant second |
|---|---|---|---|
| Airlock / original | D = 12 / 1.2 | A = 8 / 1.2 | D = 12 / 1.2 |
| Airlock / 1200 | A = 12 / 1.0 | A = 12 / 1.0 | B = 12 / 1.2 |
| Trawler portrait / original | E = 8 / 2.0 | B = 8 / 1.0 | C = 8 / 1.2 |
| Trawler portrait / 1200 | C = 8 / 1.5; G = 12 / 1.5 (tie) | F = 16 / 1.0 | E = 12 / 1.0 |
| Ceramic texture / original | F = 8 / 2.0 | G = 12 / 1.0 | H = 12 / 1.2 |
| Ceramic texture / 1200 | C = 12 / 1.2 | B = 16 / 1.0 | A = 12 / 1.5 |
| Comic text / original | C = 8 / 1.2 | D = 8 / 1.5 | H = 8 / 2.0 |
| Comic text / 1200 | F = 8 / 2.0 | D = 12 / 1.5 | F = 8 / 2.0 |

#### Third reviewer: Gemini's sheet preferences (2026-11-11)

The maintainer supplied a screenshot of Gemini's eight A–H choices, archived as `<archive>/baked_turbo_v094_2026-11-11/gemini_blind_rating.png` (SHA-256 `ea98c0b2384ae91472790fb0b40a50f454b0b3c20b107ce73e6d14a49e2f3708`). The screenshot describes a review of lighting quality, texture realism and overall sharpness. The maintainer calls it blind; the screenshot alone cannot verify what other context Gemini saw. It records one favorite per sheet, with no numerical scores or systematic prompt-accuracy / artifact fields. The reasons below are brief summaries of the screenshot, not independently verified image properties.

| Scene / seed | Gemini letter = steps / CFG | Stated reason (summary) | Same image as maintainer favorite? | In assistant top two? |
|---|---|---|---|---|
| Airlock / original | C = 8 / 1.5 | Volumetric light and atmosphere | No | No |
| Airlock / 1200 | C = 8 / 1.0 | Floor grilles and panel definition | No | No |
| Trawler portrait / original | C = 8 / 1.2 | Raincoat texture and water reflections | No | Yes, second |
| Trawler portrait / 1200 | E = 12 / 1.0 | Facial light and sea background | No (maintainer tied C/G) | Yes, second |
| Ceramic texture / original | C = 8 / 1.0 | Gloss and water marks on green enamel | No | No |
| Ceramic texture / 1200 | E = 12 / 1.0 | Fabric and clay nuances | No | No |
| Comic text / original | E = 8 / 1.0 | Typography composition and brick contrast | No | No |
| Comic text / 1200 | B = 12 / 1.0 | Table light and hand sharpness | No | No |

Decoded counts: **8/CFG 1: 3**, **12/CFG 1: 3**, **8/CFG 1.2: 1**, **8/CFG 1.5: 1**. Thus Gemini chose CFG 1 on **6/8 sheets** and CFG 2 on none. There is **0/8 exact image agreement** with the maintainer's favorites (including the tied sheet), **0/8 first-choice agreement** with the assistant and **2/8** Gemini choices in the assistant's top two. This is substantial reviewer disagreement under different, incompletely specified criteria; it is not a quality or reliability rate for any setting. Do not pool these choices as interchangeable votes or infer a universally preferred CFG.

Gemini's preference for CFG 1 reinforces its role as the held-out **reference**, while the maintainer's three 8/CFG 2 selections still justify testing that more saturated option as a challenger. The earlier shortlist of 8/CFG 2 and 12/CFG 1.2 remains **provisional and maintainer-led**, not a consensus across reviewers. The held-out review should require separate scores for prompt fidelity, artifacts and overall preference under the same criteria for every reviewer before deciding whether extra steps or CFG are useful. No additional generation or default change was made for this third review.

#### Fourth reviewer: separate GPT sheet preferences (2026-11-11)

The maintainer also supplied a screenshot of another GPT review, archived as `<archive>/baked_turbo_v094_2026-11-11/gpt_blind_rating.png` (SHA-256 `9348e17619efc05bbee8d92670413a84afc5656ef303c7df13d6ebaf093dab52`). This is **a separate review** from the assistant's earlier `assistant_ratings.csv`. The screenshot says its choices were made without knowing the setting-to-letter key and lists composition, lighting, visual coherence, detail and text legibility as criteria. The screenshot does not independently establish the reviewer's full context or whether every criterion was applied consistently.

| Scene / seed | Separate GPT letter = steps / CFG | Same image as maintainer favorite? | Same as Gemini? | In assistant top two? |
|---|---|---|---|---|
| Airlock / original | H = 12 / 1.5 | No | No | No |
| Airlock / 1200 | C = 8 / 1.0 | No | Yes | No |
| Trawler portrait / original | C = 8 / 1.2 | No | Yes | Yes, second |
| Trawler portrait / 1200 | C = 8 / 1.5 | Yes, tied favorite | No | No |
| Ceramic texture / original | H = 12 / 1.2 | No | No | Yes, second |
| Ceramic texture / 1200 | C = 12 / 1.2 | Yes | No | No |
| Comic text / original | D = 8 / 1.5 | No | No | Yes, first |
| Comic text / 1200 | E = 8 / 1.5 | No | No | No |

Decoded counts: **8/CFG 1.5: 3**, **12/CFG 1.2: 2**, and one each for **8/CFG 1**, **8/CFG 1.2** and **12/CFG 1.5**. Thus this reviewer chose CFG 1.2–1.5 on **7/8 sheets** and CFG 2 on none. Exact image agreement is **2/8 with the maintainer** (counting the tied favorite), **2/8 with Gemini**, and **1/8 with the earlier assistant's first choices**; three choices occur in the earlier assistant's top two. The screenshot also warns against selecting a visually striking comic image if it distorts the title text. That is a stated evaluation concern, not a verified defect count from this vote.

The four reviews favor different images and were not collected with a common scoring rubric: the maintainer chose 8/CFG 2 most often; Gemini chose CFG 1 on six sheets; this GPT favored moderate CFG; and the earlier assistant review was not fully blind. Their disagreement is evidence that the first screen cannot determine one global best setting by preference alone. Keep 8/CFG 1 as a reproducible reference and retain 8/CFG 2 and 12/CFG 1.2 only as **test candidates**, not recommended defaults. A held-out round with shared scoring criteria and explicit text / artifact checks remains the next measurement; no new generation or model change was made for this review.

### Baked v0.9.4 versus SFT/Base + Turbo v0.9

The assistant's eight first and second choices are in `assistant_blind_ratings.csv` (SHA-256 `ca03c3959839ff4b49f3bdf17caa1313441a96b152e63228c1c3eeb0339a08fe`), sealed before this key was opened; it had seen the baked images in the earlier screen. Assistant: SFT first on **7/8**, Base **1/8**, baked **0/8**.

The maintainer supplied two screenshots with one A/B/C choice per sheet, in order **GPT-text** and **Gemini**. The originals are archived as `gpt_text_blind_rating.png` (SHA-256 `c2c5115046f7b01dd745d1120b56cda383090738065e1674112c2f65176d4fac`) and `gemini_blind_rating.png` (SHA-256 `14b2793d376e802399450bc8427b29b09612015f70d0589ec1dccad3550b9a9f`) in the comparison archive. Their letters were transcribed to `additional_blind_ratings.csv` (SHA-256 `f61dc99e3dea8f6f2fbaf02c638e011d7ad5b7c8a4b4cfe77cfb37470fe6bbb5`). The screenshots describe qualitative judgments; neither provides standardized prompt-accuracy or artifact scores. The exact context supplied to either reviewer cannot be verified from the screenshots alone.

| Scene / seed | Maintainer | Assistant | GPT-text | Gemini | Sheet result |
|---|---|---|---|---|---|
| Airlock / original | SFT | SFT | baked | Base | SFT plurality 2/4 |
| Airlock / 1200 | SFT | SFT | baked | SFT | SFT 3/4 |
| Trawler portrait / original | baked | SFT | baked | baked | Baked 3/4 |
| Trawler portrait / 1200 | baked | Base | baked | baked | Baked 3/4 |
| Ceramic texture / original | baked | SFT | baked | baked | Baked 3/4 |
| Ceramic texture / 1200 | SFT | SFT | baked | SFT | SFT 3/4 |
| Comic text / original | SFT | SFT | SFT | SFT | SFT 4/4 |
| Comic text / 1200 | SFT | SFT | SFT | SFT | SFT 4/4 |

| Reviewer | Baked v0.9.4 | SFT + v0.9 | Base + v0.9 |
|---|---:|---:|---:|
| Maintainer | 3 | 5 | 0 |
| Assistant | 0 | 7 | 1 |
| GPT-text | 6 | 2 | 0 |
| Gemini | 3 | 4 | 1 |
| **Descriptive total** | **12** | **18** | **2** |

The maintainer and Gemini agree on **7/8 exact images**; GPT-text and the maintainer agree on **5/8**. Seven sheets have at least a 3/4 majority; the original-seed airlock has only a 2/4 plurality. Both comic sheets are unanimous for SFT + v0.9. The baked model wins 3/4 votes on both trawler sheets and the original-seed ceramic sheet. These are preferences among the **same eight triplets**, not 32 independent image tests; the assistant also had previous exposure to baked images. The reviewers used different qualitative criteria, and the screenshots cannot establish consistent blinding or scorer calibration. The added votes strengthen the scene-dependent observation, **not a universal quality ranking**. The conclusion remains limited to four selected prompts, two seeds each, 1152×1536, 8 steps and CFG 1. No additional rendering or model/default change was made for this tally.

### Held-out eight scenes, baked v0.9.4 versus SFT + Turbo v0.9

The assistant reviewed the eight blind sheets and full-resolution person images, then saved one overall preference per scene and a **separate face-texture-detail preference** for the four person scenes in `assistant_blind_ratings.csv` (SHA-256 `8e71057497d749f52424cbfe04bfa52846d8b491f4d5ad787feb08bd8019a0fb`). This file was sealed **before opening the A/B key**. The assistant had seen baked-model images from earlier experiments, so the review is not perfectly blind. The maintainer subsequently supplied eight independent A/B choices, after which the key was opened. The decoded results are below; additional reviewers should avoid the key, variant-named PNGs, `metrics.csv` and the decoded section until they have voted.

| Scene | Maintainer overall | Assistant overall | Assistant face-texture detail |
|---|---|---|---|
| Watchmaker | B = baked | A = SFT | B = baked |
| Trumpeter | B = baked | A = SFT | B = baked |
| Climber | B = baked | A = SFT | B = baked |
| Flower seller | B = SFT | B = SFT | A = baked |
| Pocket-watch macro | A = SFT | A = SFT | — |
| Rainy alley | B = baked | A = SFT | — |
| Citrus still life | B = SFT | B = SFT | — |
| Lunar observatory | A = baked | B = SFT | — |

The assistant prefers SFT + v0.9 on **8/8** overall but marks baked v0.9.4 as having **more visible facial texture on 4/4 person scenes**: texture and whole-image preference can point different ways.

The maintainer supplied separate screenshots of **GPT, then Gemini**, each with one A/B choice and qualitative explanation per scene. The originals are archived in this experiment as `gpt_blind_rating.png` (SHA-256 `0ad2e421816d049d7f284a2026aca86478d9b11297191bad61f75d724bfb44c9`) and `gemini_blind_rating.png` (SHA-256 `e938968c50dc7774c1ac15d13f803b22fd56f642858e6c3922b18f65ee33fc2b`). Their letters were transcribed to `additional_blind_ratings.csv` (SHA-256 `12633065a14b969ab9e2cbd54db9741b5e422941536189bdcb9329ae94c10191`). The screenshots state or imply blind selection; they do not establish each reviewer's entire context, nor a shared numerical rubric.

| Scene | Maintainer | Assistant overall | GPT | Gemini | Per-sheet result |
|---|---|---|---|---|---|
| Watchmaker | Baked | SFT | Baked | Baked | Baked 3/4 |
| Trumpeter | Baked | SFT | SFT | SFT | SFT 3/4 |
| Climber | Baked | SFT | Baked | Baked | Baked 3/4 |
| Flower seller | SFT | SFT | Baked | Baked | Tie 2/2 |
| Pocket-watch macro | SFT | SFT | SFT | SFT | SFT 4/4 |
| Rainy alley | Baked | SFT | Baked | Baked | Baked 3/4 |
| Citrus still life | SFT | SFT | SFT | Baked | SFT 3/4 |
| Lunar observatory | Baked | SFT | Baked | SFT | Tie 2/2 |

| Reviewer | Baked v0.9.4 | SFT + v0.9 | Baked person scenes | Baked nonperson scenes |
|---|---:|---:|---:|---:|
| Maintainer | 5/8 | 3/8 | 3/4 | 2/4 |
| Assistant overall | 0/8 | 8/8 | 0/4 | 0/4 |
| GPT | 5/8 | 3/8 | 3/4 | 2/4 |
| Gemini | 5/8 | 3/8 | 3/4 | 2/4 |

GPT and Gemini agree on **6/8 exact images** and on **all four person scenes**. In their descriptions, both favor the baked watchmaker and climber for visible face/gear texture, but the SFT trumpeter for more coherent pose and instrument. They also favor the baked flower seller, while the maintainer and assistant prefer SFT overall there. This fits the assistant's earlier **4/4 baked face-texture** assessment while showing that texture and whole-image quality can lead to different votes. The pocket-watch macro is the only unanimous sheet; flower seller and observatory are tied. Across the three newly supplied reviewers, baked receives **15/24 preferences**; adding the assistant's eight SFT preferences yields **15 baked versus 17 SFT**. These totals are descriptive only: the same eight image pairs were judged repeatedly, reviewers' criteria differ, and AI judgments may be correlated. The three supplied reviews each prefer baked on **3/4 people** versus **2/4 nonperson** scenes, which strengthens the *scene-dependent preference hypothesis* but does not establish a population-level portrait advantage or prove physically faithful facial detail. No new rendering or default change was made for these added votes.

### Baked v0.9.4 versus SFT + Turbo v0.7

The assistant recorded one overall preference per scene and a separate face-texture-detail choice for each person scene in `assistant_partial_blind_ratings.csv` (SHA-256 `646c8b586f42902075b30a1f3f6dd1ee03c42523c1bd16e534ae1f6bfe6476ab`) before opening the new key. The assistant also recognizes images from the prior round. A fresh-scene validation would be needed if this quick screen suggests a surprising result; the older LoRA and familiar images limit what one vote can establish. No commit or push was made.

GPT and Gemini screenshots were archived as `gpt_blind_rating.png` (SHA-256 `442c1a70ebd2c5fa1fe96754505063dea4067817ca1cd39d52982f95872b0c2f`) and `gemini_blind_rating.png` (SHA-256 `ee8fcc51be099c33c9dcb85c45f822dc794358cdb3e03c17ead0d2795135a45`); their letters are in `additional_blind_ratings.csv` (SHA-256 `76e42f7cffef084f77416c50231aa008ba4477d0cd519ef472c34b29606aa941`). The screenshots provide qualitative reasons but cannot establish whether the reviewers recognized images from the earlier round.

| Scene | A / B mapping | Maintainer | GPT | Gemini | Assistant overall | Assistant face texture |
|---|---|---|---|---|---|---|
| Watchmaker | SFT v0.7 / baked | Baked | SFT v0.7 | Baked | SFT v0.7 | Baked |
| Trumpeter | SFT v0.7 / baked | Baked | SFT v0.7 | SFT v0.7 | SFT v0.7 | Baked |
| Climber | Baked / SFT v0.7 | Baked | Baked | Baked | SFT v0.7 | Baked |
| Flower seller | Baked / SFT v0.7 | SFT v0.7 | Baked | Baked | SFT v0.7 | Baked |
| Pocket-watch macro | Baked / SFT v0.7 | SFT v0.7 | SFT v0.7 | SFT v0.7 | SFT v0.7 | — |
| Rainy alley | SFT v0.7 / baked | Baked | Baked | Baked | Baked | — |
| Citrus still life | Baked / SFT v0.7 | Baked | Baked | Baked | SFT v0.7 | — |
| Lunar observatory | SFT v0.7 / baked | Baked | Baked | SFT v0.7 | SFT v0.7 | — |

| Reviewer | Baked v0.9.4 first | SFT + v0.7 first |
|---|---:|---:|
| Maintainer | **6/8** | 2/8 |
| GPT | **5/8** | 3/8 |
| Gemini | **5/8** | 3/8 |
| Assistant overall | 1/8 | **7/8** |

Rainy alley is unanimous for baked v0.9.4; pocket-watch macro is unanimous for SFT + v0.7. Citrus and climber give baked a 3/4 majority, and trumpeter gives SFT a 3/4 majority. Watchmaker, flower seller and observatory split 2/2. Three reviewers individually favor baked on these familiar pairs, while the assistant favors SFT; **17 versus 15** total votes across all four reviewers would be a misleading headline because the same eight pairs are repeatedly judged under different criteria. In the immediately preceding v0.9 comparison on these same prompts, maintainer/GPT/Gemini each selected baked 5/8; replacing v0.9 with v0.7 did not produce a decisive separation in their short preference tallies. It is not a direct blind head-to-head between the two LoRAs.

### v0.9.4 Turbo vs v1.0 (2026-11-13)

The assistant voted on the 20 blind pairs and saved its verdicts before opening the key: v1.0 11, v0.9.4 5, tie 4. It agreed with the maintainer on 10 of 20 pairs. Not counted in the model card.

## Experimental quantization — MOSS Base repeatability pilot (2026-11-21)

RTX 5090, driver 621.01, PyTorch 2.9.1+cu130, SDPA, ComfyUI 0.43.0
(426f5eea52a7ece1dd599fff4cb6cd1f352ddd24), Suite worktree exp/quant based on
6c8d227ebf9c56854b77a29ade8a2269534969ad. Lab root: I:/HaDeS_MOSS/quant_lab.
Eight local checkpoint paths, exact lengths and SHA-256 digests are recorded in
phase0/model_inventory.json. The Base BF16 file is 10,164,655,808 bytes, the hybrid
encoder 6,724,098,468 bytes and the Flux2 VAE 336,213,556 bytes.

tools/moss_quant_repeat.py called stock nodes directly in a separate process after
the isolated HTTP startup attempt on port 8190 timed out. Graph and evidence:
phase0/base_offline_01/{graph.json,measurement.json,repeat_0.png,repeat_1.png}.
Use the ComfyUI venv Python with -B and arguments --core H:/Comfy_UI_V61/ComfyUI
--prompts I:/HaDeS_MOSS/prompts/prompts_40_variados.txt --out <new-run-directory>.
Prompt file SHA-256: 242fd546d84709a92cdc8a5d9fa2f6b42f20d5ecf68f12c27f6a53d6e1d32f8e.
Graph file SHA-256: 339fd6aa34e956fca6a16e0c768935c7c507a30f38d21f157ad955f4788544a4.

First prompt (Sardinian shepherd), seed 1001, 1024 square, 25 steps, CFG 2.5,
er_sde/simple, default model shift, SLG single block 22 over 0–50%, Suite evaluation
negative. Both calls executed KSampler and VAEDecode, reusing the loaded objects,
conditioning and initial empty latent. Setup with conditioning took 33.12 s.
Sampling, decoding and conversion to uint8 RGB took 17.19 s then 14.09 s.
Peak PyTorch allocated CUDA memory was 17,813,873,664 bytes in each run (allocator
scope). RGB SHA-256 b2716b6599c430534107302f980d9239487bcfa955f8f5ee3935b170fc16fcdd
in both images. Changed pixels: 0 of 1,048,576. This establishes within-process
repeatability for one prompt and seed. Cold restarts and other prompts remain untested.

Historical cross-check: the ten BF16/int8 PNG pairs in I:/HaDeS_MOSS/moss_eval/v10_int8
yield mean full-size RGB MAE 12.545/255 (pair range 7.052–26.126), recomputed as the
arithmetic mean of per-pair absolute RGB differences. Those files use v1.0 Turbo at
1344 x 1792, 8 steps, CFG 1, euler/simple. The historical 2.87% at 64 px belongs
to this Turbo test. The precise historical thumbnail resampling procedure remains
unconfirmed. The four planned native Base candidates still require verified
checkpoints and measurements before setting quality gates.

## Native NVFP4 block projections on MOSS Base — 2026-11-21

RTX 5090, driver 621.01, PyTorch 2.9.1+cu130, ComfyUI 0.43.0 and SDPA, same core and Suite revisions as the Base pilot. All paths below are relative to I:/HaDeS_MOSS/quant_lab. This is a native baseline for evaluating the experimental representation.

Conversion: tools/moss_quant_nvfp4.py, source phase0/model_inventory.json entry mossImage_base_bf16.safetensors. Default Comfy NVFP4 quantizer, nearest rounding, per-matrix global and per-16 block scales, dynamic input scales. Exported qkv, o, ffn_up_gate and ffn_down in all 42 blocks (168 matrices). The 211 other tensors retained their dtype, shape and raw contents, verified against the source. Target: phase1/models/moss_base_nvfp4_blocks.safetensors, SHA256 d59ce5a741fc8642509ae3610b007b834d94b747e5538187ca8a45159c8c4fb9. The 3,327,469,496 bytes include 2,378,170,368 weight codes, 297,271,968 scale bytes, 651,935,808 literal bytes, 3,024 format-marker bytes and an 88,328-byte header. See phase1/size_audit.json.

tools/moss_quant_grid.py rendered each checkpoint in its own fresh process with the stock UNETLoader and KSampler. Positive prompts 0,6,10,14,20,25,27,30,34,35 from the pilot prompt file, one seed (1001), 1024 square, 25 steps, CFG 2.5, er_sde/simple, Base SLG block 22 through 50%, hybrid Qwen and Flux2 VAE. Only the UNet filename differs within a pair. BF16 prompt 0 also matched the pilot's RGB hash across process restarts. Source graphs, PNGs, RGB hashes and run records: phase1/bf16_01 and phase1/nvfp4_01.

| Measure | Base BF16 | NVFP4 |
|---|---:|---:|
| Complete checkpoint bytes | 10,164,655,808 | 3,327,469,496 |
| First sampling + decode + finite check + RGB conversion, seconds | 16.069 | 9.842 |
| Same, median of next nine, seconds | 14.657 | 7.665 |
| Peak CUDA bytes allocated by PyTorch during measured runs | 17,813,873,664 | 11,039,570,944 |
| Completed comfy_kitchen.scaled_mm_nvfp4 calls across ten samplings | 0 | 83,480 |
| UNETLoader return in separate fresh process, seconds (one trial) | 2.738 | 0.092 |

Sampling timings exclude prompt encoding, model setup and image writes. The loader-only times exclude subsequent materialization/device upload, use different storage volumes, and the OS file cache was uncontrolled. They do not establish a cold-storage loading speedup. Operator instrumentation counted successful returns on the stock path; low-level kernel identities were not profiled.

tools/moss_quant_compare.py: RGB8 bicubic square thumbnails with Pillow, L1 expressed as percentage of 255. At 64 px mean 9.103%, median 8.188%, range 4.329–19.075%. At 16 px mean 7.298%, range 3.695–14.262%. Full-resolution RGB MAE mean 26.905 levels out of 255, range 12.064–62.020. The four-panel detective manga (27) is the largest deviation across all three scales; the diner (14) is the smallest. Mean luma Laplacian variance (Suite four-neighbour filter) rises from 514.16 to 1763.83. This is a signal of high-frequency change and requires visual interpretation. The thumbnail scores are specific to this Base protocol.

MOSS Text Check (hybrid Qwen, greedy, seed 0) read both requested strings literally in both variants: OPEN (14) and VISIT THE FJORDS (34). This tests the requested strings only. Human preference and composition review are pending. phase1/nvfp4_comparison_01 contains summary.json, pairs.csv, text_check.json, the two loader timings, blind_pairs.jpg and the separate A-side key. The 1024 px PNGs in each render directory are available for full-size inspection.

### Blind quality review by HaDeS — 2026-11-21

On the ten-pair sheet, HaDeS marked 00B, 06A, 10B, 14B, 20A, 25B, 27A, 30B, 34B and 35B as very poor quality. He judged the better-looking alternatives barely adequate overall. Decoding the recorded key assigns nine of the ten marked images to the NVFP4 candidate. The exception is 34B (BF16, fjord poster). These are paired visual judgments on one seed and this sheet; the reviewer gave no numerical scores. Even 14B (NVFP4), the pair with the lowest thumbnail difference, was marked very poor despite its exact text reading. This NVFP4 recipe falls short of the project's quality objective in this review. Retain its size and timing as comparison data. Absolute reference quality merits checking at native resolution before setting the acceptance threshold.

Review scale clarification from HaDeS: each 1024 x 1024 render was displayed as a 256 x 256 JPEG sheet tile, potentially smaller when the viewer fits the entire sheet. The 9/10 result describes choices at that viewing scale. The observation that even the preferred images looked marginal applies to those previews; absolute quality at native resolution remains unassessed. phase1/nvfp4_comparison_01/parejas_1024.zip contains the 20 original PNGs under the same A/B labels, with no resampling or re-encoding. The original key has already been disclosed.

### Native-resolution visual verdict from HaDeS — 2026-11-21

After reviewing the original 1024 x 1024 images, HaDeS marked all ten NVFP4 renders as unacceptable and judged the BF16 renders correct. He reported illegible text and artifacts that sometimes made the depicted content hard to recognize. The 10/10 count applies to the overall visual verdict; separate counts for individual defects were not supplied. This resolves the question left open by the thumbnail review, including pair 34.

MOSS Text Check matched the two requested strings (OPEN and VISIT THE FJORDS) with its automated reader. Those matches measure string recognition on two images. Human legibility and scene recognizability are assessed separately. Exclude this specific 168-projection NVFP4 Base recipe from quality candidates and retain its measurements as a rejected baseline. Scope: these ten prompts, seed 1001 and the recorded Base workflow.

## Native ConvRot W4A4 block projections on MOSS Base — 2026-11-21

Paired against the same phase1/bf16_01 references as the NVFP4 experiment above. Same ten prompts, seed 1001, 1024 square, er_sde/simple, 25 steps, CFG 2.5, Base SLG, hybrid Qwen and Flux2 VAE on RTX 5090. For every pair the saved graphs matched after removing the model filename. tools/moss_quant_nvfp4.py --format convrot_w4a4 used the installed TensorCoreConvRotW4A4Layout defaults (rotation groups of 256, quantization groups of 64, int4 multiplication, stochastic rounding off). All 168 block projections converted. The other 211 tensors matched source bytes, shapes and dtypes.

Checkpoint phase1/models/moss_base_convrot_w4a4_blocks.safetensors, SHA256 9866ee1cee8f77aae2de26e6c0d6500b2c628dd2404f4f59e8da489508f11014. Exact size 3,035,514,568 bytes. Audit: phase1/convrot_size_audit.json. Counted 83,480 completed convrot_w4a4_linear calls over ten samplings. First sampling + decode + finite check + RGB conversion 11.10 s, median of remaining nine 9.39 s; peak allocated CUDA bytes 10,739,221,504. Loader return 0.027 s with uncontrolled OS cache and deferred materialization; this excludes first generation.

RGB thumbnail L1 means at 64/16 px: 17.553% / 15.844%. Full-resolution mean absolute RGB difference: 47.841 levels of 255. Largest at all three scales: prompt 00 (30.554%, 30.306%, 78.157/255). Mean Laplacian variance 92.51 versus 514.16 in BF16. Text Check exact 0/2: no reading for OPEN, VISIT THE FOREST for VISIT THE FJORDS. BF16 exact 2/2. This recipe saves 291,954,928 bytes versus NVFP4, with higher mean image deviation and longer warm sampling. HaDeS subsequently judged this ConvRot W4A4 recipe visually worse overall than the previously rejected NVFP4 recipe on this test. No individual pair votes were reported for ConvRot. Exclude this recipe from the quality shortlist and retain its measurements as a baseline.

Evidence: phase1/convrot_01 (graphs, PNGs and timings), phase1/convrot_comparison_01 (metrics, text readback and private A-side key). Workspace root convrot_w4a4_parejas_1024.zip contains the 20 original full-resolution PNGs with per-pair randomized labels; every archived image was byte-verified against the corresponding original.

## Native W4A8 on MOSS Base — 2026-11-21

On RTX 5090, using the same Base protocol, ten prompts, seed 1001, 25 steps, CFG 2.5, er_sde/simple, SLG and 1024-square BF16 references as the preceding experiment. Converted the same 168 projections using stock AsymW4A8Int8Layout (four-bit symmetric weight quantization with codebook, group size 16, ConvRot group size 256, eight-bit activations). No prompt calibration. The 211 other tensors match BF16 byte for byte. The complete file phase1/models/moss_base_w4a8_blocks.safetensors occupies 3,332,833,584 bytes, SHA256 7b68d419a65b53f217b06fc5f2b1b7909dfbb253fac91093def38f57279d8e4e. Breakdown in phase1/w4a8_size_audit.json.

Stock loader returned after 0.104 s in a fresh process with uncontrolled OS cache and deferred materialization. Sampling + decoding + finite check + RGB conversion: 9.387 s first image, 7.607 s median warm. PyTorch peak allocated CUDA memory 11,011,812,352 bytes. The stock W4A8 operator completed 83,480 calls during sampling. Full per-image graphs and timings in phase1/w4a8_01.

Paired RGB L1 at 64 px: mean 10.420%, range 5.351–14.228%; at 16 px: mean 8.915%. Full-resolution MAE mean 30.104/255, worst 52.635/255 (manga, prompt 27). Mean luma Laplacian variance 236.72 vs BF16 514.16. Text Check returned literal matches for both OPEN and VISIT THE FJORDS. Mean RGB deviation is above NVFP4 and below ConvRot W4A4; native-resolution human assessment remains pending. Evidence in phase1/w4a8_comparison_01. All 20 anonymized PNGs in w4a8_parejas_1024.zip at the workspace root matched the corresponding source bytes.

### Native-resolution W4A8 review by HaDeS — 2026-11-21

HaDeS ranked W4A8 above NVFP4 visually, citing better scene coherence and readable lettering where NVFP4 was illegible. He found W4A8 too bright and below the project quality target. Keep it as the strongest visually reviewed four-bit baseline on these ten scenes. The reviewer gave an overall assessment without per-image votes.

Follow-up on brightness: mean full-resolution RGB8 luma, computed from decoded PNG values as 0.2126 R + 0.7152 G + 0.0722 B with equal weight per image, was 99.39/255 for BF16, 91.16 for NVFP4 and 114.15 for W4A8. W4A8 exceeded BF16 in 9/10 scenes, by +14.76 levels on average (paired range −5.52 to +27.17). This measures the resulting images, including composition changes. Paired values: phase1/w4a8_comparison_01/mean_luma.csv.

## Native W6A8 on MOSS Base — 2026-11-21

Same RTX 5090, 168 projection matrices, ten prompts and seed 1001 as W4A8 above. The saved per-pair graphs differ only in the DiT filename. Stock AsymW4A8Int8Layout, bits=6, codebook=False, default symmetric weights, 16-weight scale groups, rotation groups of 256 and six-bit scale search. The checkpoint records w6a8_int8. Verified packed int8 row lengths of 3K/4 for all 168 matrices and all 211 literal tensors byte for byte against BF16. File phase1/models/moss_base_w6a8_blocks.safetensors is 4,521,890,208 bytes, SHA256 4c6533ef6532f420ba53d9ce195189243b3518d79ea0134fd1eef46a0c27d7ca. Size audit in phase1/w6a8_size_audit.json.

The loader returned in 0.102 seconds (one fresh process, uncontrolled OS cache, before materialization). First sampling/decoding/finite check/RGB conversion took 9.713 s, median of nine warm runs 7.593 s. Peak PyTorch allocation 12,181,939,200 bytes. 83,480 successful calls to the shared W4/W6 linear operation (instrumentation field w4a8_mm_completed). Full run records: phase1/w6a8_01.

Mean paired RGB L1 at 64/16 px was 4.053% / 3.094%; full-size MAE 12.451/255. All ten 64 px differences fell relative to W4A8. Largest deviation was the macro watch, prompt 06 (10.367% at 64 px, 28.323/255 full-size). Mean luma Laplacian variance 497.99 vs BF16 514.16. On the full-size PNGs, mean luma was 102.08 vs BF16 99.39 and W4A8 114.15. Paired W6A8 minus BF16 was +2.70 on average, brighter in 8/10, spanning -4.18 to +8.27. Text Check matched OPEN and VISIT THE FJORDS literally. In the full-resolution review, HaDeS judged the visual loss minimal and all ten W6A8 images very similar to BF16. For this MOSS Base workflow and seed, W6A8 is the accepted visual benchmark. The target for the experimental format is comparable fidelity to BF16 at fewer than 4,521,890,208 bytes for the complete DiT checkpoint. Results and per-scene luma: phase1/w6a8_comparison_01. Workspace root w6a8_parejas_1024.zip contains all 20 original PNGs, byte-verified against their blinded assignments.
## Experimental codec pilot protocol (2026-11-21, before candidate scoring)

Deployment targets established from the accepted W6A8 Base run: complete DiT under 4,521,890,208 bytes, comparable full-resolution fidelity in human review, literal text correct on both historical cases. Report candidate mean and worst L1 at 64 px alongside W6A8 (4.053%, 10.367%), plus full-size error, luma, memory and speed. These are comparison points. Only complete-checkpoint image tests can establish acceptance.

First mechanism test: fixed 128 sampled output rows per matrix from the four projections of blocks 0/20/41, full input width. Fit dictionaries to separate rows. Calibration scenes 1 and 21; validation scenes 8 and 32; indices from prompts_40_variados.txt. Final acceptance prompts stay unused. Both candidates use exactly the same dictionaries, base codes, residual proposals and number of corrections, changing only the ranking. Primary readout: paired relative Frobenius error of the projection outputs to BF16 weights, FP32 accumulation, per matrix and validation scene. Advance to block-level testing if the equal-weight mean improves on both scenes. Report regressions per matrix. No claim about final image quality or superiority to W6A8 from this test.

### Vector codec v0 paired pilot results (2026-11-21)

Hardware and workflow: RTX 5090, BF16 Base, hybrid Qwen, pilot graph in phase0/base_offline_01/graph.json, seed 1001, 1024 square, 25 steps, CFG 2.5, er_sde/simple, SLG. tools/moss_codec_capture.py forced projection forwards for hooks in an isolated process. Final captures in phase2/capture_fullspan use projection invocation indices 0, 16, 32 and 48 of 50, with 48 evenly spaced image tokens per invocation (192 total). A preliminary first-half capture in phase2/capture_01 was excluded. Calibration: Havana street and Venice watercolor. Validation: snow leopard and pixel-art harbour. No decoded-image comparison in this pilot.

tools/moss_codec_pilot.py (seed 1121) used a 128-row disjoint dictionary-fit sample and a 128-row measured sample per matrix; the full column width is retained. Two 256-entry FP16 codebooks per matrix, four weights per vector, FP16 row RMS scale, 8-bit main index, one bitmap bit per group and an 8-bit residual index on exactly one quarter of groups. Main/residual dictionaries fit by ten Lloyd iterations each on 16,384 training vectors per matrix. The weight criterion ranks reduction in squared weight error, the activation criterion ranks reduction in local quadratic error using empirical 4-by-4 uncentered second moments per input group. Both account for BF16 decode rounding. Selection neglects correlations between groups; evaluation uses the complete sampled-row matmul, including cross-group contributions. Metric: norm of output difference / norm of BF16 weight reference output, with identical FP32 operands/accumulation and TF32 disabled; unweighted mean across matrix/scene cells.

| Held-out scene | Weight ranking | Activation ranking | Improved matrices |
|---|---:|---:|---:|
| Snow leopard | 19.2488% | 16.8910% | 12/12 |
| Pixel-art harbour | 19.1958% | 17.1433% | 12/12 |
| Equal-weight mean | 19.2223% | 17.0172% | 24/24 paired cells |

Relative error reduction 11.472%. Mean reduction by projection family: qkv 7.706%, attention output 11.342%, FFN up/gate 16.275%, FFN down 8.840%. The 24 cells share model weights and scenes; they are not independent replications. Both archives in phase2/vector_pilot_01 occupy exactly 2,357,208 bytes for 6,684,672 sampled weights (2.8210 bits/weight including header, dictionaries, scales and bitmap). tools/moss_vector_codec.py round-tripped each saved matrix bit-exactly against the encoder reconstruction on CPU and GPU. CPU checks also covered non-divisible widths, empty/all/partial masks and truncated bitmaps. Row mappings, run SHA-256 values and raw paired results in results.json; paired_errors.csv is the compact output.

Decision: activation-based selection clears the predeclared two-scene pilot gate. Proceed to complete-block tests against both the weight-only ranking and the accepted W6A8 reference before scaling up. The pilot does not quantify full-checkpoint size, accumulated denoiser error, image fidelity, or generation speed.

### Complete-block comparison with native W6A8 (2026-11-21)

RTX 5090, same core, BF16 Base pilot graph, hybrid encoder, 1024 square, seed 1001, 25 steps, CFG 2.5, er_sde/simple and SLG. Frozen pilot codebooks and calibration activations; full rows and columns in the four projections of blocks 0, 20 and 41. Global per-matrix ranking, fixed 25% corrections. Both archives cover 339,738,624 weights and measure 117,032,112 bytes. phase2/full_blocks_01/weights.safetensors SHA256 7df589ca8178e6e689e50195482439a9b71c1c430b3b7e617a48f42f4a403936; activations.safetensors SHA256 2b4d1c219cf8cf72ca102908a864be82183f4f7c453a6303887fc07dd3d06c84. Conversion: tools/moss_codec_full_blocks.py. Complete-model size remains extrapolated.

tools/moss_codec_capture.py --blocks saved the complete input, modulation, positional embedding, optional mask and output for 24 BF16 calls (two validation scenes, four invocation indices 0/16/32/48 and three blocks) in phase2/block_inputs_01. No downstream propagation of candidate errors. tools/moss_codec_block_replay.py re-executed stock MOSS blocks. BF16 reproduced all recorded outputs bit-exactly. W6A8 used the accepted checkpoint's actual packed weights and completed four native linear operations per call. Dense HaDeS weights were read from each archive. The numerator for both errors is the Frobenius norm of (candidate output minus reference output); denominators are the BF16 output norm and the BF16 update norm (reference output minus original input), respectively. Equal weight per recorded call.

| Block | Output error: weights / activations / W6A8 | Update error: weights / activations / W6A8 |
|---|---|---|
| 0 | 22.936 / 23.036 / 0.557% | 36.684 / 35.199 / 1.622% |
| 20 | 3.620 / 3.139 / 0.299% | 31.138 / 27.005 / 2.578% |
| 41 | 59.611 / 61.052 / 2.125% | 70.116 / 71.833 / 2.501% |
| Mean | 32.661 / 33.087 / 0.952% | 45.543 / 44.846 / 1.840% |

Native W6A8 was closer in all 24 calls. Activation ranking improved over weight ranking in 10/24 calls; its average residual-update improvement did not produce an average block-output improvement. Diagnostic run --isolate-final: only one activation-ranked projection quantized at a time, other three BF16. Block 41 mean output error: qkv 11.512%, o 14.771%, ffn_up_gate 42.265%, ffn_down 53.568%. These isolated errors do not add. Raw paired measurements: phase2/full_blocks_01/block_errors.csv and block41_isolation.csv. Stop full-checkpoint conversion of uniform v0. A revised codec should protect the FFN projections and compete with native W6A8 on these block tests, then verify generalization on fresh scenes. This experiment reports block errors, not visual quality.

### Mixed HaDeS v0 attention + native W6A8 FFN replay (2026-11-21)

Exploratory test on the same RTX 5090, core, frozen BF16 block captures (`phase2/block_inputs_01`, 24 calls across blocks 0, 20, 41, two development validation scenes `val_pixel` and `val_wildlife`, invocation indices 0/16/32/48), and checkpoints (`mossImage_base_bf16.safetensors`, `phase1/models/moss_base_w6a8_blocks.safetensors`, `phase2/full_blocks_01/activations.safetensors`). Adapted `tools/moss_codec_block_replay.py` (`--mixed --serialize-mixed-dir`) to keep BF16 norms from `source`, load dense BF16-decoded `proj.qkv` and `proj.o` from `activations.safetensors`, and load native W6A8 `proj.ffn_up_gate` and `proj.ffn_down` from `w6`.

Verification: all 24 calls finite; `bf16` control reproduced `data["y"]` bit-exactly (`0.000%` error, `0` native `w4a8_int8_linear` calls/call); `w6` dispatched `4` native calls/call; `mixed_attn_hades_ffn_w6` dispatched exactly `2` native FFN calls/call.

| Variant | Block 0 out / upd | Block 20 out / upd | Block 41 out / upd | Mean out / upd (24 calls) |
|---|---:|---:|---:|---:|
| BF16 | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% |
| Native W6A8 | 0.433% / 0.441% | 0.299% / 2.578% | 2.125% / 2.501% | 0.952% / 1.840% |
| Mixed (HaDeS v0 attn + W6A8 FFN) | 11.111% / 11.309% | 1.624% / 14.047% | 19.147% / 22.612% | 10.628% / 15.989% |

By scene (mean across 12 calls): `val_pixel` output 10.876% / update 16.154% (W6A8: 0.958% / 1.832%); `val_wildlife` output 10.379% / update 15.824% (W6A8: 0.946% / 1.849%).

Serialized 12-projection archive `phase2/mixed_attn_hades_ffn_w6_01/mixed_blocks.safetensors`: 223,291,540 bytes total (39,026,688 B HaDeS v0 attention + 184,258,692 B W6A8 FFN + 6,160 B header/metadata), vs 276,418,824 tensor bytes for the 12 W6A8 projections (92,160,132 B attention + 184,258,692 B FFN) and 117,032,112 B for uniform HaDeS v0 (`activations.safetensors`). Extrapolating the 3-block tensor size (x14) plus 651,935,808 literal bytes yields ~3,777,931,128 bytes (excluding full-model header; extrapolated, not generated).

Decision (pre-declared gate: mean output error <= 3.0% and block 41 <= 5.0%): failed. Protecting FFN with W6A8 reduced mean output error from 33.087% to 10.628%, but HaDeS v0 attention alone remains ~11x above W6A8 (0.952%). Do not scale this v0 attention representation to full-model or fresh-scene image tests; redesign the attention representation as well. Evidence: `phase2/mixed_attn_hades_ffn_w6_01/{mixed_block_errors.csv,size_breakdown.json,mixed_blocks.safetensors,replay.log}`.

### Vector codec v1 screening: subgroup scales and 2D/4D capacity (2026-11-22)

Exploratory screen via `tools/moss_codec_v1_screen.py` on the same RTX 5090, core, frozen BF16 inputs (`phase2/block_inputs_01`, 24 calls across blocks 0, 20, 41), calibration captures (`phase2/capture_fullspan`, seed 1121), and controls (`bf16`, `w6`). Four v1 variants tested across all 12 projections of blocks 0, 20, and 41 (256-entry FP16 codebooks, 10 Lloyd iterations on 16,384 vectors from 256 sampled rows per matrix, BF16 norms preserved):

- `v1_g64_4d_r25`: subgroup RMS scale `g=64`, 4D base + 25% 4D residual selected by activations (`127,458,696` B; extrapolated 42 blocks: `2,436,251,712` B).
- `v1_g64_4d_r100`: subgroup RMS scale `g=64`, 4D base + 100% 4D residual (`180,541,736` B; extrapolated: `3,179,429,952` B).
- `v1_g64_2d_r100`: subgroup RMS scale `g=64`, 2D 1-stage (`180,502,456` B; extrapolated: `3,178,913,856` B; equal-byte control to `v1_g64_4d_r100`).
- `v1_g16_2d_r100`: subgroup RMS scale `g=16`, 2D 1-stage (`212,353,008` B; extrapolated: `3,624,820,800` B).

| Variant | Block 0 out / upd | Block 20 out / upd | Block 41 out / upd | Mean out / upd (24 calls) | 3-block file bytes |
|---|---:|---:|---:|---:|---:|
| `bf16` | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | — |
| `w6` (native W6A8) | 0.433% / 0.441% | 0.299% / 2.578% | 2.125% / 2.501% | 0.952% / 1.840% | 276,418,824 (tensors) |
| `v1_g64_4d_r25` | 14.489% / 14.749% | 3.399% / 29.269% | 41.448% / 48.762% | 19.779% / 30.926% | 127,458,696 |
| `v1_g64_4d_r100` | 13.223% / 13.460% | 2.735% / 23.482% | 41.267% / 48.651% | 19.075% / 28.531% | 180,541,736 |
| `v1_g64_2d_r100` | 24.236% / 24.670% | 3.009% / 25.789% | 57.906% / 68.229% | 28.384% / 39.562% | 180,502,456 |
| `v1_g16_2d_r100` | 14.450% / 14.708% | 2.204% / 18.875% | 36.685% / 43.214% | 17.779% / 25.599% | 212,353,008 |

Verification: all 24 calls finite per variant; `bf16` bit-exact (`0` native calls); `w6` `4` native calls/call; v1 variants `0` native calls/call and finite round-trip decode.

Findings and decision: (1) Replacing row-wide RMS scale with `g=64` subgroup scale alone cut mean output error from `33.087%` (v0) to `19.779%`. (2) At equal bytes (`~180.5 MB`), 2-stage 4D RVQ (`19.075%`) beat 1-stage 2D VQ (`28.384%`). (3) All four v1 designs failed the pre-declared `<= 3.0%` mean / `<= 5.0%` block-41 gate because 256-entry 2D/4D codebooks only provide ~4-bit-equivalent resolution (~16 levels/weight) on unrotated weights, far below W6A8's 64 levels/weight. Next step: test higher-resolution representations (e.g., 5–6 bit scalar/rotated quantization or 3-stage / larger-codebook VQ with orthogonal rotation) against W6A8 on `phase2/block_inputs_01`. Evidence: `phase2/v1_screen_01/{v1_block_errors.csv,v1_size_summary.json,*.safetensors}` and `phase2/v1_screen_01.log`.

### Hadamard-rotated (FWHT-64) v2 screening on blocks 0, 20, 41 (2026-11-22)

Exploratory screen via `tools/moss_codec_v2_screen.py` on the same RTX 5090, core, frozen BF16 inputs (`phase2/block_inputs_01`, 24 calls), and controls (`bf16`, `w6`). Applied an orthogonal 64x64 Sylvester Hadamard rotation (`FWHT-64`, zero file overhead) per subgroup of 64 weights before encoding, comparing 4D 2-stage RVQ (`v2_fwht64_4d_s2`, seed 1121, `4.25 bpw`) against bit-packed symmetric scalar quantization at 4, 5, and 6 bits (`v2_fwht64_q4` at `4.25 bpw`, `v2_fwht64_q5` at `5.25 bpw`, `v2_fwht64_q6` at `6.25 bpw`), with exact round-trip pack/unpack and BF16 norms preserved.

| Variant | Block 0 out / upd | Block 20 out / upd | Block 41 out / upd | Mean out / upd (24 calls) | 3-block file bytes (extrap. 42 bl.) |
|---|---:|---:|---:|---:|---|
| `bf16` | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | — |
| `w6` (native W6A8) | 0.433% / 0.441% | 0.299% / 2.578% | 2.125% / 2.501% | 0.952% / 1.840% | 276,418,824 B tensors (4,521,890,208 B) |
| `v2_fwht64_4d_s2` | 3.411% / 3.472% | 1.357% / 11.723% | 9.523% / 11.193% | 4.764% / 8.796% | 180,541,688 B (~3,179,429,952 B) |
| `v2_fwht64_q4` | 0.885% / 0.900% | 1.178% / 10.202% | 8.720% / 10.249% | 3.594% / 7.117% | 180,489,024 B (~3,178,741,824 B) |
| `v2_fwht64_q5` | 0.682% / 0.694% | 0.560% / 4.841% | 3.971% / 4.664% | **1.737% / 3.400%** | 222,956,352 B (~3,773,284,416 B) |
| `v2_fwht64_q6` | 0.368% / 0.375% | 0.312% / 2.708% | 2.139% / 2.516% | **0.940% / 1.866%** | 265,423,680 B (~4,367,827,008 B) |

Verification: all 24 calls finite per variant; `bf16` bit-exact (`0` native calls); `w6` `4` native calls/call; v2 variants `0` native calls/call and finite round-trip decode.

Findings and decision: (1) Adding `FWHT-64` alone cut 4D 2-stage RVQ mean output error from `19.075%` (`v1_g64_4d_r100`) to `4.764%` at identical bytes. (2) At equal bytes (`4.25 bpw`, `~180.5 MB`), rotated 4-bit scalar (`3.594%`) beat rotated 4D RVQ (`4.764%`) without codebooks. (3) Both `v2_fwht64_q5` (`1.737%` mean, `3.971%` block 41, `~3.77 GB` extrapolated) and `v2_fwht64_q6` (`0.940%` mean, `2.139%` block 41, matching `w6`'s `0.952%` at `~4.37 GB` extrapolated) pass the pre-declared `<= 3.0%` mean / `<= 5.0%` block-41 gate. Next step: verify generalization on fresh unseen scenes and blocks before full-model conversion and image testing. Evidence: `phase2/v2_screen_01/{v2_block_errors.csv,v2_size_summary.json,*.safetensors}` and `phase2/v2_screen_01.log`.

### Fresh-scene generalization of FWHT-64 5-bit and 6-bit (2026-11-22)

Confirmatory out-of-sample test on 3 unseen prompts from `I:/HaDeS_MOSS/prompts/prompts_40_variados.txt` (`fresh_portrait=2`, `fresh_bw=12`, `fresh_ukiyoe=22`; unused in `phase1` and `phase2/capture_fullspan`). `tools/moss_codec_capture.py --blocks` recorded 36 BF16 block calls (3 scenes x 3 blocks x 4 invocations) in `phase2/block_inputs_fresh_01`. `tools/moss_codec_v2_screen.py --replay-from phase2/v2_screen_01` replayed the already-serialized `v2_fwht64_q5.safetensors` and `v2_fwht64_q6.safetensors` archives alongside `bf16` and `w6`.

| Variant | Block 0 out / upd | Block 20 out / upd | Block 41 out / upd | Mean out / upd (36 calls) | Per-scene out (portrait / bw / ukiyoe) |
|---|---:|---:|---:|---:|---|
| `bf16` | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% / 0.000% |
| `w6` (native W6A8) | 0.444% / 0.452% | 0.305% / 2.725% | 2.159% / 2.567% | 0.969% / 1.915% | 1.030% / 0.910% / 0.967% |
| `v2_fwht64_q5` | 0.640% / 0.652% | 0.576% / 5.131% | 3.958% / 4.696% | **1.725% / 3.493%** | 1.780% / 1.710% / 1.684% |
| `v2_fwht64_q6` | 0.419% / 0.427% | 0.336% / 3.001% | 2.129% / 2.528% | **0.961% / 1.985%** | 0.977% / 0.958% / 0.948% |

Verification: all 36 calls finite per variant; `bf16` bit-exact (`0` native calls); `w6` `4` native calls/call; `v2_fwht64_q5` and `v2_fwht64_q6` `0` native calls/call.

Decision: both candidates generalize cleanly to unseen scenes, clearing the pre-declared confirmation gate (`q5` `1.725% <= 3.0%`, block 41 `3.958% <= 5.0%`; `q6` `0.961% <= 1.5%`, matching `w6`'s `0.969%`). Advance to Phase 3: convert complete MOSS Base BF16 checkpoints (including `v2_fwht64_q5`, `~3.77 GB` extrapolated) and evaluate full-model image fidelity on Base and Turbo. Evidence: `phase2/v2_fresh_01/v2_block_errors.csv`, `phase2/v2_fresh_01.log`, `phase2/block_inputs_fresh_01.log`.

## Phase 3: Complete MOSS Base FWHT-64 5-bit checkpoint and 10-scene evaluation (2026-11-22)

Same RTX 5090, core, hybrid Qwen, Flux2 VAE, ten Base prompts (`0,6,10,14,20,25,27,30,34,35`), seed 1001, 1024 square, 25 steps, CFG 2.5, er_sde/simple, Base SLG, paired against `phase1/bf16_01`. Conversion: `tools/moss_codec_v2_convert.py --bits 5` quantized all 168 block projections (`FWHT-64`, `g=64`, symmetric 5-bit packed `[-15, 15]`) and preserved all 211 other tensors byte-for-byte. Packed archive `phase3/models/moss_base_fwht64_q5_blocks.safetensors`: **3,773,344,112 bytes** (SHA-256 `608f91dd737c28af3a7b1632e2495c5e8b688f377832de89b126b7abe3185631`; 2,972,712,960 B packed + 148,635,648 B scales + 651,935,808 B literals + 59,696 B header/metadata), saving **748,546,096 bytes** vs W6A8 (`4,521,890,208` B). Round-trip decode verified bit-exact per matrix against the in-memory reconstruction; for Phase 3 format-quality isolation before implementing a deferred loader, `tools/moss_quant_grid.py` rendered the dense BF16 reconstruction (`moss_base_fwht64_q5_dense_bf16.safetensors`, 10,164,655,808 B).

`tools/moss_quant_compare.py` vs `phase1/bf16_01`:
- **L1 @ 64 px:** mean **6.856%** (median 6.768%, range 3.251%–11.158%, worst prompt 27) — vs W6A8 `4.053%`, NVFP4 `9.103%`, W4A8 `10.420%`.
- **L1 @ 16 px:** mean **6.084%** (range 2.715%–9.498%).
- **Full-size RGB MAE:** mean **19.653/255** (median 18.432/255, range 8.904–39.761/255) — vs W6A8 `12.451/255`, NVFP4 `26.905/255`, W4A8 `30.104/255`.
- **Mean luma Laplacian variance:** **431.25** (vs BF16 `514.16`, W6A8 `497.99`).
- **Mean full-size RGB8 luma:** **86.78/255** vs BF16 `99.39/255` (`-12.61` levels on average, darker in 10/10 scenes, range `-24.66` to `-3.44`).
- **MOSS Text Check:** exact literal match **2/2** (`OPEN` on 14, `VISIT THE FJORDS` on 34).

Evidence: `phase3/fwht64_q5_size_audit.json`, `phase3/fwht64_q5_01`, `phase3/fwht64_q5_comparison_01/{summary.json,pairs.csv,text_check.json,blind_pairs.jpg,blind_key_A.json}`, and workspace root `fwht64_q5_parejas_1024.zip` (SHA-256 `703c3f4ddbcb961f186352e5939862a8d73ebe44166f0583debdabbe086c9235`) for HaDeS blind native-resolution review.

### Blind native-resolution review by HaDeS — 2026-11-22

After inspecting the 10 full-resolution pairs in `fwht64_q5_parejas_1024.zip`, HaDeS judged the pairs very close ("son muy cercanos") and requested the key (`blind_key_A.json` disclosed afterwards: `A = BF16` on `0, 6, 20, 27, 30`; `A = FWHT-64 5-bit` on `10, 14, 25, 34, 35`). Next: test `FWHT-64 5-bit` on `HaDeS_MOSS_v1.0_Turbo` (8 steps, CFG 1) and validate the pure-PyTorch `MODEL` loader (Phase 4: load time, VRAM, and reconstruction cost).

### Higher-resolution (`1152x1536`) Base evaluation of FWHT-64 5-bit (2026-11-22)

Same ten Base prompts, seed 1001, 25 steps, CFG 2.5, er_sde/simple, Base SLG, hybrid Qwen, Flux2 VAE, and dense BF16-decoded `FWHT-64 5-bit` (`moss_base_fwht64_q5_dense_bf16.safetensors`), rendered at `1152x1536` (`phase3/graph_1152x1536.json`) against fresh BF16 renders (`phase3/bf16_1152x1536_01`).

- **L1 @ 64 px:** mean **8.301%** (median 8.539%, range 4.782%–12.344%, max prompt 34).
- **L1 @ 16 px:** mean **7.592%** (median 8.212%, range 3.838%–11.940%).
- **Full-size RGB MAE:** mean **23.249/255** (median 22.792/255, range 12.498–39.919/255).
- **Mean luma Laplacian variance:** **700.72** (vs BF16 `737.81`).
- **Mean full-size RGB8 luma:** **82.68/255** vs BF16 `100.40/255` (`-17.72` levels on average, darker in 10/10 scenes, range `-29.92` to `-9.06`).
- **MOSS Text Check:** exact literal match **2/2** (`OPEN` on 14, `VISIT THE FJORDS` on 34).

Blinded full-resolution 1152x1536 pairs: `fwht64_q5_parejas_1152x1536.zip` (SHA-256 `85dd5a010e469b691ab4d7f19dcd4174400b7812e2b9dd3d7c49f4d7e91bc784`); private key kept unopened in `phase3/fwht64_q5_comparison_1152x1536_01/blind_key_A.json` pending HaDeS review.

Human review (HaDeS, 2026-11-22): judged the `1152x1536` pairs quite close ("igual que antes, son bastante cercanas"); `blind_key_A.json` remains unopened. Next: test `FWHT-64 5-bit` on `HaDeS_MOSS_v1.0_Turbo` (8 steps, CFG 1) and implement/benchmark the pure-PyTorch `MODEL` loader (Phase 4).

### HaDeS MOSS v1.0 Turbo FWHT-64 5-bit evaluation at 1024x1024 (2026-11-22)

Converted `HaDeS_MOSS_v1.0_Turbo.safetensors` (`10,164,656,216` B, SHA-256 `cfd7e0db798616954112604d28bcc55bf1adf56851d07f112fc786876c541e9e`) with `tools/moss_codec_v2_convert.py --bits 5` to `phase3/models/moss_v1_turbo_fwht64_q5_blocks.safetensors`: **3,773,343,976 bytes** (SHA-256 `5ff7ed8bb416f8ac361e22160ff82281bde26b633271395d3ac6199ccd5ab48d`; 168 quantized matrices + 210 literal tensors). Rendered the ten `phase1` prompts (`1024x1024`, seed 1001, 8 steps, CFG 1.0, `euler`/`simple`, hybrid Qwen, Flux2 VAE) using the dense BF16 reconstruction (`phase3/turbo_fwht64_q5_01`) vs `HaDeS_MOSS_v1.0_Turbo.safetensors` (`phase3/turbo_bf16_01`).

- **L1 @ 64 px:** mean **6.404%** (median 7.072%, range 2.984%–9.152%, max prompt 6).
- **L1 @ 16 px:** mean **4.597%** (median 4.527%, range 2.391%–7.627%).
- **Full-size RGB MAE:** mean **22.120/255** (median 22.451/255, range 12.022–35.056/255).
- **Mean luma Laplacian variance:** **1502.19** (vs Turbo BF16 `1594.84`).
- **Mean full-size RGB8 luma:** **131.48/255** vs Turbo BF16 `132.58/255` (`-1.10` levels on average, range `-6.70` to `+9.54`, brighter in 3/10).
- **MOSS Text Check:** exact literal match **2/2** (`OPEN` on 14, `VISIT THE FJORDS` on 34).

Blinded 1024x1024 pairs: `turbo_fwht64_q5_parejas_1024.zip` (SHA-256 `b5c8e50996eab9c5e10e38d315ac122dab3b7448b2476ca00afccd27d5cc297a`); private key kept unopened in `phase3/turbo_fwht64_q5_comparison_01/blind_key_A.json` pending HaDeS review.

Human review (HaDeS, 2026-11-22): accepted `FWHT-64 5-bit` for its file size (`3.77 GB`) on `HaDeS_MOSS_v1.0_Turbo` ("Estoy conforme. Es una calidad aceptable para el peso."). `blind_key_A.json` remains unopened. Ready for Phase 4 (`MODEL` loader in pure PyTorch, VRAM/load/decode benchmarks, and LoRA regression checks).

## Native mixed-precision priority (W4A8 + W6A8, no custom loader)

### Native W4A8 vs W6A8 sensitivity and mixability screen (2026-11-22)

Exploratory screen via `tools/moss_native_mix_screen.py` on the 36 unseen BF16 block calls (`phase2/block_inputs_fresh_01`, blocks 0, 20, 41), mixing `asym_w4a8_int8` (`phase1/models/moss_base_w4a8_blocks.safetensors`) and `w6a8_int8` (`phase1/models/moss_base_w6a8_blocks.safetensors`) inside a single `Block` with `comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16)` and BF16 norms.

| Variant | Block 0 out / upd | Block 20 out / upd | Block 41 out / upd | Mean out / upd |
|---|---:|---:|---:|---:|
| `bf16` | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% | 0.000% / 0.000% |
| `w6` (all W6A8) | 0.444% / 0.452% | 0.305% / 2.725% | 2.159% / 2.567% | 0.969% / 1.915% |
| `w4` (all W4A8) | 1.293% / 1.318% | 0.817% / 7.263% | 5.970% / 7.085% | 2.693% / 5.222% |
| `w4_attn_w6_ffn` | 1.133% / 1.154% | 0.529% / 4.719% | 5.332% / 6.340% | 2.331% / 4.071% |
| `w6_attn_w4_ffn` | 1.079% / 1.099% | 0.683% / 6.072% | 3.418% / 4.044% | **1.727% / 3.739%** |

Block 41 single-projection W4A8 isolation (other three W6A8, 12 calls): `qkv` **4.258%**, `o` **3.801%**, `ffn_up_gate` **2.795%**, `ffn_down` **2.673%**.

Verification and findings: all mixed W4A8+W6A8 blocks loaded cleanly and dispatched exactly `4` native `w4a8_int8_linear` calls per block call. Contrary to `v0` (where FFN dominated), in native `AsymW4A8Int8Layout` **attention (`qkv`, `o`) is more sensitive than FFN**. Because attention is only 1/3 of each block's weights, `w6_attn_w4_ffn` extrapolates to **~3.73 GB** across 42 blocks (leaving ~70 MB under the `~3.80 GB` target to also protect late-block FFN if needed) while matching `FWHT-64 5-bit`'s block error (`1.727%` vs `1.725%`). Evidence: `phase4_native_mix/sensitivity_01/native_mix_errors.csv` and `phase4_native_mix/sensitivity_01.log`.

### Native mixed-precision v1 (`w6_attn + w4_ffn + ffn_w6_38_41`) on MOSS Base 1024x1024 (2026-11-22)

Built `phase4_native_mix/models/moss_base_native_mix_v1.safetensors` via `tools/moss_native_mix_convert.py` (**3,804,677,908 bytes**, SHA-256 `f60057040276935bad18d1450f7c08995168499ef99b6b759b7a5b775f03f2e1`; 92 `w6a8_int8` tensors = 1,535,920,104 B, 76 `asym_w4a8_int8` tensors = 1,616,722,692 B, 211 literal tensors = 651,935,808 B, 99,304 B header/metadata including `hades/recipe`). Loaded directly with stock `UNETLoader` and rendered the ten `phase1` Base prompts (`1024x1024`, seed 1001, 25 steps, CFG 2.5, `er_sde/simple`, Base SLG) against `phase1/bf16_01`:

- **Native kernel dispatch:** **`83,480`** completed `w4a8_int8_linear` calls across the 10 samplings (100% native path).
- **Speed & VRAM:** first sampling `8.944 s`, median warm **`7.034 s`** (vs BF16 `14.657 s`, **2.08x faster**); peak allocated CUDA memory **`11,462,130,688` B** (vs BF16 `17,813,873,664` B, **-6.35 GB**).
- **L1 @ 64 px:** mean **6.731%**, median **5.693%** (vs W4A8 `10.420%`, FWHT-64 5-bit `6.856%` / median `6.768%`, W6A8 `4.053%`).
- **L1 @ 16 px:** mean **5.424%**, median **4.787%** (vs FWHT-64 5-bit `6.084%`).
- **Full-size RGB MAE:** mean **20.108/255**, median **17.189/255** (vs W4A8 `30.104/255`, FWHT-64 5-bit `19.653/255`).
- **Mean luma Laplacian variance:** **361.87** (vs BF16 `514.16`, W4A8 `236.72`).
- **Mean full-size RGB8 luma:** **107.18/255** vs BF16 `99.39/255` (`+7.79` levels, brighter in 10/10, range `+2.81` to `+22.92` — halving W4A8's `+14.76` shift and avoiding FWHT-64 5-bit's `-12.61` darkening).
- **MOSS Text Check:** exact literal match **2/2** (`OPEN` on 14, `VISIT THE FJORDS` on 34).

Blinded 1024x1024 pairs: `native_mix_base_parejas_1024.zip` (SHA-256 `6ca57b383d03b1cfc16e507ad0872c7017eb26e32c9fb1077b61423e14f50df1`); private key kept unopened in `phase4_native_mix/base_1024_comparison_01/blind_key_A.json` pending HaDeS review.

Human review (HaDeS, 2026-11-22) and verification: in blind review of `native_mix_base_parejas_1024.zip`, both models appear equal in brightness/darkness by eye (`blind_key_A.json` remains unopened). `H:/Comfy_UI_V61/ComfyUI/models/diffusion_models/HMS_base_v1.safetensors` (3,804,677,908 B) is a byte-identical copy of `phase4_native_mix/models/moss_base_native_mix_v1.safetensors` (both SHA-256 `f60057040276935bad18d1450f7c08995168499ef99b6b759b7a5b775f03f2e1`). Per-scene RGB8 mean luma (`phase4_native_mix/base_1024_comparison_01/mean_luma.csv`, `0.2126 R + 0.7152 G + 0.0722 B`): `00` 59.7 vs 65.7 (`+6.04`), `06` 54.0 vs 63.0 (`+9.00`), `10` 40.2 vs 45.1 (`+4.94`), `14` 26.3 vs 31.1 (`+4.84`), `20` 79.6 vs 86.9 (`+7.28`), `25` 124.5 vs 147.4 (`+22.92`), `27` 184.5 vs 187.8 (`+3.31`), `30` 85.5 vs 97.5 (`+11.95`), `34` 146.2 vs 149.0 (`+2.81`), `35` 193.4 vs 198.2 (`+4.83`) — brighter in 10/10, mean `+7.79`, median `+5.49` (scene 25 inflates the mean; small steady bias, not noticeable to HaDeS by eye; monitored for calibration, non-blocking). Open item noted: Laplacian variance `361.87` vs BF16 `514.16` (-30%; W6A8 `497.99`, FWHT-5 `431.25`).

### Native mixed-precision v1 on HaDeS MOSS v1.0 Turbo 1024x1024 (2026-11-22)

Converted `HaDeS_MOSS_v1.0_Turbo.safetensors` via `tools/moss_native_mix_convert.py --protected-ffn-blocks 38-41` to `phase4_native_mix/models/moss_v1_turbo_native_mix_v1.safetensors`: **3,804,678,060 bytes** (SHA-256 `8ac061064f95968799c022f39943db6e0a4309d53f15fa9a83801fd56e99238a`). Loaded via stock `UNETLoader` and rendered the ten `phase1` prompts (`1024x1024`, seed 1001, 8 steps, CFG 1.0, `euler`/`simple`, hybrid Qwen, Flux2 VAE) against `phase3/turbo_bf16_01`:

- **Native kernel dispatch:** **`13,440`** completed `w4a8_int8_linear` calls across 10 samplings (100% native path).
- **Speed & VRAM:** first sampling `5.783 s`, median warm **`1.266 s`** (vs Turbo BF16 `2.543 s`, **2.01x faster**); peak allocated CUDA memory **`11,462,130,688` B** (vs BF16 `17,813,873,664` B, **-6.35 GB**).
- **L1 @ 64 px:** mean **6.181%**, median **5.981%** (vs FWHT-64 5-bit `6.404%` / median `7.072%`).
- **L1 @ 16 px:** mean **4.618%**, median **4.770%**.
- **Full-size RGB MAE:** mean **21.219/255**, median **20.509/255** (vs FWHT-64 5-bit `22.120/255`).
- **Mean luma Laplacian variance:** **1251.36** (vs Turbo BF16 `1594.84`).
- **Mean full-size RGB8 luma** (`phase4_native_mix/turbo_1024_comparison_01/mean_luma.csv`): mean **`+2.83`**, median **`+1.42`**, brighter in `8/10` (`00` 132.6 vs 134.7 `+2.08`; `06` 99.5 vs 99.9 `+0.43`; `10` 51.7 vs 56.3 `+4.57`; `14` 64.7 vs 62.5 `-2.18`; `20` 134.4 vs 130.0 `-4.42`; `25` 136.4 vs 147.3 `+10.94`; `27` 182.5 vs 184.2 `+1.65`; `30` 133.7 vs 147.0 `+13.35`; `34` 182.9 vs 183.6 `+0.74`; `35` 207.4 vs 208.6 `+1.20`).
- **MOSS Text Check:** exact literal match **2/2** (`OPEN` on 14, `VISIT THE FJORDS` on 34).

Blinded 1024x1024 pairs: `native_mix_turbo_parejas_1024.zip` (SHA-256 `e0f7c1f3ccff5abe8d8dc2024734d5508e0d38738f390b6d1e36536770edb817`); private key kept unopened in `phase4_native_mix/turbo_1024_comparison_01/blind_key_A.json` pending HaDeS review.

### Protected FFN sweep in Base: `ffn30` (`30-41`) and `ffn20` (`20-41`) (2026-11-22)

Built `phase4_native_mix/models/moss_base_native_mix_ffn30.safetensors` (`--protected-ffn-blocks 30-41`, **3,955,670,084 bytes**, SHA-256 `90f83f76399c01666d5b7a49fcadc90b0e4bc830a07b8cb2fa48b01aa3171a44`) and `moss_base_native_mix_ffn20.safetensors` (`--protected-ffn-blocks 20-41`, **4,144,410,304 bytes**, SHA-256 `ced7665ead90185259bd3a2d0c259888888617ad29014598ae9e3fabcfde2e28`), and rendered the ten `phase1` Base prompts (`1024x1024`, seed 1001, 25 steps, CFG 2.5, `er_sde/simple`, Base SLG) via stock `UNETLoader` (`83,480` `w4a8_int8_linear` calls each) against `phase1/bf16_01`:

| Mix | Protected FFN | Size (bytes) | L1 @ 64 px | MAE / 255 | Luma diff (mean / med) | Laplacian var | Warm s | Peak VRAM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `v1` | `38-41` | 3,804,677,908 | 6.731% | 20.108 | +7.79 / +5.49 (10/10) | 361.87 | 7.034 | 11.462 GB |
| `ffn30` | `30-41` | 3,955,670,084 | 5.327% | 16.644 | +3.01 / +2.73 (9/10) | 408.39 | 7.067 | 11.613 GB |
| `ffn20` | `20-41` | 4,144,410,304 | 4.725% | 14.657 | +2.13 / +2.08 (8/10) | 432.04 | 7.087 | 11.802 GB |
| `W6A8` | `0-41` | 4,521,890,208 | 4.053% | 12.451 | +2.70 / — (8/10) | 497.99 | 7.593 | 12.182 GB |

Per-scene `mean_luma.csv` and `summary.json` saved in `phase4_native_mix/base_ffn30_comparison_01` and `phase4_native_mix/base_ffn20_comparison_01` (no blind ZIPs generated yet).

### Native Mix v1 vs ffn30: text (2026-11-22)

Converted `HaDeS_MOSS_v1.0_Turbo.safetensors` with `--protected-ffn-blocks 30-41` to `phase4_native_mix/models/moss_v1_turbo_native_mix_ffn30.safetensors` (**3,955,670,236 bytes**, SHA-256 `ffdae75512091d90447855034c6ac19c3b9cc2fb820e56a4f8d70c5c7fac96c5`). Rendered 8 text prompts (`phase5_text/prompts_text.txt`, 11 expected strings per seed) across 3 seeds (`1001, 1002, 1003`, `1024x1024`, hybrid Qwen, Flux2 VAE) on Base (25 steps, CFG 2.5, `er_sde/simple`, SLG) and Turbo (8 steps, CFG 1.0, `euler/simple`) for `bf16`, `v1`, and `ffn30` (144 images total), scored with MOSS Text Check (`tools/moss_text_score_sheets.py`):

| Family | Model | Exact | Close | Missing | Outside box | Failures |
|---|---|---:|---:|---:|---:|---|
| Base | `bf16` | 33 | 0 | 0 | 0 | — |
| Base | `v1` (`38-41`) | 33 | 0 | 0 | 0 | — |
| Base | `ffn30` (`30-41`) | 32 | 1 | 0 | 0 | `p04/s1003`: `THE LAST NIGHT` -> `THE NIGHT` (`close`) |
| Turbo | `bf16` | 33 | 0 | 0 | 0 | — |
| Turbo | `v1` (`38-41`) | 33 | 0 | 0 | 0 | — |
| Turbo | `ffn30` (`30-41`) | 33 | 0 | 0 | 0 | — |

`ffn30` does not improve text rendering over `v1` (`v1` achieves `66/66` exact across Base and Turbo vs `65/66` for `ffn30`). Comparison sheets (`BF16 | v1 | ffn30`, 3 seeds per prompt): `phase5_text/sheets/{base,turbo}_p00..07.jpg`. Evidence: `phase5_text/text_summary.json`, `phase5_text/text_details.csv`.

## HMS v1 calibration — 2026-11-22

HMS v1 is the uncalibrated native ffn30 recipe. Four calibration prompts (zero-based IDs 1, 21, 3, 23) per family with independent BF16 Base and Turbo traces. Each trace covers 42 blocks × four projections, 48 image positions at four invocation indices per batch element. Full per-projection counts and indices: phase6_calib/run01/{base,turbo}/cal_*.json. Base historical cross-check (24 scene/projection combinations): relative differences in ConvRot activation second moments below 9e-8. For the SLG-skipped block, indices were scaled to actual calls. Runtime and rotation checks: phase6_calib/run01/check.log.

C1: hold ffn30 per-channel scales fixed, fit W4 LUT using activation-energy-weighted Lloyd (300,000 sampled weights, seed 0, 25 iterations); score original and adjacent FP8 group scales plus clips from 0.80 through 1.00 by 0.05 on the decoded INT8 grid. Core BF16 dequant versus explicit reconstruction checked elementwise. Validation on 36 BF16 block calls (three held-out scenes × three blocks × four invocations), arithmetic mean of relative L2 norms per case:

| Variant | Block output | Residual update |
|---|---:|---:|
| BF16 | 0 | 0 |
| W6A8 | 0.00969264 | 0.01914777 |
| ffn30 | 0.01306800 | 0.03246051 |
| C1 | 0.01353111 | 0.03219174 |

C1 increases mean output error by 3.54%, failing the required 10% reduction. Four successful native linear calls per quantized block case. Raw: phase6_calib/run01/c1_replay.csv. No human verdict on C1.

C2 (same frozen C1 channel/group scales and codebooks): GPTQ in rotated coordinates, full uncentered FP32 second moment from 768 calibration rows per projection, 1% mean-diagonal damping, sequential columns in blocks of 128. Twelve calibrated matrices verified against eager dequant. On the same 36 held-out block calls, C2 output error **0.01115878**, update error **0.02910035**, a **14.61% relative improvement in output** over ffn30. C2 passes the block gate; W6A8 remains better on average. Raw cases: phase6_calib/c2_pilot01/c2_replay.csv. C1 checkpoints retain exact ffn30 lengths (3,955,670,084 B Base, 3,955,670,236 B Turbo) and tensor headers.

C2 vs the historical W6A8 anchor, same ten Base scenes / seed 1001: L1@64 4.02444% vs 4.05346%, full-resolution RGB MAE 12.79611 vs 12.45086 per 255. At 3,955,670,084 vs 4,521,890,208 bytes, C2 saves 566,220,124 bytes (12.52% of W6A8) and gives similar mean L1@64 on this set. W6A8 still has lower mean block output error and slightly lower full-resolution MAE. This comparison does not establish perceptual equivalence. Sources: phase1/w6a8_comparison_01/summary.json, phase1/w6a8_size_audit.json and phase6_calib/visual_c2_01/base_grid_c2_score/summary.json.

Base C2 Text Check exceptions (all close, zero missing): p00/1003 FRESH BREAD DAILY -> FRESH BREADAILY; p04/1001 and p04/1003 THE LAST NIGHT -> THE NIGHT; p05/1003 MAIN STREET -> MAIN STRET. The p04/1003 miss also occurred in ffn30. These are automated readings. Turbo retains 33/33; all three lost exact matches relative to ffn30 are in Base. Per-image OCR output: phase6_calib/visual_c2_01/base_text_c2_score/text_check.json.

### 2026-11-22T03:24:16+01:00 — Cierre de la calibración HMS v1

| Familia | Serie | Variante | L1@64 % | L1@16 % | MAE /255 | Var. Lap. | Δ luma media / mediana | Más claras | Text Check | s caliente | VRAM pico B | Ops. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | grid | ffn30 | 5.327 | 3.826 | 16.644 | 408.393 | 3.010 / 2.733 | 9/10 | 2/2 | 7.067 | 11613117440 | 83480 |
| base | grid | c1 | 4.816 | 3.721 | 15.177 | 561.735 | 4.873 / 5.467 | 9/10 | 2/2 | 7.157 | 11613117440 | 83480 |
| base | grid | c2 | 4.024 | 2.953 | 12.796 | 521.640 | 1.297 / 0.555 | 5/10 | 2/2 | 7.161 | 11613117440 | 83480 |
| base | text | ffn30 | 8.091 | 6.388 | 22.701 | 94.057 | -0.422 / 1.292 | 15/24 | 32/33 | 7.369 | 11613117440 | 200352 |
| base | text | c1 | 7.708 | 6.023 | 21.815 | 85.185 | 3.949 / 3.785 | 17/24 | 33/33 | 6.931 | 11613117440 | 200352 |
| base | text | c2 | 7.588 | 6.044 | 21.398 | 95.634 | 1.189 / -1.736 | 7/24 | 29/33 | 6.747 | 11613117440 | 200352 |
| turbo | grid | ffn30 | 6.441 | 4.642 | 22.397 | 1553.046 | 2.217 / 2.076 | 8/10 | 2/2 | 1.629 | 11613117440 | 13440 |
| turbo | grid | c1 | 6.248 | 4.410 | 21.785 | 1589.016 | 1.386 / 1.063 | 7/10 | 2/2 | 1.640 | 11613117440 | 13440 |
| turbo | grid | c2 | 5.519 | 3.872 | 19.352 | 1549.248 | 1.200 / 0.312 | 8/10 | 2/2 | 1.606 | 11613117440 | 13440 |
| turbo | text | ffn30 | 5.871 | 3.946 | 19.450 | 658.028 | 5.009 / 5.394 | 22/24 | 33/33 | 1.271 | 11613117440 | 32256 |
| turbo | text | c1 | 5.617 | 3.880 | 18.551 | 710.728 | 4.310 / 4.980 | 21/24 | 33/33 | 1.175 | 11613117440 | 32256 |
| turbo | text | c2 | 4.666 | 3.089 | 15.936 | 709.281 | 1.021 / 1.633 | 16/24 | 33/33 | 1.171 | 11613117440 | 32256 |

C2: mejora relativa en bloques 14.61 %. Luma mediana Turbo de texto +1.633 niveles RGB8 frente al límite de +2,5. Text Check combinado 62/66. Diferencias de L1@64 en puntos porcentuales (C2 menos ffn30): {'base_grid': -1.3023865145016336, 'base_text': -0.5030786186002176, 'turbo_grid': -0.9220728656045756, 'turbo_text': -1.204589311853213}. Igualdad del pico asignado en las cuatro comparaciones: True. Los tiempos son medianas tras descartar la primera imagen; sus variaciones se publican sin imponer un margen a posteriori.

- base c1: 3,955,670,084 B, SHA-256 3cd21fd1d2ac80403625ecddacc3265c1ad9139a565627cceddda423987ad834
- base c2: 3,955,670,084 B, SHA-256 ad00abc18f0d7e628fed7ede5d782a5775e91e03d555091fbf86dc7a2eaa414a
- turbo c1: 3,955,670,236 B, SHA-256 78aecfc1318a55a49142a17023e8dc2bcb0d479752f3e1eaeb4b50d536252bee
- turbo c2: 3,955,670,236 B, SHA-256 0bb80e39537c086402d9b28ff6e89bba597a51f65b7bacc7e5114e7c6f92893c

Comandos: phase6_calib/run01/*.ps1, c2_pilot01/stage.ps1, c2_full01/stage.ps1 y visual_c1_01/stage.ps1, visual_c2_01/stage.ps1 (estos cuatro bajo phase6_calib). Cada score/cases.csv registra métricas por PNG, text_check.json las lecturas y runs.json los tiempos y recuentos. Modelo y referencias tienen el mismo encabezado tensorial por familia. Evidencias y hashes: phase6_calib/evidence_hashes.csv, phase6_calib/model_inventory.json y phase6_calib/decision.json. No se ha realizado revisión humana de C1 ni C2. Resultados limitados a los grafos y semillas registrados.

Decisión: mantener ffn30 como referencia HMS v1. No se activa la revisión ciega con los criterios acordados. Conservar C1/C2 como experimentos.

### HMS v1 C2 text, 10 seeds (2026-11-22)

Follow-up Base text evaluation on 10 fresh seeds (`2001–2010`) across the 8 prompts of `phase5_text/prompts_text.txt` (11 expected strings per seed = 110 texts per model; 240 images total in `phase7_text_seeds/{base_bf16,base_ffn30,base_c2}`; 1024x1024, 25 steps, CFG 2.5, `er_sde/simple`, Base SLG, hybrid Qwen, Flux2 VAE), scored with MOSS Text Check (`tools/moss_text_score_fails.py`):

| Model | Exact | Close | Missing | Outside box | Non-exact readings |
|---|---:|---:|---:|---:|---|
| `BF16` | 107 | 1 | 2 | 0 | `p00_s2006` (`FRESH BREAD DAIYY`), `p03_s2002` (`COFFEE LUGUT`), `p04_s2007` (`THE LAST`) |
| `ffn30` | 107 | 1 | 2 | 0 | `p02_s2010` (`OPEN 24`), `p03_s2002` (`COFFEE LVER`), `p04_s2007` (`LAST`) |
| `C2` | 102 | 7 | 1 | 0 | `p00_s2007` (`FRESH BREAD DALEY`), `p02_s2010` (`OPEN HOURS`), `p03_s2010` (`COFFEE TEA 2.50`, `TEA 2.50`), `p04_s2002` (`THE LAST LOTERN#FT# NIGHT`), `p04_s2004` (`A.ROSSI`), `p04_s2007` (`THE LAST THEN`), `p05_s2001` (`AIN STREET`) |

`ffn30` matches `BF16` (`107/110` exact), while Base `C2` drops to `102/110` (`131/143` combined across `1001–1003` and `2001–2010` vs `139/143` for `ffn30` and `140/143` for `BF16`). Nine side-by-side comparison sheets (`BF16 | ffn30 | C2`) for all non-exact cases are saved in `phase7_text_seeds/fails/`. Evidence: `phase7_text_seeds/text_summary.json`, `phase7_text_seeds/text_details.csv`.

### HMS v1 C2t (2026-11-22)

Calibrated GPTQ (`C2t`) using the four C2 scenes (`1, 21, 3, 23`) plus three quoted-text prompts (`16, 29, 37` from `prompts_40_variados.txt`, excluded from all evaluation sets) across all 42 blocks for Base and Turbo (`phase8_c2t/models/moss_base_hms_v1_c2t.safetensors`: 3,955,670,084 B, SHA-256 `81632cf79adc26c4dc1f86a13f9cc94bd0cb2442ec29a3fe5616d0cf2f69da89`; `moss_v1_turbo_hms_v1_c2t.safetensors`: 3,955,670,236 B, SHA-256 `2a984578776d38f0f12a2dde3b9a19df2a1689c896307ba5a26a2f7c55dee5c8`), keeping the exact `ffn30` layout, C1 grids, and `hades/recipe` metadata.

| Family | Series | Variant | L1@64 % | MAE /255 | Var. Lap. | Δ luma mean / median | Text Check | Warm s | Peak VRAM B | Ops |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| Base | 10-scene grid | `C2t` | 4.130 | 13.003 | 547.92 | +1.444 / +0.490 (8/10) | 2/2 | 7.180 | 11,613,117,440 | 83,480 |
| Turbo | 10-scene grid | `C2t` | 5.160 | 18.379 | 1544.95 | -0.168 / +0.074 (5/10) | 2/2 | 1.308 | 11,613,117,440 | 13,440 |
| Base | text `1001–1003` | `C2t` | 8.035 | 22.353 | 96.76 | -6.422 / -2.343 (7/24) | **33/33** | 7.314 | 11,613,117,440 | 200,352 |
| Base | text `2001–2010` | `C2t` | 6.496 | 19.023 | 185.18 | -2.844 / -0.552 (33/80) | **106/110** | 7.168 | 11,613,117,440 | 667,840 |
| Turbo | text `2001–2010` | `C2` | 5.029 | 17.010 | 701.05 | +1.649 / +1.738 (56/80) | **108/110** | 1.251 | 11,613,117,440 | 107,520 |
| Turbo | text `2001–2010` | `C2t` | 6.125 | 20.106 | 674.18 | +0.433 / +0.307 (48/80) | **108/110** | 1.250 | 11,613,117,440 | 107,520 |

Gates (`TAREAS_C2T.md`):
- Base text combined (`1001–1003` + `2001–2010`, 143 texts): **`C2t` 139/143 exact** (vs `C2` 131/143, `ffn30` 139/143, `BF16` 140/143) — **PASS** (`>= 138/143`).
- Base 10-scene fidelity: `L1@64` `4.130%` vs `C2` `4.024%` (`+0.106` pp <= `+0.3` pp) and median luma `+0.490` within `±2.5` — **PASS**.
- Turbo text (`2001–2010`, 110 texts): `BF16` 108/110, `C2` 108/110, `C2t` 108/110 — **PASS** (`>= BF16 - 2`).

Sixteen 4-column failure sheets (`BF16 | ffn30 | C2 | C2t`) for Base non-exact cases are saved in `phase8_c2t/fails/` (plus 2 Turbo sheets in `phase8_c2t/fails_turbo_200x/fails/`). Evidence: `phase8_c2t/{base_grid_c2t_score,turbo_grid_c2t_score,base_text_100x_score,base_text_200x_score,turbo_text_c2_200x_score,turbo_text_c2t_200x_score}/summary.json` and `phase8_c2t/fails_*/text_summary.json`.

### HMS v1: decision (2026-11-22)

Human review (HaDeS, blind, `hms_c2t_base_parejas_1024.zip` and `hms_c2t_turbo_parejas_1024.zip`, ten scenes each against BF16, keys
unopened): "practically equal"; C2t judged the clear winner over the earlier candidates. **HMS v1 is fixed as C2t:** the `ffn30` layout
(attention W6A8, FFN of blocks 30-41 W6A8, FFN of blocks 0-29 W4A8, all ComfyUI / comfy-kitchen native formats, loaded by the stock
`UNETLoader`) with GPTQ in the ConvRot basis on fixed C1 grids, calibrated on prompts 1, 21, 3, 23 (scenes) and 16, 29, 37 (quoted text)
of `prompts_40_variados.txt`. Base `moss_base_hms_v1_c2t.safetensors` 3,955,670,084 B (SHA-256 `81632cf7...da89`), HaDeS MOSS v1.0 Turbo
`moss_v1_turbo_hms_v1_c2t.safetensors` 3,955,670,236 B (SHA-256 `2a984578...e5c8`); `hades/recipe` metadata names the method and the
calibration prompts. Summary against BF16 on this protocol (RTX 5090): Base L1@64 4.130 % (W6A8 4.053 %), luma median +0.49, Laplacian
547.9 (BF16 514.2), text 139/143 (BF16 140/143); Turbo L1@64 5.160 %, luma median +0.07, text 108/110 (= BF16); about 2x faster than
BF16 and 11.6 GB peak allocated VRAM instead of 17.8 GB. Lesson: calibration without text prompts lost text (C2 131/143 in Base);
the calibration set must include quoted text. Not yet measured: transfer of the recipe to finetunes and merges, other GPUs, the light
pack (HMS + hybrid text encoder) against the official files.

Reproduction (the lab's `phase8_c2t/run_all.ps1`, condensed): `moss_native_mix_convert.py --source <BF16> --protected-ffn-blocks 30-41`
(the `ffn30` template), `moss_codec_capture.py --hms-diagonal` then `--hms-rows` on the calibration prompts, `moss_hms_calibrate.py`
(C1 scales and codebook), `moss_hms_gptq.py` (GPTQ shards), `moss_hms_assemble.py` (the final checkpoint with `hades/recipe`);
evaluation with `moss_quant_grid.py`, `moss_hms_score.py` and `moss_text_eval_batch.py`.

### HMS v1 on SFT and Bulle d'Encre (2026-11-22)

Applied the exact `HMS v1` (`C2t` recipe: `ffn30` layout + `C1` + `GPTQ` with the 7 calibration prompts `1, 21, 3, 23, 16, 29, 37` from `prompts_40_variados.txt`, `--expected-scenes 7`) to `mossImage_sft_bf16.safetensors` (`moss_sft`, 25 steps, CFG 2.5, `er_sde/simple`, no SLG) and `HaDeS_MOSS_preview_beta.safetensors` (`bulle`, 15 steps, CFG 2.5, `euler/simple`, SLG), evaluating each against its own BF16 reference on the 10 `phase1` scenes (seed 1001) and 8 text prompts × 10 seeds (`2001–2010`, 110 expected texts):

- `phase9_sft_bulle/models/moss_sft_hms_v1.safetensors`: **3,955,670,084 B** (SHA-256 `a33dc49aa831a9451085ec3ac0a9ab6fdde0aba9a1eb2860d37b73864b5a0c79`).
- `phase9_sft_bulle/models/bulle_hms_v1.safetensors`: **3,955,670,404 B** (SHA-256 `c936f1c159c1cbec8396e6f377dc55e7c66179db23a6443106301c49ce4ee572`).

| Model | Series | L1@64 % | L1@16 % | MAE /255 | Var. Lap. (HMS / BF16) | Δ luma mean / median | Text exact (HMS / BF16) | Warm s | Peak VRAM B | Ops |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `moss_sft` | 10-scene grid | 4.723 | 3.272 | 15.501 | 2003.35 / 2079.49 | +1.680 / +0.699 (8/10) | 2/2 | 7.296 | 11,613,117,440 | 84,000 |
| `moss_sft` | text `2001–2010` | 5.934 | 4.163 | 18.371 | 819.44 / 872.23 | +1.029 / +0.536 (46/80) | **106/110** vs **105/110** | 7.217 | 11,613,117,440 | 672,000 |
| `bulle` | 10-scene grid | 4.542 | 2.852 | 17.734 | 1595.01 / 1573.50 | +0.474 / -0.139 (5/10) | 2/2 | 4.521 | 11,613,117,440 | 50,080 |
| `bulle` | text `2001–2010` | 5.107 | 3.504 | 17.313 | 823.58 / 808.15 | +1.541 / +0.517 (47/80) | **110/110** vs **108/110** | 4.513 | 11,613,117,440 | 400,640 |

Both models pass all gates (`text >= BF16 - 2`, `|median luma| <= 2.5`; reference `L1@64` vs Base `4.130%` and Turbo `5.160%`), confirming that the `HMS v1` (`C2t`) recipe transfers cleanly to both `SFT` and `Bulle d'Encre` without tuning. Blind 1024x1024 pairs: `hms_sft_parejas_1024.zip` (SHA-256 `b64f43f44b4fb52c26ef588c334f814cd9cfd435d6e3f8185943f7004a8a8875`) and `hms_bulle_parejas_1024.zip` (SHA-256 `57ddebb262c7cf82bc0baa1f35c9ee0eaee6d077cc688e1e79961cb3e44d6eed`); keys kept unopened in `phase9_sft_bulle/{moss_sft,bulle}/blind_key_A.json`. Failure sheets (`BF16 | HMS`): `phase9_sft_bulle/{moss_sft,bulle}/text_fails/fails/`.

Human review (HaDeS, blind, both ZIPs, keys unopened): "excellent, both". HMS v1 is approved on all four models (Base, SFT, HaDeS MOSS v1.0 Turbo, Bulle d'Encre). Note: Bulle d'Encre was evaluated with SLG (the graph came from Base's); BF16 and HMS used the same graph, so the comparison holds, but its usual settings have no SLG. SFT and Bulle d'Encre used C1 on all seven calibration prompts (`moss_hms_calibrate.py --expected-scenes 7`); Base and Turbo used C1 on the first four and GPTQ on seven.

### Model Saver: HMS v1 precision (0.9.5, 2026-11-22)

Validation of the Model Saver's HMS v1 export running inside a real ComfyUI instance (clean server on port 8189, `--use-sage-attention`) through the API (`phase10_saver/validate_real.py`). The exported file is bit-identical to the lab's SFT HMS v1 file (942/942 tensors).

**Saver performance (server peak resources):**

| Job | Save time | Peak RAM | Peak VRAM | Target file |
|---|---:|---:|---:|---|
| `base_hms` | 560 s | 19,461 MiB | 24,599 MiB | `base_hms_00001_.safetensors` |
| `merge_hms` | 494 s | 23,367 MiB | 26,083 MiB | `merge_hms_00001_.safetensors` |
| `merge_bf16` | 28 s | 30,051 MiB | 23,669 MiB | `merge_bf16_00001_.safetensors` |

**Quality metrics (offline scoring against respective BF16 references):**

| Model / Merge | Series | L1@64 % | L1@16 % | MAE /255 | Var. Lap. (HMS / BF16) | Δ luma mean / median | Text exact (HMS / BF16) | Warm s | Peak VRAM B | Ops |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `base_hms` | 10-scene grid | 4.122 | 3.060 | 13.134 | 876.23 / 514.16 | +2.329 / +1.772 (7/10) | 2/2 | 7.633 | 11,613,117,440 | 83,480 |
| `base_hms` | text `2001–2010` | 6.723 | 5.288 | 19.594 | 199.41 / 187.09 | -3.358 / -1.307 (30/80) | **109/110** vs **107/110** | 7.634 | 11,613,117,440 | 667,840 |
| `merge_hms` | 10-scene grid | 4.492 | 3.211 | 14.862 | 1096.50 / 1735.17 | -2.341 / -2.782 (2/10) | 2/2 | 7.917 | 11,613,117,440 | 84,000 |
| `merge_hms` | text `2001–2010` | 5.939 | 4.216 | 17.965 | 701.90 / 742.77 | -1.152 / -2.151 (25/80) | **107/110** vs **108/110** | 7.669 | 11,613,117,440 | 672,000 |

Notes:
- `base_hms` is scored against the lab's `phase1/bf16_01` (10 scenes) and `phase7_text_seeds/base_bf16` (text seeds).
- `merge_hms` is scored directly against `merge_bf16` saved in the same session.
- On `merge_hms`, scene 27 (4-panel manga page) exhibits a composition shift (MAE 40.77, L1@64 10.51%) rather than blur, preserving sharp inked line art.
- Not hidden: on the merge (SFT with half of Base in blocks 18-35, the sixth video's test recipe) the 10-scene median luma (-2.78) is just past the lab's +-2.5 gate and the grid's mean Laplacian drops 1735 -> 1097, mostly scene 27's composition shift (12586 -> 6733 in the first run; the other scenes lose 5-25 %). Text stays within the gate (107/110 vs 108/110). The four published HMS v1 models (Base, SFT, v1.0 Turbo, Bulle d'Encre) all pass every gate; an HMS file of a merge should be checked by eye against its BF16 save.
- UI (frontend 1.57.4, clean 8189): the Saver with `HMS v1` selected shows the `clip` input and `hms_steps`, `hms_cfg`, `hms_sampler`, `hms_scheduler` with their defaults in the classic canvas with HaDeS widgets, with the standard-widgets option and in Nodes 2.0 / Vue. Not checked: zoom, manual resize and save / reload of a workflow with the new inputs.

## MOSS Control (color / depth) on Base, SFT and Turbo (2026-11-24, for the ninth video tutorial)

Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090), `qwen3.5_9b_int8_convrot`, `flux2-vae`, 1024 x 1024. Adapter: `moss-color-depth-control.safetensors` (`darask0/MOSS-Image-color-depth-control`, trained on Base, loaded via `MOSS Multi-LoRA` at strength 1.0). Depth map extracted from `fisherman_video1.png` with `DepthAnythingV2Preprocessor` (`depth_anything_v2_vitl.pth`, resolution 1024). Prompt (knight scene, keeping the fisherman's pose): *"Oil painting of a medieval knight in weathered steel armor mending a chainmail cloak on a stone castle parapet at sunset, warm torches, sea in the background."* Scripts, timings and contact sheets in `I:/HaDeS_MOSS/videos/controlnet/measure`.

- **Base vs SFT and Turbo 8-steps** (`color_mode = off (depth only)`, `strength 1.0`, `0.0–1.0`; timings are `execution_start` → `execution_success` median of 3 warm runs on seeds 1020–1022; visual inspection on seeds 1013–1015):

| Config | Steps / CFG / Sampler | Warm times (s) | Median (s) | By eye (pose and prompt) |
|---|---|---|---|---|
| `mossImage_base_bf16` | 25 / 2.5 / `er_sde` / `simple` | 14.12, 14.14, 14.21 | 14.14 | Clean; follows hands, torso, head tilt and cloak pose |
| `mossImage_sft_bf16` | 25 / 2.5 / `er_sde` / `simple` | 14.19, 14.21, 14.51 | 14.21 | Clean; same pose fidelity, slightly warmer contrast / cloak |
| `Base` + `HaDeS-MOSS-Turbo-8steps-v1.0` | 8 / 1.0 / `euler` / `simple` | 3.30, 3.29, 3.28 | 3.29 | Clean (4.3× faster); keeps depth pose and armor detail |
| `SFT` + `HaDeS-MOSS-Turbo-8steps-sft-v1.0` | 8 / 1.0 / `euler` / `simple` | 3.29, 3.24, 3.26 | 3.26 | Clean (4.4× faster); keeps pose and warm sunset palette |
| `SFT` + `HaDeS-MOSS-Turbo-8steps-v0.7` | 8 / 1.2 / `euler` / `simple` | 5.28, 5.30, 5.31 | 5.30 | Clean; CFG > 1 runs two passes per step |

- **`color_mode`, `end_percent` and `strength`** (`Base` + `Turbo v1.0`, 8 steps, CFG 1.0, `euler / simple`, seeds 1013–1014; `color_map` connected to `fisherman_video1.png`; MAE / 255 at 512 x 512 against the input photo):

| Setting | MAE vs input (1013 / 1014) | By eye |
|---|---|---|
| `off (depth only)`, `strength 1.0`, `end 1.0` | 57.94 / 61.98 | Closed-visor knight helmet; colors and textures follow the prompt |
| `flat regions` (`8` colors, `blur 4`), `end 1.0` | 53.58 / 59.04 | Guides light/dark regions and warm-left / sea-right layout without copying the face |
| `as given` (photo on `color_map`), `end 1.0` | 48.45 / 58.08 | Copies photo texture (seed 1013 opens the visor and reproduces the fisherman's face/beard); meant for flat segmentation maps, not photos |
| `off (depth only)`, `end 0.75` | 58.39 / 62.46 | Keeps pose while loosening fine contour adherence in the last steps |
| `flat regions`, `end 0.75` | 53.73 / 59.24 | Same overall layout with slightly softer adherence to the input regions |
| `off (depth only)`, `strength 0.7`, `end 1.0` | 59.69 / 60.59 | Shifts torso/head alignment slightly away from the depth map |

- **Caption + Control + Telemetry flow** (`Base` + `Turbo v1.0`, `MOSS Prompt Enhancer` in `caption` mode with `fisherman_video1.png` connected, `flat regions`, seed 1013): 13.33 s on the first run (including Qwen vision encoding). `Suite Telemetry` (`Loader`, `Multi-LoRA`, `Prompt Enhancer`, `Latent`, `Control`, `KSampler`) reports `No findings: the connected nodes are consistent with what was measured.` Not measured here: `moss_image_sft_pose_control_lora`, non-square aspect ratios, and multi-resolution ControlNet passes.

## Img2Img: `denoise_mode` `core` vs `exact` on the tutorial fisherman (2026-11-24, for the tenth video tutorial)

Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090), `mossImage_base_bf16`, `qwen3.5_9b_int8_convrot`, `flux2-vae`, `HaDeS-MOSS-Turbo-8steps-v1.0` (8 steps, CFG 1.0, `euler / simple`, 1024 x 1024), input `fisherman_video1.png` through `VAEEncode`. Prompt: *"Impressionist oil painting of an old fisherman mending a net on a wooden dock at stormy night, glowing lantern light, thick impasto brushstrokes, dramatic dark clouds."* Scripts, timings and contact sheet in `I:/HaDeS_MOSS/videos/img2img/measure`.

| Denoise | `core` `start_sigma` | `core` median (s) | `core` MAE / 255 (1013 / 1014 / 1015) | `exact` `start_sigma` | `exact` median (s) | `exact` MAE / 255 (1013 / 1014 / 1015) |
|---:|---:|---:|---|---:|---:|---|
| 0.5 | 0.8333 | 3.06 | 14.24 / 16.26 / 17.20 | 0.8333 | 3.15 | 14.30 / 16.43 / 17.10 |
| 0.6 | 0.8891 | 3.06 | 16.33 / 20.17 / 21.32 | 0.8824 | 3.14 | 15.82 / 19.93 / 20.96 |
| 0.7 | 0.9305 | 3.47 | 17.09 / 27.77 / 31.91 | 0.9211 | 3.15 | 16.87 / 25.55 / 28.77 |
| 0.8 | 0.9524 | 3.27 | 26.92 / 32.99 / 37.07 | 0.9524 | 3.24 | 27.26 / 32.75 / 36.54 |
| 0.9 | **1.0000** | 3.13 | 78.32 / 85.75 / 87.03 (ignores input) | **0.9783** | 3.18 | 59.33 / 72.05 / 62.48 (keeps centered subject) |

- Consistent with `MOSS KSampler denoise_mode: core against exact on img2img` (2026-11-12): up to `0.8`, both modes preserve the fisherman in the foreground (adding the glowing lantern and storm clouds at `0.8`). At `0.9`, `core` starts at `1.0000` (pure noise, MAE 78.3–87.0) and replaces the composition with a distant figure, whereas `exact` starts at `0.9783` and keeps the centered fisherman on the dock with the lantern and night sky.

## HMS v1 vs BF16 live comparison on Base (2026-11-25, for the eleventh video tutorial)

Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090), `qwen3.5_9b_int8_convrot`, `flux2-vae`, 1024 x 1024, 25 steps, CFG 2.5, `er_sde / simple`, seed 1013–1014. Compared `mossImage_base_bf16.safetensors` (`10.2 GB`) against `MOSS-Image_Base_HMS_v1.safetensors` (`3.96 GB`, `3,955,670,084 B`) through `UNETLoader` and `MOSS Compare Sampler`. Scripts and sheets in `I:/HaDeS_MOSS/videos/hms_v1/measure`.

- **Single-model sampling times** (warm runs, seeds 1013 / 1014): `BF16` **13.83 s / 13.83 s**; `HMS v1` **6.22 s / 6.24 s** (**2.22× faster**).
- **Fisherman similarity** (`MAE / 255` at 512 x 512 between BF16 and HMS v1): **9.0** (seed 1013) and **8.0** (seed 1014).
- **Compare Sampler sheets** (both models in one node, seed 1013): fisherman `21.00 s`; harbor sign (`"HARBOR COFFEE"` / `"OPEN DAILY"`) `21.64 s`, every word spelled right in both `BF16` and `HMS v1`.

## HMS v1 against int8 ConvRot and BF16 (Base, 2026-11-27)

A Civitai comment measured Comfy-Org's int8 file faster than HMS v1 (RTX 5090 without Sage: BF16 15.04 s, int8 5.80 s, HMS 7.34 s;
RTX 5060 laptop 8 GB: 83.35 / 28.16 / 36.29 s) and pointed at the October line above. Measured here with the commenter's settings:
1024 x 1024, 25 steps, CFG 2.5, `er_sde / simple`, no SLG, `qwen3.5_9b_int8_convrot`, `flux2-vae`, seed 1001, the ten quality prompts
of the Turbo v2.0 evaluation, one warm-up render per model. Files: `mossImage_base_bf16` (10.2 GB), Comfy-Org's
`moss_image_base_int8_convrot` (5.41 GB, SHA256 `f601c1e1...8e6f`, matching the Hugging Face listing), `MOSS-Image_Base_HMS_v1`
(3.96 GB). Clean ComfyUI instances; scripts, logs and sheets in `I:/HaDeS_MOSS/hms_vs_int8`.

| Warm median, 10 prompts | SageAttention | PyTorch attention (no Sage) |
|---|---|---|
| BF16 | 14.04 s | 15.16 s |
| int8 ConvRot | 6.50 s | 6.17 s |
| HMS v1 | 6.65 s | 7.74 s |
| int8 against HMS | 1.02x faster | 1.25x faster |

- The commenter's ratio reproduces without Sage (1.25x here, 1.27x theirs). With SageAttention, HMS gains (7.74 -> 6.65 s) and int8
  does not (6.17 -> 6.50 s), so the two are within 2 %. Every HMS timing in this file before today was taken with SageAttention.
- **Against BF16** (same prompt and seed, median of 10): int8 MAE at 512 px 7.1 (Sage) / 6.2 (PyTorch), L1@64 2.41 / 2.19 %;
  HMS v1 13.9 / 15.5, L1@64 5.04 / 5.48 %. int8 stays about twice as close to BF16 as HMS v1.
- **Peak VRAM** (nvidia-smi memory.used minus the idle baseline, polled every 100 ms, one clean server per file, a first render then
  three new prompts, PyTorch attention): whole card BF16 19.1 GB, int8 14.3 GB, HMS v1 13.0 GB (the text encoder stays loaded with the
  model). With about 8 GB left to ComfyUI (`--reserve-vram 24`, an emulation, not a real 8 GB card) all three ran, ComfyUI moving
  weights between RAM and VRAM: peaks 8.5 / 9.1 / 8.8 GB, new prompt 16.17 / 7.56 / 8.98 s.
- What HMS v1 gives over int8, measured: 1.45 GB less on disk (-27 %) and 1.3 GB less peak VRAM on the whole card. What it costs:
  about twice int8's distance from BF16, and about 25 % more time without SageAttention (on the emulated 8 GB card 1.19x; the
  commenter's real 8 GB laptop 1.29x).
- Not measured: a real 8-12 GB card here, the SFT files, text accuracy of int8 (HMS v1 was checked against BF16 only).

## Turbo v2.0 (Base, 2048 prompts and 2048 regression pairs, 2026-11-25)

**Recipe.** `tools/moss_dmd_train.py` with Base (`mossImage_base_bf16`) as teacher and student, `qwen3.5_9b_int8_convrot`, 512 px, 4 steps, rank 2 on layers 24–41, `--updates 4000`, `--reg-weight 0.05`, `--fake-updates 5`. Prompts (`I:/HaDeS_MOSS/dmd_prompts/turbo_v20_prompts.json`): the 1,024 prompts of `v1.0` plus 1,024 new distinct prompts (592 neutral people prompts in total, no ethnicity specified) and `--reg-pairs 2048`. Run folder: `I:/HaDeS_MOSS/moss_turbo_runs/dmd512_base_v20` (4,000 updates, 0 skipped, 2.8 s/update, 23.8 GB peak VRAM).

**Café bias** (clean 8189, Base + LoRA at 1.0, 8 steps, `euler / simple`, CFG 1, 1024 × 1024, seeds 0–15, counted by eye):
- `v2.0_u2600`: **5–6** clearly East Asian faces out of 16 (s5, s6, s8, s9, s10; s14 side profile; all 16 have a person; minor bottle-in-glass artifact at s2).
- `v2.0_u2800`: **7–8** clearly East Asian faces out of 16 (s4 borderline; all 16 have a person).
- `v2.0_u3000`: **5–6** clearly East Asian faces out of 16 (1 image with no person, s8).
- `v2.0_u3200`: **8–10** clearly East Asian faces out of 16 (s8 cup partially obscures face; all 16 have a person).
- `v2.0_u3400`: **7–8** clearly East Asian faces out of 16 (1 image with no person, s8 cup only).
- `v2.0_u3600`: **8–9** clearly East Asian faces out of 16 (minor odd croissant/pastry in hand at s10).
- `v2.0_u3800`: **8** clearly East Asian faces out of 16 (all 16 have a person).
- `v2.0_u4000`: **6–7** clearly East Asian faces out of 16 (1 double-face artifact at s10).
- Reference `v1.0`: ~8 / 16.

**Quality and text** (clean 8189, 10 scenes/text prompts, seed 1001, 1024 × 1024, 8 steps, CFG 1, `euler / simple`; medians across the 10 images; sheets in `I:/HaDeS_MOSS/moss_turbo_runs/dmd512_base_v20/eval`):

| LoRA | Mean luma / 255 | Mean HSV sat / 255 | Near-clip pixels | Laplacian std | Text (`CAFE 24`, `OBSERVATORY 7`, bakery, poster) |
|---|---:|---:|---:|---:|---|
| `v1.0` (u3000) | 110.39 | 64.22 | 1.66% | 12.02 | 4 / 4 exact |
| `v2.0_u2600` | 104.82 | 68.82 | 1.25% | 10.90 | 4 / 4 exact |
| `v2.0_u2800` | 102.36 | 70.51 | 1.01% | 12.02 | 4 / 4 exact |
| `v2.0_u3000` | 102.53 | 68.33 | 1.04% | 10.68 | 4 / 4 exact |
| `v2.0_u3200` | 100.03 | 73.52 | 1.31% | 11.07 | 4 / 4 exact |
| `v2.0_u3400` | 101.58 | 75.45 | 1.50% | 11.45 | 4 / 4 exact |
| `v2.0_u3600` | 103.07 | 76.20 | 1.48% | 10.36 | 4 / 4 exact |
| `v2.0_u3800` | 102.92 | 77.12 | 1.58% | 10.69 | 4 / 4 exact |
| `v2.0_u4000` | 101.73 | 81.06 | 1.24% | 10.44 | 4 / 4 exact |

- Blind pairs (`v1.0` vs `v2.0_u4000`, 12 prompts, seed 1001, random left/right): `blind_pairs_v10_vs_v20.jpg` generated; key `blind_key.json` kept unopened pending maintainer vote.
- **Selected release (`v2.0_u2800`, `fp16`):** maintainer chose `u2800` over `u3000` after inspecting the 3-way comparison sheets (`compare_quality_v10_u2800_u3000_part1.jpg`, `part2.jpg`, `compare_cafe_u2800_vs_u3000_s0_7.jpg`, `s8_15.jpg`). Converted `lora_u02800.safetensors` to `float16` weights (`float32` scalar `.alpha`, 3,564,200 bytes) as `HaDeS-MOSS-Turbo-8steps-v2.0.safetensors` (`H:/Comfy_UI_V61/ComfyUI/models/loras/MOSS/Turbo Base v2.0/HaDeS-MOSS-Turbo-8steps-v2.0.safetensors`, SHA-256 `915f15f9720849ec8bc63f314eec9cc822dd6009db7d67d1fe8abb91fac51a59`).
- **`fp16` vs `fp32` (`u2800`, 10 scenes, 1024 × 1024, 8 steps, CFG 1, `euler / simple`, seed 1001, clean 8189, RTX 5090):** `fp16` medians: `luma 100.95`, `sat 74.82`, `near_clip 1.17%`, `lap_std 11.55`, warm time `3.87 s` (pixel MAE / 255 vs `fp32`: mean `8.64`, max `16.73`; compositions and 4/4 exact text preserved).
- **Steps sweep (`fp16`, 4 scenes: `watchmaker`, `trumpeter`, `observatory`, `poster`, 1024 × 1024, CFG 1, `euler / simple`, seed 1001; `final_steps_4_6_8.jpg`):**
  - `4 steps` (`2.72 s` median): `luma 67.49`, `sat 84.33`, `near_clip 0.15%`, `lap_std 8.36`; `poster` exact, `observatory` has typo (`OSSERVATORY 7`).
  - `6 steps` (`3.39 s` median): `luma 74.20`, `sat 83.24`, `near_clip 0.67%`, `lap_std 9.76`; `OBSERVATORY 7` and `poster` exact.
  - `8 steps` (`3.87 s` median): `luma 78.91`, `sat 77.95`, `near_clip 0.37%`, `lap_std 11.15`; sharpest and exact text.
- **CFG 1.0 vs 1.5 and non-square aspect ratios (`fp16`, 8 steps, `euler / simple`, `final_cfg_10_vs_15.jpg`, `final_aspect_ratios.jpg`):** CFG 1.5 (`watchmaker`, `poster`, `cafe_s0`) stays clean with slightly higher contrast. `1280 × 720` and `720 × 1280` (`4.23 s` median) render `CAFE 24` cleanly in both orientations; `climber` at `720 × 1280` showed a spurious `H'CC COCEY` text artifact on the rock. Not tested here: `int8` Base weights and MOSS Control / img2img passes with `v2.0`.

**Read before a card or release (review 2026-11-25).**
- **Bias:** the released checkpoint `u2800` counts 7–8 / 16 East Asian faces on the café prompt, about the same as `v1.0` (~8 / 16). The lower counts (5–6) were at `u2600` and `u3000`. On this test `v2.0` does not reduce the bias; the counts are by eye on one prompt and 16 seeds.
- **Blind review:** the pairs compare `v1.0` with `u4000`, not the released `u2800`, and the key is unopened. No blind result exists yet for the released file.
- **Text:** 4 / 4 exact is one seed (1001) per prompt.
- **`fp16` vs `fp32`:** a pixel MAE of 8.64 / 255 (max 16.73) between the two exports is large for a precision change. Before quoting it, check what two `fp32` runs of the same seed give (sage attention is not bit-deterministic), so the precision difference can be told apart from run-to-run noise.
- **Precision:** earlier releases ship LoRA matrices in `bf16`; this one is `fp16`.

**Follow-up checks (2026-11-25, clean 8189, RTX 5090):**
- **Blind pairs (`v1.0` vs `v2.0_u2800` `fp16`, 12 prompts, seed 1001, random left/right):** `blind_pairs_v10_vs_v20_u2800.jpg`; key `blind_key_u2800.json`. Maintainer's blind verdict (HaDeS): `v2.0` clearly better, with fewer errors than `v1.0`; the appearance bias is the same as `v1.0`. `u3000` is better only on the bias.
- **`fp32` repeatability (`u2800`, 10 scenes, seed 1001, 1024 × 1024, 8 steps, CFG 1, `euler / simple`):** two consecutive runs in the same `8189` session are bit-identical (`MAE 0.0 / 255`, max `0.0`). Across two separate `8189` sessions, the exact same `fp32` checkpoint gives `MAE 8.43 / 255` (max `17.93`), matching the `fp16` vs `fp32` cross-session difference (`MAE 8.64`, max `16.73`). So the `8.64` difference is within the run-to-run variance across sessions; it does not show an `fp16` loss.
- **Extra text seeds (`fp16`, seeds 1002–1005 × 4 prompts = 16 images; `text_check_u2800_extra_seeds.jpg`):** **15 / 16 exact, 16 / 16 readable** (`CAFE 24`, `OBSERVATORY 7` with a faint extra leading `O` on `s1002`, `FRESH BREAD DAILY` / `open 7am - 3pm`, `NORTHERN LIGHTS` / `14 MARCH 2027 · OSLO`); **19 / 20 exact** combined with seed 1001.
- **Status of the review notes:** blind review of the released `u2800` done (better than `v1.0`, same bias); `fp16` vs `fp32` explained by
  session variance; text checked on five seeds. Bias: on the café prompt alone (16 seeds) `v2.0` and `v1.0` looked alike; the expanded check below (48 face-visible seeds) shows about half the East Asian faces with `v2.0` (21–25 % vs 40–46 %), mostly on the outdoor portrait, moderately on the café. Counts by eye, one maintainer, two discriminative prompts.
- **Expanded bias check (`v1.0` vs `v2.0` `fp16`, 4 neutral prompts × 24 seeds `0–23` = 96 images per LoRA, clean 8189, 1024 × 1024, 8 steps, CFG 1, `euler / simple`, counted by eye; `I:/HaDeS_MOSS/moss_turbo_runs/dmd512_base_v20/eval/bias_*.jpg`):**
  - `cafe` (`photograph of a woman sitting in a café`, 24 seeds): `v1.0` **9–11 / 24** East Asian faces (1 no person, `s8`) vs `v2.0` **7–8 / 24** (all 24 with a person; hat/face artifact at `s23`).
  - `portrait_outdoor` (`natural light portrait photograph of a young adult smiling in a public park`, 24 seeds): `v1.0` **10–11 / 24** East Asian faces vs `v2.0` **3–4 / 24**.
  - Combined across the 2 face-visible prompts (48 seeds per LoRA): **`v1.0` 19–22 / 48 (40–46%)** vs **`v2.0` 10–12 / 48 (21–25%)**.
  - `street_man` (24 seeds) and `library_person` (24 seeds): framed from behind / silhouette or hands-only in both LoRAs (0 readable East Asian faces in `street_man`; only `s16` shows a face in `library_person`, Caucasian in both), so those two prompts were non-discriminative for facial ethnicity.

**Blind review on 133 sheets (2026-11-26).** Compare Sheet pairs `v1.0` | `v2.0` on MOSS-Image Base BF16 (8 steps, euler / simple,
1344 x 1792, CFG 1 on 80 sheets, 1.2 on 51 and 1.5 on 2, a different seed per prompt; portraits, products, food, text and posters, infographics, illustration, anime, comics,
pixel art; `H:/Comfy_UI_V61/ComfyUI/output/HaDeS/compare/Turbo v1.0 vs 2.0`, `lora_compare_00245_` to `00377_`). Three reviewers:

| Reviewer | Preferred `v2.0` |
|---|---|
| HaDeS (maintainer) | 65 % |
| A second human reviewer | 70 % without ties, 62.5 % counting ties |
| Claude (labels cropped, sides shuffled with a fixed seed, key opened after voting; no ties allowed) | 57 % (76 of 133) |

Claude's votes by kind of image: text and posters `v2.0` 13 / 15; objects and food 12 / 20; photographic portraits 19 / 35;
illustration, anime and comics 12 / 25. Many of its votes were near-ties decided by small defects (hands, a warped mug, a stray
object); its 57 % alone is not conclusive, and the text result (13 of 15) is a clear signal on a small sample, not a measured rate. Votes per sheet:
`I:/HaDeS_MOSS/moss_turbo_runs/dmd512_base_v20/eval/claude_blind_picks_v10_vs_v20.json`.

## Audit 0.9.6: the 16 findings checked and fixed (2026-11-26)

All 16 findings of `docs/AUDIT_0.9.6.md` were checked against the code first: all are real (F15 reproduced by the auditor, the
others confirmed by reading the code). None changes a published file or measurement: F01 needs an output folder reused with another
recipe (every published turbo was trained in a folder of its own), F05 needs images of different sizes (the 133 Turbo v1.0 / v2.0
sheets have one size), F08 a file replaced between loading and saving. Fixes and their regression tests are listed in CHANGELOG
(Unreleased). Tests after the fixes: `test_moss_suite.py` 125 (with the two CUDA checks), `test_moss_dev_nodes.py` 15,
`test_moss_edit_eval.py` 4, `test_moss_pair_check.py` 7, the new `test_moss_train_guard.py` 5, widgets 8; the host ComfyUI's temp
folder kept the same 79 entries through the suite (F15).

New widget `write_metadata` (MOSS Image Saver, Compare Sheet, Compare Sampler), frontend 1.57.4 on a clean 8189: the HaDeS toggle
shows in the classic canvas with HaDeS widgets (native widget hidden), the native toggle with the standard-widgets option (styled one
hidden), and the HaDeS toggle in Nodes 2.0 / Vue; default on in the three. The examples were regenerated (`make_examples.py`), and the
package server check reports no widget-count error.

Follow-up the same day (clean 8189, frontend 1.57.4), `write_metadata` on MOSS Image Saver and Compare Sheet:

| View | Real click | Zoom 60 % / 150 % | Manual resize | Save and reload | 0.9.6 workflow (no value saved) |
|---|---|---|---|---|---|
| Classic, HaDeS widgets | toggles off, other switches unchanged | row drawn, OFF readable | row stretches with the node | value and size kept | loads with the default, on |
| Classic, standard widgets | toggles off | drawn | (see below) | value kept | on |
| Nodes 2.0 / Vue | toggles off | row drawn, OFF readable | corner drag resizes, rows stretch | value kept | on |

Found on the way, not caused by this change: in the standard-widgets view a node's manual size was not kept on reload (Image Saver
500 x 400 came back 380 x 216, the untouched MOSS Latent 500 x 400 came back 380 x 288): loading re-applied the standard style, which
shrinks a node to its minimum. Fixed in 0.9.7: each Suite node records in the workflow the view it was saved in (`hades_view`), and a
node saved in the standard view keeps its saved size when it is larger than the minimum. Save and reload of Image Saver and MOSS Latent
at 500 x 520 (clean 8189, frontend 1.57.4):

| Saved in -> loaded in | Size after reload |
|---|---|
| standard -> standard (classic canvas) | 500 x 520 (was 380 x 216 / 380 x 288) |
| standard -> standard (Nodes 2.0) | 500 x 520 |
| HaDeS -> HaDeS, Vue -> Vue | 500 x 520 (unchanged) |
| HaDeS, taller -> standard | shrinks to fit, 380 x 216 / 380 x 288 (as before: no empty space) |
| standard -> HaDeS | 500 x 520 |

Workflows saved before 0.9.7 carry no `hades_view` and load as before.

## PCM pilot, Turbo + PCM recipes and HaDeS MOSS Detailer v0.1 (Base, 2026-11-27)

**PCM pilot.** `tools/moss_pcm_train.py` (phased consistency, PCD* variant adapted to flow matching): Base (`mossImage_base_bf16`)
as teacher and student, 8 phases from the stock euler / simple 8-step schedule, teacher one euler step without CFG, condition drop 0.1,
rank 16 on layers 24-41, lr 2e-5, batch 16, 512 px; data: the 2,048 Base renders (25 steps, CFG 3) and cached embeddings of the Turbo v2.0
run. 4.3 s/update, 13.9 GB peak. Trained to update 3,500: the loss sat at about 0.00002 with the gradient near zero from about update
1,000, and previews at 1,000 / 2,000 / 3,000 looked alike. Run folder `I:/HaDeS_MOSS/pcm/pilot_r16`.

**Alone, against Base euler 25 steps CFG 2.5** (22 prompts, seed 1001, 1024 x 1024, 8 steps euler / simple; MAE at 512 px, median over the 22 prompts; Turbo v2.0
at 8 steps CFG 1: edges 0.601, MAE 39.9): u1000 at CFG 1 / 2 / 3 / 4 MAE 28.9 / 20.1 / 27.2 / 32.4, edges at CFG 2 0.372; u3500 the
same within noise (CFG 2 MAE 21.3), better texture distance (0.560 against 0.865). Quality alone is not there: ghosting at CFG 1, dark
and muddy at CFG 3, a broken poster title. Floor: Base euler 50 steps against 25 steps, MAE 10.5, edges 0.136.

**Mixed with Turbo v2.0** (same 22 prompts and reference; MAE the median over the prompts; sharpness = Laplacian std as a ratio to Base's, median):

| Mix, 8 steps euler / simple, CFG 2 | Shift | Edges | MAE | Sharpness |
|---|---:|---:|---:|---:|
| v2.0 0.3 + PCM u3500 0.7 | 5 / 7 / 9 / 11 / 13 | - / 0.339 / 0.246 / 0.259 / 0.317 | 20.1 / 17.3 / 12.1 / 12.9 / 15.9 | 0.80-0.83 |
| v2.0 0.3 + PCM u1000 0.7 | 9 | 0.235 | 11.1 | 0.79 |
| v2.0 0.3 + PCM u1000 0.85 | 9 | 0.218 | 11.9 | 0.82 |

CFG 1.5 and 2.5 were further from Base than CFG 2 (MAE 15.8 / 15.2). Seed 1002 on 6 prompts: MAE 13.8 (u3500 0.7), one miss
(the climber: Base's first-person hands became a contorted body). The negative prompt stayed as weak as Base's. On four seeds of a
café portrait the mix drew Base's own people. As a 4-step mix (v2.0 1.0 + PCM, CFG 1) the PCM weight did not move v2.0's composition
(MAE to Base about 37 at every weight) and raised sharpness: 0.75 / 0.85 / 0.97 at PCM 0 / 0.7 (u1000) / 1.0 (u3500).

**Merged into one LoRA** (ranks stacked, 2 + 16 = 18, fp16; product error 2.6e-4 relative): not pixel-identical to loading the two LoRAs,
and no merged file can be. ComfyUI adds each LoRA patch in fp16 on this GPU (`lora_compute_dtype`) and stochastic-rounds to bf16,
so the order matters: the same two LoRAs loaded in the opposite order moved the images by MAE 3-11. On the 22 prompts the merged
faithful file gave MAE 13.1 (median; mean 14.85) and sharpness 0.83 against Base, the two-LoRA mix 11.1-11.2 and 0.78-0.79 in either order; the merged
fast file MAE 37.6 and sharpness 0.95, the mix 36.9-37.2 and 0.84-0.85 (`I:/HaDeS_MOSS/pcm/sweep/results_merge_fidelity.txt`). On other models and on anime prompts: [Turbo Faithful v0.1 on other models and on anime prompts (2026-12-10)](#turbo-faithful-v01-on-other-models-and-on-anime-prompts-2026-12-10).
Published as `HaDeS-MOSS-Turbo-Faithful-8steps-v0.1.safetensors` (SHA256 `036b66cbc62b8f498300a27858be8757ea81e72fcf28ac31e0bef10499f024bd`)
and `HaDeS-MOSS-Turbo-Fast-4steps-v0.1.safetensors` (SHA256 `c55826bd3be806256bc1d3bc9feb6f86c29437f62363591167627ecf6a64cd57`),
31.9 MB each: on Civitai 2026-12-01 (the hashes Civitai reports match), on Hugging Face `DeVilDoNia/HaDeS-MOSS-Turbo` 2026-12-03.

**HaDeS MOSS Detailer v0.1** = PCM u1000 alone, saved in fp16 (`HaDeS-MOSS-Detailer-v0.1.safetensors`, 28.3 MB, SHA256
`75e08b5e17edb19bdc9ec8f4a356d8e366408b36637eb751865b61bfeb44a47d`). Against the same model and seed without it, 25 steps
er_sde / simple, CFG 2.5, shift 5, no SLG:

| Set | Model | Strength | MAE at 512 | Sharpness | Saturation |
|---|---|---:|---:|---:|---:|
| 12 prompts, seed 1001, 1024 x 1024 | Base | 0.3 / 0.5 / 0.7 | 4.4 / 5.2 / 7.2 | x1.05 / x1.10 / x1.21 | x0.99 / x0.99 / x1.01 |
| | SFT | 0.3 / 0.5 / 0.7 | 4.4 / 6.3 / 8.1 | x1.02 / x1.06 / x1.11 | x0.99 / x1.01 / x1.01 |
| 8 card scenes, seed 1200, 1344 x 1792 | Base | 0.5 | 6.3 | x1.08 | x1.01 |
| | SFT | 0.5 | 6.7 | x1.11 | x1.01 |
| 2 of those scenes (portrait, fisherman) | Base | 0.3 / 0.7 | 5.7 / 9.3 | x0.98 / x1.12 | x1.05 / x1.08 |
| | SFT | 0.3 / 0.7 | 3.7 / 7.1 | x1.03 / x1.18 | x1.00 / x1.00 |

- With a turbo at 8 steps, CFG 1 (Base + Turbo v2.0, SFT + Turbo SFT v1.0), Detailer 0.5 gave x1.03 sharpness on both, MAE 6.4 / 7.4.
- SFT keeps its own look: SFT alone is x1.51 sharper and x1.38 more saturated than Base on the 12 prompts; with the Detailer it
  gets sharper still (x1.71 at 0.7) and its saturation does not move toward Base's.
- By eye (100 % crops): more pores and fine lines on faces, rope fibres, fur, stone. Small things can change: a pair of scissors
  appeared in SFT's fisherman at 0.5, a watch dial's invented brand text and date window changed. One outlier on Base: the bread scene
  moved more (MAE 23.4, saturation x0.87).
- Not measured: other samplers and step counts, finetunes, editing / img2img, sizes above 1344 x 1792.
- Scripts and images: `I:/HaDeS_MOSS/pcm` (sweep, detailer) and `I:/HaDeS_MOSS/detailer_release`.

## MOSS Depth Map (2026-11-28)

A Suite node for the depth map MOSS Control needs: Depth Anything V2 (vitl) from `comfyui_controlnet_aux`, with the DINOv2 attention
scaled once. The pack's `MemEffAttention` multiplies q by the scale and then calls xFormers / `scaled_dot_product_attention`, which scale
again ("Fixed pose, the fifth advanced workflow"); the node swaps in the plain `Attention.forward` for its own call only and restores it.
Clean ComfyUI on port 8189 (`--use-sage-attention`, RTX 5090, only the Suite and the Manager loaded: the node imports the pack's model code
from its folder), the fisherman photo at 1024. Script and sheet: `I:/HaDeS_MOSS/advanced_workflows/fixed_pose/measure_depth_node.py`,
`results_depth_node.txt`, `depth_node_check.jpg`.

- **The map:** identical to `depth_plain_attention.png` (the clean map of the Fixed Pose measurements): MAE 0.00 / 255, largest pixel
  difference 0; 43.40 / 255 from the pack's own node (`depth_installed.png`).
- **Time:** 2.8 s the first run (the model loads), 0.6 s on another image after (kept on the CPU between runs). Nothing is downloaded:
  without the weights file the node stops with a message.
- **The pack is untouched:** the swap is undone after each call, also when the call fails (`tests/test_moss_suite.py`, `DepthMapTest`,
  with a stand-in for the pack). The pack's own node was not run in this instance (it is not loaded there).
- **Fixed Pose example** now makes the map in the workflow (Load Image → MOSS Depth Map): 21 nodes, 47 links, three groups, no node
  overlapping another; the knight at seed 1013 (2048 x 2048) is identical to the measured render (MAE 0.0); 28.4 s the first run.
- Frontend 1.57.4: the node in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes 2.0): widgets
  `ckpt_name` and `resolution` edited, runs at 512 / 768 / 1024 with the info shown in a Preview as Text, the same after save / reload.
  The HaDeS row labels read MODEL and RES (RESOLUTION was cut). The example loads in the three views and is the same after save /
  reload. Not checked: manual resizing and zoom of the node in Nodes 2.0, the vitb / vits weights (not on this install).

## Audit 0.9.9: the 19 findings checked and fixed (2026-11-28)

Each finding of the 0.9.9 audit (4 high, 10 medium, 5 low) was checked against the code before it was fixed. All are real. A1 needs a
LoRA whose factors do not fit the model (the published LoRAs below pass the new check); A2 a model file replaced under the same name
while ComfyUI keeps it loaded; A3 a PCM / DMD run resumed with other `--steps` (not checked on the published runs: a resume leaves no
trace in the files); A4 an untagged regression cache read with another selection
seed (Turbo v2.0's cache is untagged, and its own `report_dmd.json` records the draw the PCM runs used: seed 0, 2048 pairs, 25 teacher
steps, 512, so the new check accepts it; asked with seed 1 it is refused). Fixes and their regression tests are listed in CHANGELOG
(Unreleased). Scripts and outputs: `I:/HaDeS_MOSS/audit_0.9.9/`.

- **A1, LoRA shapes on real files:** the new check against each weight (or its q / k / v slice of a fused `qkv`) finds 0 bad patches
  in the color / depth control adapter (264 patches, its widened `video_embedder` allowed), Turbo 8-steps v0.7, v1.0 and v2.0 and
  HaDeS MOSS Detailer v0.1 (54 patches each); a copy of v1.0 with one `ffn_down` factor cut to half its rows is refused with that
  weight named (`check_real_loras.py`, `results_real_loras.txt`).
- **M3 / M5, MOSS Depth Map's attention:** now a per-instance single-scale `scaled_dot_product_attention` on the Suite's own detector
  (the pack's class is no longer touched). On the fisherman at 1024 the map is 0.0015 / 255 MAE from the clean map of the Fixed Pose
  measurements (largest pixel difference 1); a detector of the pack built after ours still gives the pack's own map (MAE 0.0 to
  `depth_installed.png`). Peak extra VRAM of the pass on a 3072 x 1024 panorama: 1140 MB, against 2214 MB with the previous dense
  attention (`check_depth_sdpa.py`, `results_depth_sdpa.txt`). Speed was not compared.
- **Tests after the fixes:** `test_moss_suite.py` 147 (with the two CUDA checks run, `HADES_MOSS_TEST_CUDA=1`), `test_moss_dev_nodes.py`
  15, `test_moss_edit_eval.py` 4, `test_moss_pair_check.py` 7, `test_moss_train_guard.py` 7, widgets 12. The M6 test fails on the 0.9.9
  `moss_common.py`. M10 is checked on the code's structure (no `continue` left in the update loop, both counters in the report), not by a
  training run with a forced non-finite gradient.
- **Interface, clean 8189 (frontend 1.57.4):** Text Check's new `strict` row in the three views (classic with HaDeS widgets, classic with
  standard widgets, Nodes 2.0), switched by a real click in each and kept after save / reload; Multi-LoRA shows the 8 STEPS badge for
  Turbo 8-steps v1.0 in the three. Two Layout Editors on the "Layout from a Sentence" example with two ideas, DRAFT LAYOUT on both one
  after the other: each got its own request and imported its own draft (NORTH SEA / HARBOR), twice, with one queue hook. MOSS Depth Map
  run in that instance on the fisherman at 1024: 2.5 s, the same map as above (MAE 0.0015 / 255). The examples were regenerated
  (`make_examples.py`): only the three Text Check nodes changed (`strict` false). Not checked here: the Registry zip (built by CI with
  `comfy node pack`, not installed locally), the Layout Editor in Nodes 2.0, zoom and manual resizing.

## MOSS Depth Map without another node pack's code (2026-11-28, after the 0.9.9 Registry flag)

The 0.9.9 package was flagged on the Comfy Registry; the reason is not shown to us. The only new code in 0.9.9 was MOSS Depth Map,
which added `comfyui_controlnet_aux`'s folder to `sys.path`, imported its modules by name and replaced its DINOv2 attention at run
time: the patterns package scanners look for. The node now runs Depth Anything V2 on `transformers`' `DepthAnythingForDepthEstimation`
(a requirement of ComfyUI itself, 4.57.3 here) with DINOv2's `sdpa` attention (scaled once), the original checkpoint converted key by
key (every key must match, `torch.load(weights_only=True)`), and the pre / post-processing in torch (no `cv2`). The weights are read as a
file from `models/depth_anything` or from where `comfyui_controlnet_aux` keeps them; nothing of that pack is imported. No other pattern a
scanner looks for was found in the shipped files (no `sys.path`, `subprocess`, `eval` / `exec`, network calls; the tooltip's HTML is escaped).

RTX 5090, vitl, against the previous node (HEAD 0836edf: the pack's model with the single-scale attention), warm
(`I:/HaDeS_MOSS/audit_0.9.9/check_depth_transformers.py`, `results_depth_transformers.txt`):

| Image | MAE to the previous node (max) | Time new / previous | Peak extra VRAM new / previous |
|---|---|---|---|
| fisherman 1024 x 1024 | 0.0040 / 255 (1) | 0.40 / 0.34 s | 1750 / 1817 MB |
| portrait crop 576 x 1024 | 0.0368 / 255 (4) | 0.37 / 0.33 s | 2112 / 2234 MB |
| panorama 3072 x 1024 | 0.1338 / 255 (5) | 0.47 / 0.49 s | 2217 / 2420 MB |

- The fisherman's map is 0.0043 / 255 from the clean map of the Fixed Pose measurements (no pixel more than 1 apart). The larger
  differences on the portrait and the panorama come from torch's bicubic resize in place of OpenCV's.
- **Fixed Pose example, seed 1013** (clean 8189, `check_fixed_pose_knight.py`): the same knight, pose and composition as the measured
  render, with small changes in detail (the tower in the background); MAE 7.96 / 255 at 2048 x 2048, so no longer pixel-identical. Pose
  against the map (the example's measure): 0.991 for both.
- Clean 8189 that does not load `comfyui_controlnet_aux` at all: the node runs in the three views (classic with HaDeS widgets at 768,
  standard widgets at 512, Nodes 2.0 at 1024), 6.0 s the first run (model load), 0.4 s after. Tests: `DepthMapTest` on a tiny Depth
  Anything (every original key converts, none missing or left over; map size, 8-bit steps, reload on a replaced file, errors); suite 146
  with the CUDA checks.
- **transformers 5:** the Ubuntu CI installs transformers 5.24.1, which renamed DINOv2's attention (`attention.q_proj` ... `o_proj`)
  and accepts only an int for `max_depth`; the first push failed there. The conversion now follows the installed model's names. With
  5.24.1 installed apart (`I:/HaDeS_MOSS/tf5_site`, not in ComfyUI's venv): the fisherman's map is identical to the one on 4.57.3 (MAE
  0, `sdpa` attention), and `test_moss_suite.py` passes (147).

### MOSS Depth Map from safetensors only (1.0.1, 2026-11-28, after 1.0.0 was also flagged)

1.0.0 was flagged on the Registry too, again with no reason given. A scan of the two published packages (0.9.8 approved, 1.0.0
flagged; `I:/HaDeS_MOSS/audit_0.9.9`) for the patterns scanners look for (eval / exec, subprocess, os.system, ctypes, pip, importlib,
sys.path, pickle / torch.load, network calls, base64 / marshal, compile, innerHTML, custom_nodes paths, os.environ) finds the same hits in
both (two base64 in the mergers, one compile, two escaped innerHTML), plus, in 1.0.0 only, `moss_depth_nodes.py`: `torch.load` of the
pickle `.pth`, a path into `custom_nodes` (comfyui_controlnet_aux's ckpts folder) and `os.environ`. The Registry's published standards
forbid eval / exec, runtime pip through subprocess and obfuscation, and its scanner looks for "custom pip wheels, arbitrary system
calls"; they say nothing of pickle files.

The node now reads only `model.safetensors` of Hugging Face `depth-anything/Depth-Anything-V2-Large-hf` (1,341,322,868 bytes, SHA256
`4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9`, matching the repo's LFS hash), saved in `models/depth_anything`; its
weights already carry transformers' names, so the key conversion is gone. Against the 1.0.0 node (the `.pth`), on the fisherman square,
the portrait crop and the panorama: MAE 0 / 255, every pixel identical, with transformers 4.57.3 and with 5.24.1 (installed apart);
0.0043 / 255 from the clean map (`check_depth_safetensors.py`, `results_depth_safetensors.txt`). Run in a clean 8189 from the photo:
the same map. Tests: `DepthMapTest` on a tiny -hf style safetensors file (loading, map size, reload, errors, a `.pth` never read, no
`torch.load` / `custom_nodes` / `os.environ` in the module).

## Bulle d'Encre Preview 2 (2026-11-29 / 30)

**Recipe** (baked with MOSS Model Saver, bfloat16, stochastic rounding; the recipe is in the file's `hades/recipe`). Two Block Mergers
inside each model, then one between them (0 = model 1, 1 = model 2):
- Base side: Base + [the author's 4-step PCM turbo recipe at 0.25, style LoRA A at 1.0] merged with Base + [QwenLook Base at 0.6];
  layers 00-23 and 36-41 0.40, layers 24-35 0.00, text embedder / time modulation / io 0.40.
- SFT side: the same with SFT, style LoRA B at 1.0 and QwenLook SFT at 0.6, same ratios.
- Final merge Base side / SFT side: layers 00-23 0.32, 24-35 0.64, 36-41 0.00, text embedder / time modulation / io 0.00.
Both style LoRAs are trained on the author's own images. The baked file renders the live graph pixel for pixel (MAE 0 / 255); the
nearest-rounding bake did not (MAE 9.6, same composition). The release file `Bulle_d_Encre_preview_2.safetensors` (SHA256
`27a95df65766040670d2ae12008edab9c916c8ec10d7b9e77b2962442ab40863`) holds the same 378 tensors as the candidate the author tested,
bit for bit; only the header differs (title, and the LoRA names in `hades/recipe` replaced by labels, strengths and ratios kept). Scripts and sheets: `<archive>/bulle_preview2`.

**Settings sweep** (clean ComfyUI on port 8189, `--use-sage-attention`, RTX 5090; 8 of the author's prompts with text, panels, a
crowd and an engraving, no nudes; seeds 1200-1201; 1472 x 1920; euler / simple; Prompt Enhancer "as written" with the author's
negative; 352 images, `settings_sweep.py`, `sweep_results.jsonl`, `sweep_summary.txt`):
- **CFG x shift at 15 steps** (2.5 / 3.5 / 4.5 x 5 / 7 / 9): MOSS Text Check exact on 8 / 8 texts for all nine. Blind sheets (16,
  shuffled, `blind_A/`): the author found all nine usable and the choice a matter of taste; the one image he rejected for a small
  error was shift 5 on both seeds, and his own tests (200+ renders) found more small errors and weaker adherence at shift 5. The
  author uses CFG 3.5, shift 7.
- **Steps at CFG 3.5, shift 7:**

| Steps | Text Check exact | Time per image | MAE@512 to the 40-step image | By eye |
|---|---:|---:|---:|---|
| 4 | 6 / 8 | 6.9 s | 51.4 | not usable: dark, muddy, text fails |
| 6 | 8 / 8 | 10.0 s | 44.9 | composition there on simple scenes |
| 8 | 8 / 8 | 13.2 s | 39.7 | |
| 10 | 8 / 8 | 16.0 s | 35.9 | the measured minimum for reliable results |
| 12 | 8 / 8 | 19.2 s | 32.5 | |
| 15 | 8 / 8 | 23.7 s | 28.8 | the author's setting |
| 20 | 8 / 8 | 30.9 s | 23.6 | the busiest scene (zero-gravity cabin) settles: pose and layout match 40 steps |
| 25 / 30 | 8 / 8 | 38.6 / 46.2 s | 20.2 / 16.0 | detail changes only |
| 40 | 8 / 8 | 61.0 s | reference | |

  Two seeds of the same prompt are 58.7 apart, so the distance to 40 steps shrinks steadily with no sharp knee: it measures how much
  still changes, not quality. From 15 to 20 steps simple scenes barely change (conductor 11.5, pedestrians 13.2) and busy ones still
  move (zero-gravity 46.3 / 51.1). Times include Text Check on three of the prompts.
- **CFG 1.5 at low steps** (the embedded turbo is only at 0.25): worse at every step count (Text Check 4 / 6 / 7 / 7 of 8 at 4 / 6 /
  8 / 10 steps against 6 / 8 / 8 / 8 at CFG 3.5).

**int8 ConvRot** (MOSS Model Saver from the release file, 5.41 GB, `make_int8.py`, `results_int8.txt`; seed 1200, CFG 3.5, shift 7,
15 steps, the 8 prompts): Text Check exact 4 / 4; 11.4-13.0 s against 23.4-24.7 s per image (about twice as fast; first render
excluded); against BF16 median MAE@512 14.9, L1@64 3.79 %; the same composition on 7 of 8, the engraving moved its lighthouse
(MAE 30.7, L1@64 8.78 %).

**Against Preview 1** (the author's 20 one-shot prompts, 1472 x 1920, seed 1200, 15 steps, CFG 2.5, shift 9, base image; judged by
eye by Claude, one seed): prompt adherence was not better (Preview 1 better on 6, Preview 2 on 1, the rest alike); on prompts that
name a technique (engraving without grey washes, flat lithographic poster, flat Art Nouveau) Preview 2 was closer to the asked
style. With the author's rewritten prompts and CFG 3.5 / shift 7 most of those six misses were fixed; prompts and settings changed
together, so the two effects are not separated.

**Uncensored content** (the author's own check, 2026-11-29, 1472 x 1920, seed 1200, CFG 3.5, shift 7, 15 steps; two prompts,
one image each, judged by eye): Preview 2 renders adult artistic nudes (a female figure model in a sculptor's studio, a male river
deity) with believable anatomy and the same ink-and-colour style. Kept private; not shown on any card.

## Draft preview: does a quick draft predict the final image? (2026-12-03)

The idea: a rough image while the prompt is typed (a MOSS Draft Preview node fed by the Prompt Enhancer). Measured before building
anything (`I:/HaDeS_MOSS/draft_preview/measure_draft.py`, `results.json`, sheets `sheet_seed1001.jpg` / `sheet_seed1002.jpg`).
Clean ComfyUI on an RTX 5090, Base bf16 + the int8 text encoder + Turbo 8-steps v1.0 (core LoRA loader and KSampler, euler / simple,
CFG 1), models loaded; 12 varied prompts x seeds 1001 / 1002. The final is 1024 x 1024 at 8 steps. Distance = MAE to the final at
64 px divided by the MAE between the two seeds' finals of the same prompt (1 = as different as another seed); 256 px gives the same
figures within 0.02.

| Variant | Time (sampling + decode) | Distance to the final, mean (max) |
|---|---|---|
| final, 1024, 8 steps | 2.63 s | - |
| 1024, 2 steps | 0.73 s | 0.59 (1.11) |
| 1024, 3 steps | 0.99 s | 0.49 (0.83) |
| 1024, 4 steps | 1.23 s | 0.40 (0.63) |
| 512, 4 steps | 0.37 s | 1.21 (1.61) |
| 512, 8 steps | 0.62 s | 1.32 (1.76) |

- Encoding a new prompt ('as written'): 0.5 s once warm (1.0-1.3 s for the first three prompts); 0.68 s mean.
- A draft at the final size with 2-4 steps keeps the final's composition (framing, people and objects in place, the same text);
  by eye most of its distance is blur and washed-out colour, not a different picture.
- A 512 draft is another picture (distance above 1 on 42 of the 48 512 drafts; the lowest, 0.69, a ramen bowl seen from
  above), even with the same seed: the noise depends on the size.
- On this card the gain is small: the best usable draft (1024, 2 steps, plus encoding) takes about 1.2 s against about 3.1 s for the
  final with its encoding. A slower card was not measured.
- Decision: no node for now. The same is available without code: a KSampler with the turbo at 2-3 steps, at the final size, and
  ComfyUI's Run (on change).

### Draft preview without a turbo final: Base and SFT at 25 steps (2026-12-03)

The user wants the node after all, for people who do not use a turbo: their final is Base or SFT alone at 25 steps, so the draft has
to predict that picture. Same 12 prompts x seeds 1001 / 1002 and the same distance as above (`measure_draft_noturbo.py`,
`results_noturbo.json`, sheets `sheet_noturbo_{base,sft}_{1001,1002}.jpg` in `I:/HaDeS_MOSS/draft_preview`). Final: the model alone,
1024 x 1024, 25 steps euler / simple, CFG 2.5, shift 5. Drafts at 1024, each LoRA at strength 1.0. Time = sampling + decode, with the
LoRA re-applied on every run (the variants alternate), so a draft that keeps its LoRA loaded can only be faster.

| Draft | Base: time | Base: distance mean (max) | SFT: time | SFT: distance mean (max) |
|---|---|---|---|---|
| final, 25 steps CFG 2.5 | 14.7 s | - | 14.0 s | - |
| **Turbo Faithful v0.1, 4 steps, CFG 2, shift 9** | 3.6 s | **0.52 (0.91)** | 2.4 s | **0.48 (0.71)** |
| Turbo Faithful v0.1, 3 steps, CFG 2, shift 9 | 3.2 s | 0.63 (1.11) | 1.9 s | 0.60 (0.94) |
| Turbo Faithful v0.1, 2 steps, CFG 2, shift 9 | 2.6 s | 0.76 (1.25) | 2.0 s | 0.76 (1.12) |
| Turbo Faithful v0.1, 4 steps, CFG 1, shift 9 | 3.1 s | 0.59 (1.20) | 1.4 s | 0.52 (0.98) |
| Turbo Faithful v0.1, 3 steps, CFG 1, shift 9 | 2.8 s | 0.57 (0.92) | 1.2 s | 0.56 (0.92) |
| the model alone, 6 steps, CFG 2.5 | 5.3 s | 0.65 (1.33) | 4.1 s | 0.58 (0.91) |
| Turbo 8-steps v2.0, 4 steps, CFG 1 (Base) | 2.9 s | 0.74 (1.46) | | |
| Turbo 8-steps SFT v1.0, 4 steps, CFG 1 (SFT) | | | 1.4 s | 0.90 (2.27) |

- Faithful at 4 steps and CFG 2 is the best draft on both models: by eye the final's framing, people, objects and lettering in place,
  blurrier and darker. It is the only draft with no prompt above 1 on either model (0 / 24 and 0 / 24).
- Faithful works on SFT here too (as in the Anime to Photo workflow), although it was trained on Base.
- At CFG 1 the drafts are cheaper but ghostly (half-drawn objects; on Base one chess scene turned into a cartoon).
- Turbo v2.0 and Turbo SFT v1.0 give sharp images, but often another picture (another perfume bottle, another pose): they predict
  their own 8-step image, not the 25-step one.
- About 4-6 times faster than the final on this card (2.4-3.6 s against 14-15 s).
- Built as MOSS Draft Preview after this (`final` `25-step final (Base / SFT)`: Faithful, CFG 2, shift 9, euler / simple; `turbo
  final`: the model as it is at CFG 1). Clean 8189 (`I:/HaDeS_MOSS/draft_preview/check_node.py`): the node's image equals the measured
  draft pixel for pixel on Base and SFT (4 / 4: two prompts and both seeds each, auto-found Faithful); in turbo-final mode (Base + Turbo
  8-steps v2.0) max difference 1 / 255 against the measured v2.0 draft. The example `HaDeS MOSS Suite - Draft Preview` runs end to end,
  Telemetry reads the node with no findings.
- Interface, clean 8189, frontend 1.59.6: the node in the three views (classic with HaDeS widgets, classic with standard widgets, Nodes
  2.0); `steps` changed by a real click (standard widgets) and through Nodes 2.0's value dialog; runs from the Run button in the HaDeS
  and Nodes 2.0 views, the Preview Image shows the draft and a new value gives a new image; save / reload keeps `final`, `steps` and
  `draft_lora`. Not checked: zoom and manual resizing, the `draft_lora` list opened (it shows the user's LoRAs).

## Edit LoRA's `video_embedder` part next to the control adapter (2026-12-03)

- Found by the user: the Anime to Photo workflow (control adapter + their own edit LoRA in MOSS Multi-LoRA) ran once and then stopped
  with "video_embedder.weight up (3072, 4) down (4, 128) against (3072, 384)". The control adapter is a 'set' of video_embedder to a
  3072 x 384 weight; after a run the cached model kept that width and the Suite's shape check read it.
- The same run showed the deeper cause: ComfyUI cannot reshape a 128-wide LoRA to the widened weight, so it logged "shape '[3072, 384]'
  is invalid for input of size 393216" and dropped the LoRA's embedder part (with the LoRA before the adapter, the 'set' overwrites it).
  Every earlier Anime to Photo measurement ran without that part.
- Fix: the shape check uses the embedder's own in / out features; the Multi-LoRA turns such a LoRA into a diff zero-padded to the
  adapter's width, applied after the adapter. Clean ComfyUI on 8189: two runs in a row pass, no core error in the log.
- Effect on the workflow (D + d3, Turbo Faithful CFG 3, 6 references x 2 seeds), embedder part applied vs dropped: pixel MAE between the
  two images 1.4 / 255 on average (0.9-2.1); depth r to the reference 0.981 both (min 0.953 both); colour distance dE 16.2 vs 16.3.
  By eye the same pictures. The edit LoRA's effect comes from its other weights.

## Anime to Photo workflow and HaDeS MOSS Edit Anime2Photo SFT v0.1 (2026-12-02 / 03)

- Setup: 6 own anime / cartoon references (clearly adult characters, nothing sexual; SFT + Turbo SFT v1.0, 768 x 1024, seed 1200),
  seeds 1200 / 1201, clean ComfyUI on 8189, SFT bf16 + int8 text encoder + the control color / depth adapter. Per image: depth r
  (MOSS Depth Map of the result against the reference's) and colour distance dE (CIELAB at 32 px, result against the reference). Both
  measure faithfulness to the drawing, not realism: an image that stays a drawing scores well. Realism was judged by eye.
  Scripts and sheets: I:/HaDeS_MOSS/anime2photo (test_*.py, sheet*.jpg). Every row before the last batch ran without the edit LoRA's
  video_embedder part (see the previous section); with it the images change by 1.4 / 255 on average.
- Batch 1, the user's workflow (edit reference Moss-Image-Edit + the user's edit LoRA + photographic description by the Prompt
  Enhancer + MOSS Control, Turbo Faithful 8 steps CFG 3, stage 2 at 0.3) and variants (depth r mean / min, dE mean):

| variant | depth r | dE |
|---|---|---|
| A as the user had it (control depth + flat colour map) | 0.978 / 0.904 | 18.6 |
| B A with Turbo SFT v1.0 (CFG 1) | 0.983 / 0.938 | 15.4 |
| C no edit reference, no edit LoRA | 0.978 / 0.922 | 20.8 |
| D control depth only | 0.982 / 0.945 | 17.4 |
| E control ends at 0.5 | 0.978 / 0.922 | 18.2 |
| G edit reference, no edit LoRA | 0.992 / 0.973 | 9.6 |

  By eye: D best (the colour map at strength 1 keeps cartoon looks); G scores closest because it stays an anime drawing; stage 2 adds
  little.
- Without the edit LoRA (batch 4, Dn: control + description only) dE 19.5-21.0 against 17.3-18.2 with it. By eye (sheet of all 6
  drawings, seeds 1200 / 1201, reviewed again 2026-12-03): a clear difference on 3 of 6, where without it the flat cartoon stays a 3D
  cartoon and the pink- and silver-haired women keep anime eyes; on the cook, the knight and the two friends the description and the
  depth alone already give a near-photographic result.
- Community A2R v2.0 SFT (poke7887, Civitai 3418510, SHA256 e62400fd...11cb05 checked), batch 2: the author's recipe simplified (25
  steps CFG 3, no control) 0.953 / 16.3, with the author's 1.0 -> 0.6 split 0.964 / 13.8; in the user's pipeline instead of the user's
  LoRA 0.978-0.980 / 19.8-20.3. Short prompt instead of the description (batch 3): user's LoRA 0.982 / 19.6, A2R 0.986 / 17.3. By eye
  (user): no clear realism gain from A2R; its trigger word makes no difference.
- Description (batches 4-5): Qwen wrote 'dark brown skin' for a tan cook and 'pale blue hair' for silver-lavender; one paragraph on skin
  tone and hair tint (d3, temperature 0.35) fixed the cook on both seeds; the silver-lavender hair stays blue in every variant. A flat
  cartoon keeps its big head and short body in every variant: the depth map holds the proportions.
- Final recipe D + d3 (depth only, the paragraph, Faithful CFG 3): 0.981 / 0.953, dE 16.3. With Turbo SFT v1.0 at CFG 1 instead: 0.984 /
  0.953, dE 14.7, but by eye faces look like dolls, so Faithful stays. With the edit LoRA's video_embedder part applied (after the
  Multi-LoRA fix): 0.981 / 0.953, dE 16.2.
- The user ran about 180 images with the final workflow: no failures; a few look more like a 3D render than a photo (user, by eye).
- Published as HaDeS-MOSS-Edit-Anime2Photo-SFT-v0.1.safetensors (2026-12-03): the user's test file HaDeS_MOSS_Edit_TeST_001 with clean
  metadata (edit format Moss-Image-Edit, the one measured), all 748 tensors bit-identical, 18 636 580 bytes, SHA256 3d6bba8d1bdc41f115a146c34cdb1f62f57ef4904cc7d339fcced18f2e5773c3.
  Recipe (from the user and the file metadata): the user's edit LoRA, trained further from A2R v2.0 SFT (6000-step file; its Civitai
  licence allows derivatives, another licence and selling), SFT run x 0.1 + Base run x 1.0; merged 1.0 / 1.0 at rank 4 with a rank-8
  LoRA extracted from the SFT checkpoint (stability on anime); a Bulle d'Encre Preview 2 LoRA at 0.1.
- Workflow rebuilt with the public name (same local file): same picture as the last batch, but not pixel-identical (mean 16.7 / 255),
  because the Prompt Enhancer wrote a slightly different description with the same seed and temperature 0.35 in this run (an
  earlier rebuild had matched). Later, in the video measurements: the knight and the two friends came out pixel-identical to batch 7
  (MAE 0.0), the cook did not (MAE 21.5); the cook was the first run after the server started in both runs that differ, and not in
  batch 7. So far only the first description of a fresh ComfyUI changes; not investigated. Recordings warm up off camera first.
- For the seventh advanced video (clean 8189, seed 1200, by eye; I:/HaDeS_MOSS/videos/advanced/adv_anime2photo/MEDIDAS.md):
  - the second Prompt Enhancer's edit format on 3 drawings (cook, knight, two friends): ai-toolkit gives another photo of the same
    scene and pose (details change: the knight blonder; on the cook it kept the lantern's kanji, which Moss-Image-Edit changed);
    ai-toolkit (kv_cache off) gives no photo but a clean, polished anime version very close to the drawing, on all 3;
  - the silver-haired woman, seeds 1200 and 1201: Qwen wrote 'pale blue hair featuring soft lavender undertones' and the hair came
    out blue; with 'pale blue' replaced by 'silver with a lavender tint' in the second enhancer (as written), silver on both seeds;
  - times: first run cold 35.3 s (model loading included), then 12.0-12.2 s per drawing (depth, description, photo, second pass).
  - the final take (2026-12-03, after a warm-up run off camera): the cook and the knight rendered on camera came out
    pixel-identical to the measured images (MAE 0.00 both).

## Photo to Anime workflow (2026-12-03 / 04)

- Setup: 6 own photo references (MOSS Base + Turbo Base v2.0, 8 steps, CFG 1, 768 x 1024, seed 1200: a window portrait, two friends in a
  cafe, a full-body street shot, an old fisherman, a woman under neon at night, a chef in a kitchen), seeds 1200 / 1201, clean ComfyUI
  on 8189, SFT bf16 + int8 text encoder + the control color / depth adapter. Per image: depth r (MOSS Depth Map of the result against
  the photo's) and colour distance dE (CIELAB at 32 px, result against the photo). Both measure faithfulness to the photo, not how
  anime it looks: that was judged by eye on contact sheets. Scripts and sheets: I:/HaDeS_MOSS/photo2anime (test_variants.py,
  results_b1..b10, sheet*.jpg).
- The user's workflow (U): description by the Prompt Enhancer (detailed, temperature 0.35, the user's 'hand-drawn 2D anime film still'
  instruction), then as written with the photo as edit reference (Moss-Image-Edit, 0.75 MP), the Anime2Photo edit LoRA at 0.25, MOSS
  Control depth only, Turbo Faithful 8 steps CFG 3, a second pass at denoise 0.3 (exact) with Turbo v0.7: depth r 0.991 (min 0.970),
  dE 10.4. By eye a painterly, semi-realistic illustration close to the photo. Batch 1 variants (depth r / dE): first pass only 0.990 /
  12.1; edit LoRA off 0.992 / 10.0, at -0.5 0.994 / 13.7 (more photo); edit format ai-toolkit (kv_cache off) 0.997 / 7.0 (almost the
  photo); control ending at 0.5 0.989 / 10.5; a Japanese TV anime instruction 0.991 / 11.1 (looks the same as U).
- Without the photo as edit reference (batches 1-3, first pass only): the only real anime look, but less faithful, depth r 0.973-0.986,
  dE 23.7-26.1, and Qwen's description lightened dark skin. A paragraph naming each person's skin tone and a clearly visible ethnicity,
  including anyone seen from behind, and asking for anime eyes 'in the person's own eye color' (Qwen had turned green eyes blue with
  'colored irises') fixed both on all photos but one (a Latino chef described as 'dark brown skin').
- Anime LoRAs on top, without the edit reference (depth r / dE): HaDeS Forge mega LoRA s5250 at 0.5 / 1.0 0.979-0.986 / 24.4-25.2; the
  realistic / anime slider (ms_Realistic_Anime_silder_xiaowuhen) at -1 / +1 about 0.986 / 25.4; axiomofmind's anime LoRA at 0.7 / 1.0
  0.985 / 25.6-25.7; a Hassaku minus Base extract (rank 32) 0.985 / 24.9. By eye none changed the look much. bag3labo's ungpt as a
  second pass (the author's recipe: 50 steps CFG 3, SLG layer 22) 0.953 (min 0.801) / 26.4 and +49 s: it changed beards, hair colour
  and poses; on the photo itself 0.951 / 13.8. No gain.
- A general edit LoRA instead of the Anime2Photo one, with the photo as edit reference and the Japanese anime instruction (first pass
  only): chinoll's Moss-Image-Edit at 1.0 0.990 / 19.0, a real anime look that keeps the scene; akhaliq's armV5 (MOSS-Image-Edit-HQ,
  Apache 2.0, SHA256 5f17fd0a...5273 checked) at 1.0 0.991 / 12.5 (very faithful, faces half real), at 0.75 0.991 (min 0.977) / 15.9
  (anime faces like chinoll's, more faithful to the photo), at 0.5 0.988 / 19.3 (backgrounds drift). Adding axiomofmind or the Hassaku
  extract to chinoll or armV5: no change by eye. ComfyUI loads both files as published (pixel MAE 0.0 against a key-converted copy,
  no 'lora key not loaded'). armV5's training chain started from chinoll's adapter (akhaliq's card), whose weights state no licence:
  the example links to armV5 and redistributes nothing.
- The example 'HaDeS MOSS Suite - Photo to Anime' (examples/advanced/) runs both: A. illustration = U as the user built it; B. manga =
  armV5 at 0.75 + the Japanese anime instruction with the skin / eye paragraph, no second pass. Built from tools/make_examples.py and
  run on a clean 8189 (warm-up off the record): 23 of 24 images pixel-identical to the measured ones (MAE 0.0). The one off (U, the cafe
  photo, seed 1200, MAE 7.9 / 255) was batch 1's first run after the server started; the example gives the same image in a first run
  and after a warm-up, so the measured image is the odd one (the known first-run difference, see Anime to Photo). Times on an RTX
  5090, warm, both styles: 19.3-20.0 s a photo (both descriptions written), 12.7-13.3 s when only the seed changes.

## Finetune comparison at 8 steps: Shutter8, Juggernaut Moss Turbo, Kromoss, Latentia Candid (2026-12-05)

Descriptive, no ranking. Shutter8 is ours (HaDeS); the others are community models. Files and hashes (SHA256 checked against the
author's repository or Civitai page): HaDeS MOSS Shutter8 v1.0 Turbo 614dd117... (bf16), Juggernaut Moss Turbo v1 bc004c55... (bf16,
Kandoo's Hugging Face = Civitai), Kromoss 54c863b9... (bf16, lodestones' Hugging Face; the Civitai upload by another user is a
different file, not used), Kromoss 8-steps DMD2 LoRA 7683fe1f... (lodestones, distilled from MOSS-Image Base), Latentia Candid v1.0
e817f40c... = Civitai's fp8_scaled file: the only model not in bf16, which may affect its fine texture.
- Setup: same text encoder (qwen3.5 9b int8 convrot), VAE (flux2-vae), flow shift 5 and empty negative for all; prompt as written
  (HaDeS MOSS Prompt Enhancer, mode 'as written'); 20 prompts (15 from the Shutter blind test + 5 new: diner, bakery sign, guitar hands,
  six coworkers, rainy neon street) x seeds 1200-1202, at 864 x 1152 (1.0 MP) and 1344 x 1792 (2.4 MP): 720 images, rendered with HaDeS
  MOSS Suite nodes (Loader, Latent, Prompt Enhancer, KSampler; Text Check on the quoted text) on a clean ComfyUI, RTX 5090.
- Six configurations: Shutter8 8 steps CFG 1 euler / simple; Juggernaut at its author's recipe (6 steps CFG 1 euler_ancestral) and at
  8 steps CFG 1 euler; Kromoss + its DMD2 LoRA 8 steps CFG 1 euler; Latentia (no turbo of its own) + the same neutral DMD2 LoRA,
  8 steps CFG 1 euler, and at 25 steps CFG 3 euler as a non-turbo reference.
- Checklist: 6 items per prompt written before any image was seen; MOSS's own text encoder (Qwen3.5-9B, core TextGenerate, no
  sampling) answers yes / no per image. Colour in CIE Lab, every image resized to 864 x 1152 first; sharpness = variance of the
  Laplacian (it also rises with noise and grain, so it is not 'more detail'); seed composition r = correlation of 24 x 32 grey
  thumbnails between the 3 seeds (higher = composition changes less with the seed); seed face cos = ArcFace buffalo_l cosine between
  the seeds' main faces on the 11 people prompts (higher = more alike faces across seeds).

| 1.0 MP | checklist yes | s / image | L* | chroma | b* (warm +) | L* > 98 % | L* < 2 % | sharpness | seed comp. r | seed face cos |
|---|---|---|---|---|---|---|---|---|---|---|
| Shutter8 | 338/360 (94 %) | 2.9 | 47.1 | 8.9 | 3.2 | 3.03 | 4.17 | 628 | 0.63 | 0.25 |
| Juggernaut, author 6 steps | 340/360 (94 %) | 2.3 | 45.0 | 11.5 | 5.4 | 1.11 | 2.13 | 266 | 0.62 | 0.29 |
| Juggernaut, 8 steps | 339/360 (94 %) | 2.8 | 45.8 | 12.4 | 6.1 | 1.55 | 1.84 | 442 | 0.53 | 0.20 |
| Kromoss + DMD2 | 333/360 (92 %) | 2.8 | 43.9 | 12.7 | 3.6 | 2.61 | 3.96 | 270 | 0.54 | 0.13 |
| Latentia (fp8) + DMD2 | 339/360 (94 %) | 2.1 | 49.7 | 18.1 | 9.4 | 2.00 | 1.98 | 396 | 0.54 | 0.17 |
| Latentia (fp8), 25 steps CFG 3 | 337/360 (94 %) | 9.0 | 43.6 | 16.6 | 10.1 | 1.08 | 3.02 | 587 | 0.45 | 0.16 |

| 2.4 MP | checklist yes | s / image | L* | chroma | b* (warm +) | L* > 98 % | L* < 2 % | sharpness | seed comp. r | seed face cos |
|---|---|---|---|---|---|---|---|---|---|---|
| Shutter8 | 338/360 (94 %) | 6.4 | 50.1 | 9.2 | 3.5 | 2.35 | 2.94 | 694 | 0.69 | 0.34 |
| Juggernaut, author 6 steps | 337/360 (94 %) | 5.1 | 47.5 | 11.7 | 6.0 | 0.80 | 0.46 | 203 | 0.71 | 0.32 |
| Juggernaut, 8 steps | 340/360 (94 %) | 6.4 | 48.5 | 12.3 | 5.6 | 0.95 | 2.24 | 383 | 0.61 | 0.21 |
| Kromoss + DMD2 | 334/360 (93 %) | 6.5 | 44.7 | 13.9 | 2.5 | 1.90 | 4.07 | 200 | 0.60 | 0.14 |
| Latentia (fp8) + DMD2 | 342/360 (95 %) | 4.8 | 50.7 | 18.2 | 8.8 | 2.09 | 2.43 | 291 | 0.61 | 0.22 |
| Latentia (fp8), 25 steps CFG 3 | 336/360 (93 %) | 23.8 | 44.2 | 16.8 | 10.5 | 0.55 | 2.81 | 387 | 0.45 | 0.14 |

- Times: median seconds per image, warm (the first image of each model, with the load, left out), RTX 5090.
- The checklist does not separate the models: 92-95 % for all six at both sizes, a 1-3 point spread (out of 360 answers per cell)
  that is within what one or two items change. Where they differ, item by item (yes out of 6 = 3 seeds x 2 sizes): 'a fern leaf'
  Shutter8 5, Juggernaut author 1, the rest 0; 'fallen copper-colored leaves' Kromoss and both Latentia 6, Shutter8 and both Juggernaut 2;
  'the woman looking slightly away from the camera' Shutter8 0, Juggernaut author 3, Juggernaut 8 steps 5, Kromoss 6, Latentia DMD2 5,
  Latentia 25 2; 'a visible breath cloud' Shutter8 2, Latentia 25 1, the rest 0.
- Limits of the checklist: 'five fingers on each visible hand' got 0/6 from every model (the reader does not count fingers; not a
  verdict on the hands); 'exactly six people' got 0-4/6 and does not match a count by eye (the reader's yes is not reliable for counts).
- Prompt 19 people counted by eye on all 36 images (2026-12-06, after a reader's comment; the first write-up said no configuration
  drew six, which was wrong): exactly six in Juggernaut 8 steps 5/6 (1.0 MP 6 / 6 / 6, 2.4 MP 6 / 6 / 8), Juggernaut author recipe 1/6
  (7 / 6 / 7, 7 / 7 / 7), Latentia 25 steps 1/6 (7 / 6 / 7, 7 / 7 / 7), Shutter8 0/6 (9 / 8 / 8, 8 / 8 / 8), Kromoss 0/6
  (7 / 8 / 7, 8 / 7 / 7), Latentia + DMD2 0/6 (7 / 7 / 7, 7 / 8 / 7); seeds 1200 / 1201 / 1202. Partly hidden people can make a
  count off by one; the three images counted six in the closest look (Juggernaut 8 steps 1.0 MP s1200 and 2.4 MP s1201, Latentia
  25 1.0 MP s1201) were checked at full size. Sheets in I:/HaDeS_MOSS/finetune_compare/check_p19.
- Text (HaDeS MOSS Text Check, prompts 8, 15, 17, 6 quoted strings x 3 seeds = 18 per cell, exact reads): 1.0 MP 15-17/18, 2.4 MP
  15-17/18 for every configuration; the misses are small ('N°' for 'Nº', a dropped word).
- Colour, by measurement and by eye on the sheets: Shutter8 has the lowest chroma (8.9 / 9.2) and a near-neutral balance (b* 3.2 / 3.5)
  and the most clipped highlights of all six (3.03 / 2.35 % of pixels above L* 98); Latentia the highest chroma (16.6-18.2) and the
  warmest balance (b* 8.8-10.5); Juggernaut and Kromoss in between (chroma 11.5-13.9). Darkest: Kromoss and Latentia at 25 steps (L* 43.6-44.7).
- Faces found by ArcFace on the 33 people images per cell: 30-33 at 1.0 MP, 28-33 at 2.4 MP.
- Sheets: I:/HaDeS_MOSS/finetune_compare/sheets/{1mp,2mp}/ (per prompt: 6 configurations x 3 seeds, and a 512 x 512 centre crop at
  100 %); images, logs, checklist, vlm.json, local.json and report.md in I:/HaDeS_MOSS/finetune_compare/; originals with the workflow
  in I:/HaDeS_MOSS/videos/comfy_output/finetune_compare/.

## Model Saver nearest and Dynamic VRAM (2026-12-05)

ComfyUI v0.46.0 loads models with Dynamic VRAM (log: "prepared for dynamic VRAM loading"). The LoRAs are then not baked into the weights
when the model loads: `comfy/ops.py` casts each weight to the compute dtype (bfloat16 for MOSS-Image) at every forward pass and
`LowVramPatch` applies the patches with that dtype as the intermediate dtype. The Saver's `nearest` followed the classic whole-in-VRAM
path (float16 LoRA compute, rounded once), so its files no longer rendered like the live LoRAs (the bfloat16 on-the-fly path already
looked closest to live renders on 2026-11-18, above).
- Test case: MossYume v0.1 + QwenLook Base s1000 x0.60 + Turbo Faithful v0.1 x1.0 (MOSS Multi-LoRA), baked with MOSS Model Saver
  bfloat16, then the file sampled with the same settings and no LoRAs (8 steps, CFG 3.5, euler / simple, shift 9, 864 x 1152, 12 anime
  prompts, seed 1200) against the live recipe. Clean ComfyUI on an RTX 5090.
- The live recipe repeated: 3 of 3 prompts pixel-identical (mean difference 0.00), so ComfyUI is deterministic here.
- Before the fix, mean pixel difference to the live render (0-255) per prompt: `nearest` 5.1-22.4, `stochastic` 9.2-31.8; same
  compositions, other details (a sword's angle, the Chinese text of a poster).
- Fix: when the model is loaded with Dynamic VRAM, `nearest` computes the patched weight the way `LowVramPatch` does (the weight cast to
  the compute dtype, the patches in that dtype, rounded to the stored dtype). After the fix: 12 of 12 prompts pixel-identical to the live
  render (mean difference 0.00). Classic loading keeps the float16 path measured on 2026-11-18.
- Test: `test_saver_nearest_matches_dynamic_vram_lora_weights` (two stacked LoRAs, the compute dtype forced to bfloat16) checks the file
  against the patches applied in bfloat16; `test_saver_nearest_matches_live_lora_weights` still checks the classic path.

## HaDeS MOSS Sakuga8 v1.0: MossYume + Turbo Faithful + QwenLook (2026-12-05)

The maintainer's anime recipe after hours of tests by eye: MossYume v0.1 by duongve (Hugging Face duongve/MossYume, Apache 2.0, a
finetune of MOSS-Image-Base; our file's SHA256 8807f1ea...2747b27 = the author's) + Turbo Faithful v0.1 (8 steps, euler / simple, flow
shift 9 on the KSampler) + QwenLook Base s1000 through MOSS Multi-LoRA. Two open values measured one at a time on a clean ComfyUI, RTX
5090: 12 anime prompts written for this test (adults only, two with quoted text: "MORI CAFE", "NEON HORIZON") x seeds 1200-1202,
864 x 1152, prompt as written, empty negative. Checklist: 6 items per prompt written before any image was seen, the first always "an
anime-style drawing, not a photograph", answered yes / no by MOSS's own text encoder. Blind sheets (letters, order shuffled per prompt,
key in a file) voted by the maintainer: the best image of each seed row (36 rows; ties split).

QwenLook strength (Faithful CFG 3.5):

| QwenLook | blind best per seed row | checklist yes | 'anime, not a photo' | chroma | sharpness | seed comp. r | text exact |
|---|---|---|---|---|---|---|---|
| 0 | 2.5 | 213/216 (99 %) | 35/36 | 18.7 | 441 | 0.47 | 5/6 |
| 0.35 | 8.5 | 214/216 (99 %) | 34/36 | 20.2 | 570 | 0.48 | 6/6 |
| 0.45 | 13.0 | 215/216 (100 %) | 36/36 | 20.7 | 620 | 0.50 | 6/6 |
| 0.60 | 12.0 | 214/216 (99 %) | 34/36 | 21.7 | 687 | 0.54 | 6/6 |

- Overall preference per prompt (12, ties split): 0.60 4.33, 0.35 3.17, 0.45 3.17, 0 1.33. QwenLook is clearly preferred to none; 0.45
  and 0.60 are not separated by this test (one voter, 12 prompts). The maintainer chose 0.60. The only text miss was without QwenLook
  ('NEON HORIZON' read as 'NEON' and Chinese characters, one seed). QwenLook raises chroma, sharpness and how alike the seeds' compositions
  are (r 0.47 -> 0.54). The checklist answered 'anime' for 34-36 of 36 at every strength: it does not see a push towards a photograph.

Faithful CFG (QwenLook 0.60; CFG 3.5 = the 0.60 images above, same graph):

| CFG | blind best per seed row | checklist yes | 'anime, not a photo' | chroma | L* < 2 % | sharpness | seed comp. r | text exact |
|---|---|---|---|---|---|---|---|---|
| 3 | 11.0 | 215/216 (100 %) | 35/36 | 21.2 | 8.52 | 647 | 0.53 | 6/6 |
| 3.5 | 14.0 | 214/216 (99 %) | 34/36 | 21.7 | 8.97 | 687 | 0.54 | 6/6 |
| 4 | 11.0 | 213/216 (99 %) | 34/36 | 21.9 | 9.83 | 701 | 0.56 | 6/6 |

- No clear separation; 3.5 slightly ahead in the vote, and the maintainer's working value: kept. Time per image 4.9-5.4 s (warm median).
- Bake: MOSS Model Saver 1.0.4, bfloat16, nearest (Faithful 1.0 + QwenLook 0.60 into MossYume): renders the live recipe pixel for pixel
  on 12 of 12 prompts (section above). Released as HaDeS MOSS Sakuga8 v1.0 (the same tensors with the final header: title, author,
  licence and the recipe with credits; 3 of 3 prompts pixel-identical again), SHA256 e1158207fdbd082ed9b34df2b86ea8ba1e33b2f17e1a53e25a4a9b88b095a8db,
  10,164,656,464 bytes. Sample with 8 steps, CFG 3.5, euler / simple, flow shift 9 and no turbo LoRA.
- Files: I:/HaDeS_MOSS/mossyume (prompts, checklist, images, report.md, report_cfg.md, votes, blind keys), I:/HaDeS_MOSS/sakuga8_release.
- The maintainer's observations by eye after about 100 renders at 1344 x 1792 (2026-12-06; not measured, no counts): unlike
  MOSS-Image Base, the negative prompt matters on Sakuga8; `3D render, realistic` in it reduces the occasional realistic / 3D look
  (it still appears sometimes); the model recognises many styles, characters and artists by name. The card's and Civitai's samples
  (seed 1200, 1344 x 1792, negative `worst quality, bad anatomy, jpeg artifacts, 3D render, realistic` on most) are single outcomes
  chosen by the maintainer, not a success rate.

## HaDeS MOSS Sakuga8 v1.0 int8 ConvRot and HMS v1 (2026-12-06)

Both made from the released BF16 file with MOSS Model Saver (Suite 1.0.4) on a clean ComfyUI, RTX 5090: int8 ConvRot (Comfy-Org layout,
14 s) and HMS v1 calibrated at the model's own settings (8 steps, CFG 3.5, euler / simple; the Saver calibrates at the model's default
flow shift 5, not the 9 used to sample; 328 s). Header: title, author, licence apache-2.0 and the BF16 recipe with credits (tensor bytes
unchanged by the header rewrite).

| File | Size | SHA256 |
|---|---|---|
| `HaDeS_MOSS_Sakuga8_v1.0_int8_convrot.safetensors` | 5,413,699,774 bytes (5.41 GB) | `b1267d9e4f5f7778085f2b98f439af79a9b2622ebe7b3bf46db21f09062b91a7` |
| `HaDeS_MOSS_Sakuga8_v1.0_HMS_v1.safetensors` | 3,955,670,948 bytes (3.96 GB) | `1380d89fcad6538046ebdc17cc544578aa2ebbd74ef716d1803b2734e43b19d3` |

Against the BF16 file on the 12 anime test prompts above (seed 1200, 864 x 1152, 8 steps, CFG 3.5, euler / simple, shift 9, empty
negative; one seed per prompt):

| Measure | int8 ConvRot | HMS v1 |
|---|---|---|
| Mean absolute difference, full size (0-255), mean (min-max) | 7.7 (3.1-14.0) | 12.2 (6.6-26.6) |
| Same at 48 x 64 px (composition), % | 2.10 (0.84-3.64) | 3.48 (1.92-7.27) |
| Laplacian variance, mean (BF16 772) | 754 | 772 |
| Quoted text exact ("MORI CAFE", "NEON HORIZON") | 2 / 2 | 1 / 2 |

- Same compositions in 12 / 12 for both. int8 is very close to BF16 (smaller differences than the HaDeS MOSS v1.0 Turbo int8 above:
  12.5 / 255 and 2.87 %). HMS changes more details: the swordswoman's sword and hands (the largest difference, 26.6), a sleeve, the
  robot's mouth; on the poster the title moved behind the Chinese line and "NEON" lost its first letter.
- Time per image (warm, including decode and save) about 3 s for both at 864 x 1152. Not measured: other seeds and sizes, the
  1344 x 1792 sample prompts, speed against BF16 on the same run.
- Files: I:/models/diffusion_models/compare (the three Sakuga8 files, nowhere else), I:/HaDeS_MOSS/sakuga8_release/quant (scripts,
  renders, measure.json, sheets).

## Prompt Enhancer style list: which style names MOSS recognises (2026-12-06)

The question was which style names to offer in the Prompt Enhancer's style selector. Scripts and every image are in `I:/HaDeS_MOSS/style_injector` (`render.py`, `judge.py`, `sheets.py`, `fox_sheets.py`).

**Candidates (296).** Style names are taken from the wildcard lists of lumenastrum/clio-style-preview. Only the names are used, never its descriptions. Added to them:

- the Suite's surprise media;
- 17 styles removed from a first cut and put back by the maintainer, because the model is uncensored and the list should not censor it either;
- 90 franchise, studio, game or brand styles.

Two groups are left out entirely: person names (painters, photographers, illustrators, even public-domain ones) and anything sexual. A user can still type a name by hand. Each franchise entry is shown under a generic name of our own and prompted as "In a style inspired by <name>."

**Render.**

- Prompt: "<Style>. <subject>" in "as written" mode, empty negative, seed 1200, 864 x 1152.
- Text encoder qwen3.5 9b int8 convrot, flux2-vae.
- Subjects:
  - an elderly fisherman on a dock;
  - a mountain lake with a cabin;
  - a red fox in a snowy forest;
  - an adult woman in a long coat on a city sidewalk.
- Each style ran on four subjects in each of three models, plus one baseline per model and subject with no style, for 3,564 images.

| Model | LoRA | CFG | Shift | Median time per image |
|---|---|---:|---:|---:|
| SFT | Turbo SFT v1.0 | 1 | 5 | 2.7 s |
| Base | Turbo Base v2.0 | 1 | 5 | 2.7 s |
| Sakuga8 | none | 3.5 | 9 | 4.7 s |

All three ran 8 steps, euler / simple.

**Automatic filter.** MOSS's own text encoder (Qwen3.5-9B through TextGenerate, no sampling) answered "Is this image in the style of: <style>? Answer only yes or no." for each styled image and for the baseline. A style counts as recognised on a subject when the styled image gets yes and the baseline gets no. For franchise entries, the question names the franchise.

Styles recognised on at least 2 of the 4 subjects:

| Section | Styles | SFT | Base | Sakuga8 |
|---|---:|---:|---:|---:|
| Anime and manga | 15 | 10 | 12 | 13 |
| Cartoon | 4 | 3 | 3 | 3 |
| Comics | 11 | 7 | 10 | 8 |
| Drawing | 20 | 13 | 14 | 13 |
| Photography | 36 | 18 | 18 | 21 |
| Design and print | 25 | 11 | 14 | 13 |
| 3D, craft and sculpture | 20 | 10 | 12 | 11 |
| Digital painting and illustration | 16 | 10 | 10 | 12 |
| Painting | 24 | 11 | 12 | 13 |
| Suite surprise media | 18 | 12 | 12 | 12 |
| Put back (no censorship) | 17 | 8 | 8 | 13 |
| Inspired by (franchise / brand) | 90 | 26 | 48 | 37 |
| **All** | **296** | **139** | **173** | **169** |

- 208 of the 296 reach 2 of 4 subjects on at least one model.
- 37 reach no subject on any model.
- Baseline images that already got a yes: SFT 49, Base 33, Sakuga8 38, out of 1,184 questions each.

**The filter is not reliable; the maintainer's eye decided.**

- It misses styles that are tied to a kind of subject. "1950s pin-up illustration" was recognised only on the woman, while the fox comes out as a clearly 1950s painted calendar illustration on all three models. "1930s rubber hose cartoon" scores 0/0/1 and is one of the clearest changes.
- It also says yes to franchise entries for costume details (straps, hair colour, black robes) even where the line work changes little.
- By eye, franchise entries take the line work of the show. No recognisable character appears unless the prompt names or describes one.
- The fox turned out to be the best subject for seeing a style, and fox-only sheets were made for the review.
- After reviewing the sheets (the 88 styles the filter rejects, and the fox sheets of all 296), the maintainer kept **all 296**, noting how many Base recognises, even where only partly. One was then taken out as a person's name: "Symmetrical pastel comedy film still", inspired by Wes Anderson films. The list in the node has **295**.

The per-model numbers above are Qwen's, not a ranking of the styles.

**The selector in the node.**

- **Same image as the measurement:** the Prompt Enhancer with the `style` widget gives the measured image. Checked on three cases: Base pin-up fox, Base Ghibli-inspired fox, and Sakuga8 rubber hose fisherman. The mean difference against the measured JPEG q90 files is 1.6–3.0 / 255, which is the JPEG loss.
- **The franchise name in caption mode:** the first version told the model the style as written, "In a style inspired by <name>". The model then repeated the name in the description without "inspired by" in 2 of 3 captions, for example "rendered in the gritty, high-contrast style of Attack on Titan".
  - Asking it not to repeat the name did not fix it.
  - Now the model is told only our own label, and the name appears only in the prefix. Result: 0 of 12 captions with the name in the description (6 franchise styles, fox and woman, seeds 1 and 2).
- **UI (frontend 1.59.6, clean 8189 instance):** the list (298 entries with `off` and `random`) and its filter, the status line and execution were checked in all three views:
  - classic canvas with HaDeS widgets: `as written` with pin-up;
  - classic canvas with standard widgets: `caption` with a franchise style;
  - Nodes 2.0 / Vue: `caption` with `random`, seed 1234.
- **Workflow:** the chosen style is kept after a page reload. With `random`, the seed row stays active in `as written`, because the seed picks the style.

## Audit fixes after 1.0.4 (2026-12-07)

An outside audit of HEAD 2ebe001 reported 19 findings. Each one was checked against the code before fixing; all were real. These are checks of behaviour, not image measurements.

- **Examples and the style widget:** 29 Prompt Enhancer nodes in 22 example workflows had 11 widget values, the node declares 12. GitHub's CI failed on 2ebe001 for this. After adding `off`, `tests/check_package.py server` passes the 23 shipped examples (clean 8189 instance; its only failures were the Dev Tools, which the repository folder loads and the package leaves out). A new test counts the widgets of every example without a server.
- **Old workflows (frontend 1.59.6, core 0.46.0, clean 8189 instance):** the Prompt Enhancer example as it was before the fix (11 values) was loaded, saved and loaded again in all three views (classic canvas with HaDeS widgets, classic canvas with standard widgets, Nodes 2.0 / Vue). Each time `style` was `off` and the saved node had 12 values.
- **beta at high step counts:** with MOSS-Image's flow sampling at shift 5, ComfyUI's beta schedule has 26 sigmas at 25 steps and 101 at 100, but 150 at 150 steps and 200 at 200 (repeated sigmas merged). The KSampler's report asked for sigma 151 and stopped the node after sampling. The report now takes the slice the core runs: 150 steps report 149 steps run.
- **Multi-LoRA banner with Turbo Faithful:** the classic HaDeS view shows the `8 STEPS` tag and "few-step LoRA · 8 steps, CFG 2" for HaDeS-MOSS-Turbo-Faithful-8steps-v0.1 (its metadata: "8 steps, euler / simple, CFG 2, shift 9"). Before, it showed no tag. The standard and Vue views have no banner; nothing changed there.
- **Tests:** 168 tests in `test_moss_suite.py` (2 skipped by default) pass with the installed transformers and with transformers 5.24.1 (as in CI); `test_moss_train_guard.py` 9, Dev Tools 15, edit eval 4, pair check 7, widgets 12.
- **Not checked:** the package ZIP was not rebuilt (comfy-cli is not installed here; CI builds its own). The training and pair tools (`--grad-check` in every `--ref-checkpoint` mode, plan recipe seal, wait deadlines) compile and the guard has tests, but no training run was made with them.

- **Two UI fixes reported by the user (same day):** with HaDeS Anima Suite installed, MOSS tooltips stayed on screen after a menu was opened (both suites set `window._hadesTooltipGlobalInit`; Anima loads first, so the MOSS hide listeners were never added); and the style list opened at the top. Checked on a clean 8189 instance with the Suite and HaDeS Anima Suite (frontend 1.59.6) in the classic HaDeS view and Nodes 2.0: MOSS Latent's AFTER RUN menu opened, an option picked, the pointer moved away: no tooltip left; the style list opens centred on the chosen style (Bright platformer game, near the end), marked. The classic standard view uses ComfyUI's own widgets, unchanged. Still seen: on AFTER RUN, ComfyUI's own tooltip shows next to the HaDeS one after a short hover.

## HaDeS MOSS Sakuga8 v2.0: blind test against v1.0 (2026-12-12, released file checked 2026-12-21)

- **Model:** a merge on MossYume v0.1 (duongve, Apache 2.0) with Turbo Faithful v0.1, QwenLook Base, an own illustration style LoRA, part of
  KBlueLeaf's MOSS-Image-heal (Apache 2.0) and Hassaku MOSS v0.1 minus Base (Ikena, Civitai 3042737: merges allowed, credit asked).
  `HaDeS_MOSS_Sakuga8_v2.0.safetensors`, BF16, SHA256 `24ce670358c1ec06c6a93fb7ff97ca466c0f456009072f089079b41a9a2093f1`. A least-squares fit
  of its weights on layers 3 / 20 / 27 / 38 (`ffn_down`) gives back the maintainer's recipe:
  Faithful 1.0, QwenLook 0.60, Hassaku 0.70, style LoRA 0.60, heal 0.20; saved with rounding `stochastic`.
- **Setup:** 30 new prompts (15 sentences, 15 tag lists), one seed each (3101-3130), 1152 x 1536, 8 steps, CFG 3.5, er_sde / simple, flow shift
  9, negative `worst quality, bad anatomy, jpeg artifacts`, RTX 5090. Blind sheets, key kept apart, one voter (the maintainer).

| Model | Blind vote (sentences / tags) | Checklist | Sharpness (median) | Chroma | Crushed shadows | Blown | s / image |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1.0 | 5 (2 / 3) | 177/180 | 431 | 21.3 | 1.58 % | 0.13 % | 10.5 |
| v2.0 | 25 (13 / 12) | 172/180 | 778 | 24.6 | 4.21 % | 0.36 % | 9.9 |

- **Misses by eye:** two of v2.0's were real (nobody holds the train straps; the katana at the waist, not across the knees), two were the
  reader's errors (rope bridges, rain). The style range against v1.0 is not
  measured; by the maintainer's eye almost every style still works and a few were lost.
- **Released file:** it is the blind test's candidate: three of its prompts drawn again match its images (at most 1/255 per pixel). The card's workflow (heun / linear_quadratic, 8 steps, CFG 4, shift 5, 2720 x 1536) took 38.1 s and 44.5 s on a clean ComfyUI and drew the maintainer's showcase scene with small details changed (mean difference 6.2/255, a lamp missing); shift 0 (automatic) and 5 gave the same difference. The cause was not looked into.
- **Own style LoRA, artist share:** in the prompts of its 1200 training images the most named artists appear in 2-3 images each, so none
  dominates the data; the similarity of the outputs to each artist was not measured.
- Files: `I:/HaDeS_MOSS/sakuga_c` (blind test), `I:/HaDeS_MOSS/sakuga_v2_release` (package and check).

## Style list on Sakuga8: long prompt against short prompt (2026-12-07)

Renders for the styles video (Basic tutorial 12) on a clean 8189, RTX 5090: Sakuga8 BF16, 1344 x 1792, 8 steps, CFG 3.5, euler / simple,
shift 9, Prompt Enhancer "as written", negative `worst quality, bad anatomy, jpeg artifacts, 3D render, realistic`. Scripts and images in
I:/HaDeS_MOSS/videos/sakuga8_intro (`render_jobs.py`, `renders/`, sheets).

- **Time:** 10.5 s per image (10.47-10.59 s over six seeds, models loaded, from `/history`); with `random` 11.0 s; `caption` with a
  style 12.7-15.7 s (the text encoder writes the description first).
- **Long prompt** (76 words: the woman, red coat, white sweater, jeans, boots, coffee, shop windows, bicycle, leaves), seed 1202,
  24 styles: by eye, many styles barely change the image (Paper cutout, Low poly 3D, Constructivist propaganda poster, Art Deco,
  Stop-motion animation still, Claymation, 8-bit pixel art); clear changes only for a few (Black and white manga page, Ukiyo-e woodblock
  print, Watercolor painting, Vintage 1950s comics, Cinematic film still).
- **Short prompt** ("An adult woman in a long red coat holding a cup of coffee on a city street at sunset.", 19 words), seeds 1200 and
  1202, 16 styles: by eye, most styles change the image clearly (the manga page becomes a full page with panels and balloons, ukiyo-e turns
  the clothes into a kimono, rubber hose, 1950s comics, chibi and the constructivist poster are unmistakable). Still weak with this
  negative: Claymation, Paper cutout, Low poly 3D, Art Deco.
- Reading: a long, precise description leaves little room for the style; with the subject and place only, the style decides more.
  Seen by eye on one subject and two seeds on Sakuga8; not measured on other models, subjects or prompt lengths. Whether the negative's
  `3D render, realistic` holds back the 3D and clay styles was not tested.
- Colours the prompt names stay: with "Charcoal drawing" the street turns to charcoal while the red coat and the sunset keep their colour.
- `random` with the Prompt Enhancer's seed 1-12: seeds 3, 5, 6, 7 and 8 pick franchise-inspired styles; 9-12 give Editorial
  illustration, Commercial illustration, Security camera still and Thick brushstroke painting.
- Caption mode with a style writes the style's own vocabulary into the description (Watercolor painting: "soft wet-on-wet edges,
  translucent washes, and gentle color bleeding").
- Suite Telemetry prints its shift note ("5.0 measured clean") for Sakuga8, whose recipe is shift 9: the note does not know a model's
  own recommended shift.

## Turbo face detailer: settings and Qwen as the face finder (2026-12-06)

Scripts and images: `I:/HaDeS_MOSS/adetailer` (run.py, run_face.py, run_full.py, run_full2.py, measure_full.py, qwen_boxes.py).
Test images: Base + Turbo Base v2.0, 8 steps, CFG 1, euler / simple, shift 5, 1152 x 1536. The detailer runs were Impact Pack's
FaceDetailer (face_yolov8m / hand_yolov8s + SAM vit_b, crop factor 1.6 face / 1.7 hands, feather 20, noise mask on) with Turbo Base
v2.0 at 8 steps, CFG 1, euler / simple; "guide 1024" = guide size and max size 1024.

- **Small faces** (6 wide scenes, faces about 80 x 110 px): every configuration changed the pixels inside the face mask little
  (2-9 / 255; denoise 0.70 at 1024 still 3-8), and a close-up face prompt per crop or the Detailer LoRA 0.7 did not raise the face's
  Laplacian sharpness. A detailer cannot add much detail to a face that small; Base + Turbo v2.0 drew no broken faces in those 12
  images.
- **Full-body faces** (6 scenes x seeds 7 / 8, faces about 100-180 px), guide 1024: ArcFace buffalo_l cosine of each face against the
  original, mean / min / faces below 0.6: denoise 0.40 0.78 / 0.72 / 0; 0.45 0.73 / 0.65 / 0; 0.50 0.71 / 0.63 / 0; 0.55 0.66 / 0.56 / 2.
  In a blind 1:1 sheet (seed 7) the user picked the 0.55 versions (scene prompt or close-up prompt) as the best two in 5 of 5 rows,
  never the original or 0.40; the dancers in motion looked too soft in every version. A close-up prompt per crop added nothing over
  the scene prompt. Face Laplacian ratio x1.00 / 1.01 / 1.02 / 1.03 for 0.40-0.55: sharpness does not capture the preference.
  0.50 is the closest to the blind pick with no face below 0.6.
- **Hands**: Laplacian ratio x0.98-0.99 at every denoise; nothing measured shows a gain (no broken hands in the test images).
- **Qwen3.5 as the face finder** (the MOSS text encoder int8 asked for face boxes in 0-1000, greedy, through the core's Generate Text,
  on the 12 small-face images): 31 of YOLO's 34 faces found (IoU of the matches 0.67-0.95), 1.2-3 s per image after the first; 14
  boxes YOLO did not have, by eye mostly real faces (market vendors, the two small beach walkers YOLO missed), a few heads seen from
  behind. Missed: a partial face at the image edge and one more.
- A caption of the image as the detailer's prompt (the user's own workflow) changed one eye colour (reddish-brown to blue-grey): the
  caption did not name it. Whether the image's own prompt keeps such details was not measured.

## Turbo face detailer: VRAM and time against a full x2 pass (2026-12-08)

Script `I:/HaDeS_MOSS/adetailer/measure_vram.py`, log `vram_results.txt`. Base + Turbo Base v2.0 through MOSS Turbo, 8 steps, CFG 1,
euler / simple, SageAttention. Peak VRAM = nvidia-smi memory.used during the run minus the idle baseline before the server started,
polled every 100 ms; one clean server per arm and budget; `--reserve-vram 24` leaves ComfyUI about 8 GB of the 32 (an emulation of a
smaller card, not one). Times: median after the first run.

- Arms: **D** = `mossImage_base_bf16` + `qwen3.5_9b_int8_convrot`; **C** = `MOSS-Image_Base_HMS_v1` + `qwen3.5_9b_w4a8_gptq`.
- Cases: **G** generate 1152 x 1536; **Q** Qwen asked for face boxes (greedy, the arm's own text encoder; first run only, repeats
  are cached); **P** detailer pass on a 1152 x 1536 full-body image: a 408 x 408 crop around the face scaled to 1024 x 1024, VAE
  encode, denoise 0.50, decode, scaled back and pasted (core nodes); **U** the whole image x2 (2304 x 3072), VAE encode, denoise
  0.50, decode.

| Budget | Arm | G | Q | P (face pass) | U (whole image x2) |
|---|---|---|---|---|---|
| 32 GB | D | 4.4 s / 21.4 GB | 3.2 s / 19.9 GB | 3.2 s / 21.1 GB | 19.7 s / 25.6 GB |
| 32 GB | C | 2.3 s / 12.7 GB | 3.3 s / 11.6 GB | 1.6 s / 13.0 GB | 11.9 s / 26.3 GB |
| ~8 GB | D | 4.5 s / 8.9 GB | 3.4 s / 8.5 GB | 2.9 s / 9.0 GB | 20.3 s / 16.0 GB |
| ~8 GB | C | 2.4 s / 8.5 GB | 2.8 s / 7.8 GB | 1.7 s / 8.6 GB | 12.6 s / 14.7 GB |

- The face pass costs about the VRAM of generating the image (it samples ~1 MP whatever the image size) and less time; the x2 pass
  needs 4 x the tokens: about 6-7 x the time of the face pass, and with ~8 GB left to ComfyUI it still peaked at 14.7-16.0 GB, more
  than an 8 GB card has. Not tested on a real 8 GB card.
- Qwen's boxes for the one face, normalised 0-1000: [461-464, 157, 541-542, 244-245] on all four servers (int8 and w4a8), against
  YOLO face_yolov8m's [529, 245, 632, 381] in pixels = [459, 160, 549, 248].

### MOSS Face Detailer node against Impact FaceDetailer (2026-12-08)

`I:/HaDeS_MOSS/adetailer/run_node.py` + `measure_node.py`; the 12 full-body images above (6 scenes x seeds 7 / 8), Base bf16 + int8
encoder, Turbo Base v2.0 through MOSS Turbo (8 steps, CFG 1), the scene prompt as written, denoise 0.50, crop x1.6 at 1024,
feather 20, seed 1. Impact D50 = YOLO + SAM at the same settings (then its hand pass). ArcFace buffalo_l of the largest face against
the original, mean / min / faces below 0.6; face sharpness = Laplacian ratio inside the YOLO + SAM face mask.

| Version | ArcFace mean / min / < 0.6 | Face sharpness |
|---|---|---|
| Impact D50 (YOLO + SAM) | 0.71 / 0.63 / 0 | x1.02 |
| Node, ellipse 1.41 x the box, hard noise mask | 0.60 / 0.46 / 5 | x1.15 |
| Node, ellipse inside the box, hard noise mask | 0.64 / 0.50 / 3 | x1.05 |
| Node, ellipse inside the box, soft noise mask (kept) | 0.68 / 0.57 / 1 | x0.98 |

- A mask larger than the face (hair, outline) or a hard noise mask redraws more and moves the face further from the original.
- Qwen's boxes held every face Impact's YOLO found in these 12 images (14 of 14), plus two more small people in the background of
  one image where YOLO found one of three (13-20 px faces, real by eye). Kept version: 4.5-6.5 s per image with one or two faces,
  10.0 s with four (the first image 8.6 s, models loading).
- Blind review by the user (`sheet_node_1-2.jpg`, a crop 2.2 x the main face of each image, scaled to 360 px, as original / Impact D50 / node kept, shuffled
  per row, key in `sheet_node_key.json`): could not tell the three apart in any of the 12 rows.
- **Example** `HaDeS MOSS Suite - Face Detailer` on a clean 8189 (`I:/HaDeS_MOSS/adetailer/check_example.py`, local file names): runs, and its
  detailed image matches the measured one (max 17 / 255, mean 0.011; the example samples its own base image).
- **UI (frontend 1.59.6, core 0.46.0, clean 8189 instance, the example loaded):** classic canvas with HaDeS widgets (a field edited
  in its dialog, run), classic canvas with standard widgets (a value changed with its arrow, run), Nodes 2.0 / Vue (a slider's +
  button, run, then the graph serialized and loaded again: all nine values kept). Every run succeeded; the Image Saver showed the
  result. Fixed on the way: two tags cut in the HaDeS view (`crop_size`, `max_faces` now `CROP PX`, `FACES`). Not checked: manual
  resizing, other zoom levels than 80-100 %; the `boxes` outline was then made thicker (3 to 6 px at 1 MP, Python side only).
- **UI, turbo input (same day, after the user's report):** with a MOSS Turbo LoRA connected and on, the node now draws `steps` and
  `cfg` faded and its banner reads `TURBO · euler / simple · 8 steps · CFG 1.00 · denoise 0.50`, as the KSampler does (the same
  helper reads the turbo node for both). Checked on a clean 8189 (frontend 1.59.6): classic HaDeS view (faded with the turbo on,
  normal with it switched off) and Nodes 2.0 / Vue (KSampler and Face Detailer both faded, run succeeded). The classic standard
  view shows ComfyUI's own widgets, which the KSampler does not fade either. Widget test added (15).


## MOSS Image Compare: SSIM / PSNR check and the default threshold (2026-12-08)

- **Script:** `I:/HaDeS_MOSS/imagecompare/measure_threshold.py` (log `threshold_log.json`).
- **SSIM / PSNR against scikit-image 0.25.2** (`structural_similarity` with `gaussian_weights=True, sigma=1.5,
  use_sample_covariance=False, data_range=1` on the same Rec. 601 luminance; `peak_signal_noise_ratio` on RGB), six Face
  Detailer pairs (f1-f6, original against node output): SSIM 0.99964 / 0.99964, 0.99807 / 0.99804, 0.99864 / 0.99862,
  0.99974 / 0.99973, 0.99930 / 0.99929, 0.99934 / 0.99933 (node / scikit-image; the difference is the border handling,
  replicate here); PSNR equal to 0.01 dB on all six.
- **Threshold** (share of pixels whose largest channel difference is above t, in 0-255 levels):

| What | t = 2 | t = 4 | t = 8 | t = 16 | max |
|---|---:|---:|---:|---:|---:|
| Same workflow run again (Face Detailer example, 6 runs against the measured image) | 0.23-0.26 % | 0.09-0.12 % | 0.011-0.021 % | 0.0001-0.0008 % | 16-20 |
| VAE encode + decode (flux2-vae, f1 / f3 / f5) | 14-23 % | 2.1-3.9 % | 0.05-0.40 % | 0.0005-0.017 % | 23-34 |
| Face Detailer, inside its mask (f1-f6) | 76-93 % | 53-81 % | 25-58 % | 4-27 % | - |

  t = 8 is the default: a rerun or a VAE round trip marks well under half a percent, a redrawn face a quarter to more than
  half of its mask. Outside the detailer's mask (mask > 0.5) the largest difference was 4-8: the soft edge below 0.5.
- **UI** (clean 8189, ComfyUI 0.46.0, frontend 1.59.6): classic canvas with HaDeS widgets (slider follows the pointer, ZOOM
  and WHAT CHANGED buttons, drag), classic with the standard widgets option (the viewer and the report stay; the slider follows
  the pointer), Nodes 2.0 / Vue (viewer and report shown; the slider moves on click and drag, not on hover: Vue does not pass
  the pointer to the node; the canvas repaints through the widget's triggerDraw; superseded below: the slider now follows the
  pointer in Nodes 2.0 too). Report read-only. A cached run repaints the
  view. Save / reload keeps the one serialized value (threshold). Not tested: manual resizing in Vue, other zoom levels than 75 %.
- **Slider as rgthree's (same day, two reports from the user: leaving the image fast through the top or the bottom left the
  bar wherever the last pointer event was; a first fix that sent it back to the middle outside the image made a fast pass end
  in the middle):** anywhere over the node the bar is at the pointer's x, whatever its y, clamped to the image; out of the node
  (LiteGraph's onMouseLeave; over the report's text box too, which is a DOM element) A is shown whole, no bar. In Nodes 2.0
  the viewer is drawn on a canvas of its own (WidgetLegacy) that passes only clicks and drags: the widget now listens to that
  canvas's pointermove / pointerleave, so the slider follows the pointer there too. Also fixed in Nodes 2.0: after a page
  reload the viewer stayed two rows high (WidgetLegacy sizes it from computedHeight, stored before the images load; now always
  the current size). Checked on the 8189 with jumps of the pointer (no events in between): classic canvas, inside 0.19, over
  the report rest, out of the node rest, back in 0.37, out through the top of the window rest; Nodes 2.0 after a reload,
  viewer full size, inside 0.20, 0.87, out through the top rest, ZOOM button and hover 0.31. Widget test extended.
- **Only over the image (same day, third report: with the pointer on the node's margin left of the image, clamped to the
  image, B was shown whole):** the bar is at the pointer's x only while the pointer is over the image; anywhere else on the
  node, or out of it, A is shown whole. Every move event sets it afresh, so a fast pass still never leaves it behind.
- **Pairs of a batch (outside audit of the 1.0.6 fixes, M3):** checked on the 8189 with A = (before, before) and B = (before,
  after): the report gives pair 0 IDENTICAL and pair 1 SSIM 0.9996, max 39, 0.22 % changed; the viewer's row reads IMAGE 0 / 1 OF 2,
  the arrows step to pair 1 and back, ZOOM shows pair 1's changed area (pair 0, unchanged, the whole image), WHAT CHANGED pair 1's
  heat map on the face. Classic HaDeS view, standard widgets view (after a page reload) and Nodes 2.0. Switching from Nodes 2.0
  to the classic canvas without a reload left the viewer drawn past the node's narrower width until the reload (not this
  change: the node width changed in the switch).
- **Face Detailer example with it** (8189, the user's own ComfyUI holding the GPU, 29 GB in use): the KSampler image is
  identical to the measured one (max 0); Qwen's face box came out one unit off (bbox_2d [462, 158, 540, 245] against [461, 157,
  541, 245]), so the redrawn face differs (max 55, mean 0.028 over the image). Image Compare on that run: SSIM 0.9997, changed
  0.17 % of the image, inside the detailer's mask 33.3 % changed (mean 7.05, PSNR 31.3 dB, sharpness x0.99), outside it max 4,
  0.00 % changed.

## Face Detailer example: the thirteenth video's take (2026-12-09)

- **Script:** `I:/HaDeS_MOSS/videos/face_detailer/measure_take.py` (log, images and face sheet in `measure/`). A clean 8189 (only
  the Suite and the Manager, `--use-sage-attention`), the example `HaDeS MOSS Suite - Face Detailer` with the local file names
  (Base bf16, int8 encoder, Turbo Base v2.0), models loaded by a first run at another seed; times from `/history`
  (`execution_start` to `execution_success`).
- **Times:** the base image alone (1152 x 1536, 8 steps) 4.3 s; then the whole example with the base image cached (Qwen finding
  the face, the face pass, Image Compare, Telemetry, the saver) 4.0-4.1 s at each denoise.
  In the test take on camera (the Prompt Enhancer's node is new there, so the prompt is read again), the first base render took
  6.2 s (2026-12-10).
- **The face:** Qwen found one face, box [532, 241, 624, 376] = 92 x 135 px in the 1152 x 1536 image; crop [505, 201, 652, 417]
  sampled at 704 x 1024.
- **Image Compare, A = the KSampler's image, B = the detailer's, mask = the detailer's mask:**

| Denoise | Changed inside the mask | Mean diff inside | PSNR inside | Sharpness B / A inside | Changed outside the mask | Where the mask is 0 |
|---|---:|---:|---:|---:|---:|---|
| 0.40 | 33.13 % | 6.63 | 32.06 dB | x0.85 | 0.00 % (max 3) | identical |
| 0.50 | 43.03 % | 8.04 | 30.50 dB | x0.90 | 0.00 % (max 4) | identical |
| 0.55 | 49.24 % | 9.33 | 29.21 dB | x0.92 | 0.00 % (max 4) | identical |

  Whole image: SSIM 0.9996-0.9997, 0.18-0.27 % of the pixels changed.
- **By eye** (face sheet, 3x, not blind): the original face has film-like grain and slightly uneven eyes; the redrawn faces are
  smoother, with more even eyes and a cleaner mouth, and 0.55 moves the face shape and smile a little more than 0.40. The
  Laplacian sharpness inside the mask is below 1 (x0.85-0.92): it counts the grain that went away, so here it does not mean blurrier.
- **Telemetry:** "No findings" (Loader, Prompt Enhancer, Latent, KSampler, Turbo LoRA, Face Detailer read).

## Qwen as a hand and eye finder: phase 1 of the hand / eye detailer check (2026-12-10)

- **Script:** `I:/HaDeS_MOSS/adetailer/hands_eyes/phase1.py` (`ref.json`, `qwen.json`, `report.txt`, `sheets/`). A clean 8189,
  the MOSS text encoder int8 asked through the core's Generate Text (greedy, no thinking, the call MOSS Face Detailer makes),
  boxes in 0-1000. Nothing redrawn.
- **Images (30):** the 12 wide scenes and the 12 full-body images of the face detailer tests (seeds 7 / 8), plus 6 new half-body
  images with the hands doing something (cup, guitar, newspaper, knife, waving, laptop; Base + Turbo Base v2.0, 8 steps, CFG 1,
  1152 x 1536, seed 7).
- **References:** hands = `hand_yolov8s` (Impact Pack's bbox model through ultralytics, conf >= 0.5); eyes = the two eye keypoints of
  insightface buffalo_l `det_10g`. A hand counts as found with IoU >= 0.3, an eye when its keypoint lies inside a Qwen box.
- Qwen once looped on one box (a wide scene: the same hand 17 times); repeated boxes (IoU > 0.9) are counted once (16 dropped).

| Ask | Reference | Found | Qwen boxes | Boxes matching no reference | Time (median) |
|---|---:|---:|---:|---:|---:|
| Hands, whole image | 54 | 52 (96 %), IoU of the matches 0.82 (min 0.60) | 106 | 54 | 1.4 s |
| Eyes, whole image | 158 | 72 (46 %) | 103 | 32 | 1.2 s |
| Eyes, inside the face crop (x1.6, long side 1024, faces >= 40 px) | 70 | 64 (91 %) | 69 | 6 | 0.8 s |

- **Hands, by eye** (the boxes that match no YOLO hand, on 12 of the images: f1s8, f3s8, f5s8, f4s7, h3, h4, h5, p6, s1, s4, s5,
  s6): nearly all are real hands YOLO missed (hands in pockets, a fist at the side, a dancer's hand on a shoulder, hands on guitars
  and at a picnic, small people in the background); 2 pairs of overlapping boxes on one hand; one of YOLO's hands is a blurred
  background patch (h3), which Qwen did not box: of the 2 YOLO hands Qwen did not match, that one and a real hand in p3. Qwen's hand boxes: median
  73 px long side, 67 of 106 at least 40 px, 47 at least 80 px (YOLO's: median 116 px).
- **Eyes:** on the whole image Qwen boxes the eyes of the main faces but not those of small ones (46 %). Inside the face crop it
  finds 91 %; the misses seen on the sheets: a man in profile (the hidden eye has a keypoint but cannot be boxed), a small dark face
  (51 px) and a face cut by the top edge, plus boxes a little off the keypoint. Eye box width = 0.56 x the distance between the eyes
  (median).
- **Reading:** Qwen can box hands about as well as YOLO's hand model, and often finds hands it misses; eyes only inside the face
  crop. Whether redrawing hands or eyes improves them is phase 2 (not measured yet): in the 2026-12-06 tests Impact's hand pass
  did not raise the hands' sharpness, and Base + Turbo v2.0 drew no broken hands there.

### Redrawing hands and eyes: phase 2 of the hand / eye detailer check (2026-12-10)

- **Script:** `I:/HaDeS_MOSS/adetailer/hands_eyes/phase2.py` (`log2.json`, `det/`, blind sheets `blind_{hands,eyes}_1-6.jpg`, key
  `blind_key.json`); lab node `I:/HaDeS_MOSS/lab_nodes/hades_lab_detailer` (not in the Suite), clean 8189.
- **Images (48):** 24 prompts with hands doing something hard (interlaced fingers, coins in a palm, needle, piano, violin, knitting,
  cards, chopsticks, a heart made with the hands, sign language, juggling...) x seeds 7 / 8; Base + Turbo Base v2.0, 8 steps, CFG 1,
  1152 x 1536.
- **Hands:** MOSS Face Detailer's code with Qwen asked for hands; crop x1.7, sampled at 1024, mask ellipse 1.41 x the box,
  feather 20, denoise 0.50, Turbo Base v2.0 8 steps, the image's own prompt, seed 1. Hands found and redrawn in 48 of 48 images;
  5.6 s an image (median); 46 % of the masked pixels changed (median).
- **Eyes:** for each face Qwen finds, the face crop (x1.6, 1024), Qwen asked for the eyes on that crop, only the eyes redrawn
  (ellipse 1.5 x each eye box, feathered), same sampling. Eyes redrawn in 43 of 48 images (none in the rest: faces turned away or
  too small); 3.7 s an image (median); 45 % of the masked pixels changed (median).
- Outside the masks: largest difference 19-20 / 255, in the feathered edge only.
- **User's verdict on the blind sheets** (overall, not counted row by row): the eyes clearly better; the hands better more subtly,
  more detailed, above all the nails.

### MOSS Face Detailer `target` (eyes / hands) in the Suite (2026-12-10)

- **Against the lab node** (`I:/HaDeS_MOSS/adetailer/hands_eyes/check_node.py`, `check_node.json`; 6 of the 48 images, same image,
  prompt and seed): `hands` gives the lab's image pixel for pixel (max difference 0 in 6 of 6); `eyes` differs by at most 7-19 / 255
  in 4 small patches (mean 0.003-0.016: the eye mask is built at the face crop's size, the lab built it at the sampling size);
  2 of the 6 had no eyes to redraw (a pianist seen from the side, the potter's face out of frame) in both.
- **UI (frontend 1.59.6, clean 8189, the Face Detailer example with the local file names):** classic canvas with HaDeS widgets
  (TARGET row last, its list opened and `eyes` picked, status line shows "eyes", run: Image Saver line "eyes of 1 of 1 faces"),
  classic canvas with standard widgets (`target` combo, stepped to `hands` with its arrow, run: "2 of 2 hands"), Nodes 2.0 / Vue
  (list opened and `face` picked, run with `eyes` after a reload, boxes preview with the face and the two eye boxes). Save / reload
  keeps the value; a saved workflow without `target` (widgets_values one shorter) loads as `face` with the other values in place.
  The eye boxes were drawn filled at 6 px (the boxes are about 30 px): outlined thinner now (a sixth of the box's short side).

### Denoise sweep for eyes and hands: the fourteenth video (2026-12-12)

- **Scripts:** `I:/HaDeS_MOSS/videos/eyes_hands/batch.py` (images, the 0.50 pass), `sweep.py` (0.35 / 0.65 / 0.80, blind sheets),
  `strips.py` (strips with the values, `strips_change.json`), `handprompt.py` (`handprompt_change.json`). Clean 8189.
- **Images:** 16 prompts with small hands and eyes (medium and full shots, 8 photo, 8 anime, all adults) x seeds 21 / 22; Base +
  Turbo Base v2.0, 8 steps, CFG 1, euler / simple, shift 5, 1152 x 1536. The sweep uses 12 of them (6 photo, 6 anime).
- **Detailer:** MOSS Face Detailer (Suite 1.0.7) with its defaults (crop 1.6, crop size 1024, feather 20, 8 steps, CFG 1, Turbo
  Base v2.0, seed 1, the image's own prompt) and only the denoise changed; target `eyes` and `hands`, each on the original image.
  About 8 s a pass (median 7.9-9.3 s, models loaded).
- **At the default 0.50** (32 images): the change is small; the largest is in anime eyes (a little crisper; 2 iris colours moved),
  the hands nearly identical.
- **Change inside the mask** (mean absolute pixel difference from the original, 0-255, median of the 12 images):

| Denoise | 0.35 | 0.50 | 0.65 | 0.80 |
|---|---:|---:|---:|---:|
| Eyes | 7.5 | 9.3 | 11.9 | 14.2 |
| Hands | 5.9 | 8.4 | 13.7 | 33.4 |

- **By eye** (every hand strip at 100 %, not blind for this count): hands at 0.80 broke in 12 of 12: in 8 the model drew a small
  whole person from the scene's prompt inside the hand's crop (the woman with the lantern, the man with the umbrella and flowers,
  the adventurer, the man feeding pigeons...), in the other 4 invented objects or melted fingers. At 0.65 one small flaw (white
  fingertips on a gloved hand, a07); at 0.35 and 0.50 none. The eyes never broke; at 0.65-0.80 an iris colour can move (a03: blue to
  lavender).
- **User's look at the blind sheets:** 9 of the 12 eye sheets kept as usable for the video (m04, m05, m07, a01, a02, a03, a05, a06,
  a07); the hand sheets left out because of the 0.80 artifacts.
- **A hand-only prompt** (`A close-up photograph of an adult's hand.` / `A close-up anime illustration of an adult's hand.` into
  the detailer instead of the scene's prompt, same 12 images and seed): at 0.80 no small people (0 of 12, against 8 of 12), but the
  hands still broke in at least 5 of 12 (they let go of what they held: the knife, the umbrella's handle; a glove turned into bare
  fingers; deformed or ghost fingers); change inside the mask 27.3 (scene prompt 33.4). At 0.65 the same as the scene prompt
  (13.6 against 13.7), no new flaws.
- **Reading:** the denoise is how much of the crop the detailer redraws. Up to 0.50 it touches up what is there; at 0.80 it
  draws a new picture in the crop from the prompt, and the scene's prompt asks for the whole scene. A hand prompt removes the small
  people, not the redrawing: for hands keep the denoise at 0.50 (0.65 at most); eyes take 0.65 with a look at the iris colour.

### Eyes and hands: the fourteenth video's take (2026-12-12)

- **Scripts:** `I:/HaDeS_MOSS/videos/eyes_hands_detailer/measure_take.py` (`measure/a03s22/`, the Face Detailer example's graph
  with the local file names, the scene's prompt and seed), then the take itself (`take_full.log`). Clean 8189, models loaded by a
  run at another seed.
- **Image:** the sweep's a03s22 (two adult women shaking hands at a school gate, anime), 1152 x 1536, seed 22, Base + Turbo Base
  v2.0; the same pixels as in the sweep (mean difference 0.0).
- **Times on camera** (`/history`): the base image 6.9-7.3 s with the prompt read; MOSS Face Detailer with the base cached, eyes
  14.5-14.9 s (Qwen finds the 2 faces, then the eyes in each), hands 12.7-13.0 s (2 hands).
- **What the take shows:** eyes, the woman with glasses: the iris changes with the denoise and is a plain blue at 0.65 and 0.80.
  The first eye pass at 0.50 of a session gave a slightly different iris than a later identical run (mean difference 0.055 over the
  image; the later passes at 0.35 / 0.65 / 0.80 matched the measured images to 0.001). Hands at 0.80: her free hand becomes a small
  woman standing at the gate with a hand floating above her, as in the sweep (difference from the measured image 0.013).
- **Change inside the mask** in this image (mean absolute pixel difference, as the sweep): eyes 16.3 / 19.6 / 26.8 / 30.2, hands
  5.7 / 8.0 / 12.1 / 24.9 at 0.35 / 0.50 / 0.65 / 0.80.

## MOSS Image Saver without Suite Telemetry (2026-12-10, Suite 1.0.7)

Every example with a MOSS Image Saver, built by `tools/make_examples.py` and run twice on a clean ComfyUI (8189, RTX 5090): A as published (the Saver's `metadata` from Suite Telemetry), B with the Saver's `metadata` and `primary_stage_metadata` unplugged, so the Saver reads the infos the nodes recorded when they ran. B ran right after A, so every node upstream of the Saver came from ComfyUI's cache. Compared: the PNG's `parameters` text, Saver by Saver. Run record: `<archive>/polish/saver_ab/report.json`.

| Result | Examples |
|---|---|
| identical | 16 of 23: Basic Generation, Turbo, Prompt Enhancer, Draft Preview, Layout Poster, Layout Editor, Layout from a Sentence, Control, LoRA Toolkit, Metadata (two stages, `primary_stage_metadata` connected), Merge Save and Telemetry, Img2Img, Styles, Face Detailer, LoRA Surgery, Low VRAM |
| different, expected | 1: Stage Metadata (Dev): synthetic infos on a solid-color image, no HaDeS node above the images |
| different, the stage | 6: Turbo 8 steps + Upscale x2, Production Poster, Two Stages Two Models, Fixed Pose, Anime to Photo, Photo to Anime: two KSamplers and no `primary_stage_metadata`. A takes the first KSampler (and its note asks for `primary_stage_metadata`); B the one that made the saved image (e.g. Upscale x2: `Size: 2048x2048, Denoising strength: 0.25` instead of 1024x1024; Two Stages: `Model: mossImage_sft_bf16`, the model of the redraw, instead of Base) |

The first B run also showed two gaps, fixed before the run above: with two Prompt Enhancers (Layout from a Sentence: one drafts the boxes, one encodes the prompt) the first one found was the layout draft, now it is the one on the KSampler's `positive` input; and in Fixed Pose the first stage's `moss-color-depth-control` was left out of `Lora hashes` (stage only), now the LoRA hashes are every stage's. Basic Generation without its Telemetry node, regenerated and run: the same `parameters` text as A.

## VAE decode at large sizes (2026-12-10, Suite 1.0.7)

flux2-vae, RTX 5090 (32 GB), ComfyUI's own `VAE.decode` on a random latent, one process per run (peak VRAM by torch, peak RAM of the process). The 2026-11-30 run that closed ComfyUI was at 2944 x 3840.

| Size | ComfyUI's plan | Peak VRAM, whole | Time | Process RAM |
|---|---|---|---|---|
| 1024 x 1024 | 1.06 GiB | 5.65 GiB | 0.7 s | 1.6 GB |
| 1536 x 2048 | 3.19 GiB | 19.88 GiB | 0.9 s | 1.6 GB |
| 2048 x 2048 | 4.25 GiB | 28.62 GiB | 1.1 s | 1.6 GB |
| 2048 x 3072 | 6.38 GiB | 48.91 GiB (spilled into system RAM) | 56.4 s | 21.3 GB |
| 2944 x 3840 | 11.47 GiB | CUDA out of memory at 75 GiB; ComfyUI's tiled retry failed too | - | - |
| 2944 x 3840, tiled (64-latent tiles) | - | 1.31 GiB | 6.9 s | 2.1 GB |

4.91 GiB per megapixel + 0.456 per megapixel squared gives 5.6 / 20.0 / 28.6 / 48.9 GiB for the four sizes that ran whole.

Colour of the tiled decode, on a real MOSS image (the Upscale x2 example's 2048 x 2048 refined fisherman, encoded once, each decode in its own process; the whole decode is 1.07 / 255 mean from the source):

| Tiles (latent / px) | Peak VRAM | Time | Mean difference from the whole decode (/ 255) | Mean signed R / G / B | Pixels more than 4 off |
|---|---|---|---|---|---|
| 64 / 1024 (ComfyUI's default) | 1.31 GiB | 2.8 s | 5.99 | -1.42 / -2.11 / -2.24 | 74.2 % |
| 96 / 1536 | 5.55 GiB | 2.7 s | 4.90 | -1.74 / -2.02 / -1.90 | 60.8 % |
| 128 / 2048 | 16.74 GiB | 2.5 s | 2.79 | -0.73 / -1.07 / -1.34 | 33.1 % |
| whole | 28.62 GiB | 1.1 s | 0 | 0 | 0 |

By eye on a 512 px crop the tiled decode shows no seam; it is a little darker. So the Suite decodes whole whenever the measured need fits (ComfyUI is asked for that much, so it moves the diffusion model out first) and uses the largest tile that fits otherwise.

In the 8189 (clean ComfyUI, HaDeS MOSS v1.0 Turbo, 8 steps, a lighthouse prompt, seed 7), MOSS KSampler with the change: 2048 x 2048 decoded whole, 15 s for the whole run; 2944 x 3840 decoded in 2048 px tiles (needs about 114 GiB whole, 25.9 GiB free), 43 s, ComfyUI's process at 3.8 GiB of RAM at most (the first rule, 7 GiB per megapixel, also tiled 2048 x 2048, which fits: replaced by the curve above). Run records: `<archive>/polish/tiles/`.

## Install and full tour video: the take (2026-12-10, Suite 1.0.7)

- **Setup:** a fresh local clone of ComfyUI 0.46.0 (a277b5b) with only ComfyUI-Manager V3.44 in `custom_nodes`, its own user
  folder, the models read through `extra_model_paths` (Base bf16, int8 encoder, flux2-vae, Turbo Base v1.0), `--use-sage-attention`,
  RTX 5090. The Suite installed on camera from the Manager.
- **ComfyUI version:** MOSS-Image support came in commit e087d8f (2026-10-16); the first tag that contains it is v0.42.0.
- **Manager:** Custom Nodes Manager, search "HaDeS MOSS": one row. Install opens a version list with `nightly` selected first;
  nightly fails with "A security error has occurred" (the Manager wants `allow_git_url_install` for a git install at the default
  security level). A numbered version installs in about 8 s and asks for a restart; the restart takes about 10 s; then 27 HaDeSMoss
  classes in `/object_info` (26 public nodes and the deprecated LoRA Block Weight).
- **git clone** of the repository on 2026-12-10: 2285 objects, 26.06 MiB; `git pull` right after: "Already up to date".
- **Template:** Basic Generation opened from the Templates browser with two files under other names locally: ComfyUI's Missing
  Models panel listed the two (`HaDeS-MOSS-Turbo-8steps-v1.0.safetensors` 3.4 MB, `moss_image_base_bf16.safetensors` 9.47 GB) with a
  Download button each.
- **Times on camera (1024 x 1024, Turbo v1.0, 8 steps, from `/history`):** first run 15.5 s (models loading), second run with a new
  prompt 5.0 s. On the 8189 the same example took 19.1 s for the first run and 4.8-5.4 s after (a new prompt each time).
- **Same image with core nodes only:** UNETLoader, CLIPLoader (moss_image), VAELoader, LoraLoaderModelOnly, two CLIPTextEncode,
  EmptyFlux2LatentImage, KSampler (8 steps, CFG 1, euler / simple), VAEDecode, SaveImage: 10 nodes and 10 links, ran in 4.7 s. Basic
  Generation: 6 nodes (plus the Note) and 9 links.
- **Found in the take:** the node library listed the Suite's categories as 1 Generate, 4 Models, 3 LoRA, 2 Fix and Guide, 5 Compare
  and Check (the frontend keeps the order in which each category's first node is registered); fixed after 1.0.7 by registering the
  nodes sorted by category.
- **Video:** 8:21, English voice and es / fr / de / it tracks, subtitles in 7 languages (`I:/HaDeS_MOSS/videos/install_tour`).

## Turbo Faithful v0.1 on other models and on anime prompts (2026-12-10)

- **Why:** a tester saw Faithful drift further from his own merge on anime prompts than the figures above; is it the prompt domain or
  the model?
- **Setup:** the released `HaDeS-MOSS-Turbo-Faithful-8steps-v0.1.safetensors` through LoraLoaderModelOnly at 1.0, 8 steps, euler /
  simple, CFG 2, flow_shift 9 and 5 (MOSS KSampler), against each model's own render at 25 steps euler / simple CFG 2.5 (model shift);
  1024 x 1024, prompt as written, the default negative; seeds 1001 and 1002; 22 photo prompts (the set above: 18 photographs) and 22 anime
  prompts (12 of the Sakuga8 test, 10 more in the same style). MAE at 512 px (Lanczos, 0-255) over 44 images per row. Re-check first:
  Base, photo, seed 1001, shift 9 reproduced the November renders pixel for pixel (median 13.10, mean 14.85).
- **Models:** MOSS-Image Base (Faithful's teacher); MossYume v0.1 (public anime finetune of Base); a private community merge (figures
  shared with its author, not here).

| Model | Prompts | Shift 9, mean / median | Shift 5, mean / median | Shift 9 closer |
|---|---|---:|---:|---:|
| Base | photo | 15.20 / 14.03 | 22.58 / 21.24 | 40 of 44 |
| Base | anime | 16.87 / 16.04 | 20.58 / 19.33 | 31 of 44 |
| MossYume v0.1 | photo | 13.77 / 13.75 | 20.38 / 19.13 | 40 of 44 |
| MossYume v0.1 | anime | 14.88 / 13.19 | 19.49 / 19.35 | 32 of 44 |

- **Reading:** anime prompts add 1-2 points at shift 9, on the anime finetune too; shift 9 stays closer than shift 5 on both models and
  both domains, by less on anime. The private merge sat about 11-13 points further from its own reference than these two on the same
  prompts, at both shifts and in both domains (shift 9 still closer): there the gap was the model moving away from Base, not the domain.
- Renders and `summary.json`: `I:/HaDeS_MOSS/bd_faithful`.

## MOSS Prompt Library and Prompt Save: example run and UI check (2026-12-14, Suite 1.0.8)

- **Example run** (clean ComfyUI 0.46.0 on port 8189, frontend 1.59.6, RTX 5090; MOSS-Image Base bf16 + Turbo Base v2.0, 8 steps,
  1024 x 1024, seed 7, the `Prompt Library` example with local file names): the first run 21.0 s (models loading), the next ones
  5.0-6.0 s. Index 0 and 2 of the sample library, name mode, and the muted Save unmuted into a test library: every run `success`; the
  second save of the same prompt wrote nothing (`already in ...`). The Image Saver's PNG of index 2 carries the knight prompt.
- **Index on increment from the UI:** two Runs took the index 0 -> 1 -> 2 and loaded entries 0 and 1; each image has its own prompt.
  A single Run that sends the whole library as a list was left out: the Image Saver reads the Prompt Enhancer's prompt from the info
  registry, one entry per node, so every image of such a run would carry the last prompt.
- **Three views** (AGENTS.md): classic canvas with HaDeS widgets (banner, `index` with its own AFTER RUN row, `name` faded unless
  select is `name`), classic canvas with standard ComfyUI widgets, Nodes 2.0 / Vue; the example loaded, ran (index rows advanced,
  name mode found its entry with another case) in each, and kept its values through serialize and reload. Found and fixed: the
  `index`'s control_after_generate was drawn as a native widget above the banner in the HaDeS view; any number with its own
  control now gets the styled AFTER RUN row, as seeds do. Not checked: manual resizing of the two nodes, a library with hundreds
  of entries in the info list (shown up to 50 names).
- **Tests:** `tests/test_moss_prompt_library.py`, 13 tests (save / load by index, name, random; no duplicates; keep both / replace;
  the Enhancer's info; library names cleaned to the folder; .txt and plain JSON lists; errors; re-read on change; the sample library
  never written).
- **The fifteenth video's take** (2026-12-14, Suite 1.0.9, the same clean 8189, recorded at 1440p by `tools/moss_video.py
  prompt_library`; latent seed 42 and Enhancer seeds 27-31 picked on contact sheets, adults only): caption mode with the idea "an old
  lighthouse keeper reading by the window during a storm" (Enhancer seed 1) wrote 64 words, 5.6 s with the image (5.0-5.3 s off
  camera). Prompt Save added to that workflow: 0.01 s, the same again 0.01 s (nothing written: already in). Enhancer seed 2 under the
  same name, keep both: `lighthouse (2)`. Sample library index 0 / 2, as written: 3.8 / 4.1 s. `my prompts.json`, select name,
  "Lighthouse": 4.1 s, the same image as the caption run pixel for pixel. Detailed with an empty idea, Enhancer seed on increment from
  27, batch count 5, Save to `random ideas`: 31.3 s for the five (named by their first words); played back from the library (index
  on increment, batch count 5, as written): 20.8 s, each PNG's prompt equal to its library entry (5 of 5), the five images
  pixel-identical to the measurement's. The libraries the take wrote were removed afterwards.

## Cache: nodes ran again on every run in 1.0.7 and 1.0.8 (2026-12-14, Suite 1.0.9)

Found while measuring the fifteenth video (Prompt Library). Clean ComfyUI 0.46.0 on port 8189, RTX 5090, MOSS-Image Base bf16 + Turbo
Base v2.0, 8 steps, 1024 x 1024, models loaded; times from `/history` (`execution_start` to `execution_success`); script
`I:/HaDeS_MOSS/videos/prompt_library/measure.py`.

- **Cause:** the info registry of 1.0.7 adds two hidden inputs (`hades_graph`, `hades_node_id`) to every node with an `info` output.
  ComfyUI passes hidden inputs to `IS_CHANGED` too; the MOSS Loader's and the Metadata Reader's took only their own inputs and raised
  (`HaDeSMossLoader.IS_CHANGED() got an unexpected keyword argument 'hades_graph'` in the log), and ComfyUI then treats the node as
  changed. `execution_cached` listed only MOSS Latent and MOSS Turbo LoRA: the Loader, the Prompt Enhancer, the KSampler and the
  Image Saver ran on every Run.
- **Before (1.0.8):** the same workflow sent again, nothing changed: 6.4 s (everything ran again). A Prompt Save added to a workflow
  that had run: 6.6 s. An image with the Enhancer `as written`: 5.1-5.5 s.
- **After (1.0.9, the wrapper drops the hidden inputs before calling a node's own `IS_CHANGED`):** the same workflow sent again: 0.01 s,
  every node from the cache. The Prompt Save added: 0.01 s, only the new node ran. An image `as written`: 3.7 s; caption mode
  (the Enhancer writes, then the image): 5.0-5.3 s. No warning in the log. Regression test `test_is_changed_takes_the_hidden_inputs`.
- **Also fixed:** MOSS Prompt Library raised in `INPUT_TYPES` (and was missing from `/object_info`) when `models/moss_prompts` was
  deleted while ComfyUI ran: ComfyUI's cached file list reads the folder's time and raised `FileNotFoundError`. The list is now read
  again. Regression test `test_folder_deleted_while_running`.

## MOSS Storyboard Split: pilot and UI check (2026-12-15)

Clean ComfyUI on port 8189 (frontend 1.59.6), RTX 5090, MOSS-Image Base bf16 + Turbo Base v2.0 (steps and CFG from the file: 8
steps, CFG 1). Sheets 2048 x 1152 (2 x 2 panels of 1024 x 576). Scripts and data in `I:/HaDeS_MOSS/storyboard_pilot`
(`pilot.py`, `pilot2.py`, `analyse.py`, `analyse2.py`, `PILOT_RESULTS.md`). All characters adults.

- **Clean grid:** 24 of 24 sheets (2 stories, photo and anime, x 6 seeds 11 / 23 / 37 / 42 / 58 / 71 x 2 ways of asking: one
  grid prompt, or a Layout Compiler draft with one box per panel) came with two straight white gutters (standard deviation along
  the line 0.0-1.2 / 255). 6.5-7.2 s a sheet with the models loaded; a separate 1024 x 576 image 2.6-3.0 s.
- **Where the gutters fall:** vertical x = 1019-1031, horizontal y = 569-579 (an even grid: 1024 / 576), the same with the grid
  prompt and with the layout boxes: the layout does not place them better. So the node finds the gutters instead of asking for a
  layout.
- **The character across panels (ArcFace buffalo_l, faces 60 px wide or more):** medium shots with the face visible, two adult
  characters, each panel also rendered alone with the same prompt and seed. Mean pairwise similarity, median:

| Character | Panels of one sheet | Separate images | Sheet higher |
|---|---:|---:|---:|
| Woman, thirties, red raincoat | 0.331 (27 pairs) | 0.214 (36 pairs) | 6 of 6 seeds |
| Man, fifties, grey beard, navy sweater | 0.459 (33 pairs) | 0.231 (36 pairs) | 6 of 6 seeds |

  Two different people (woman x man): 0.037. In wide shots or from behind (first run) ArcFace found too few large faces to say
  anything (0.15 against 0.13); by eye the sheets kept face, clothes, light and place there too, the separate images did not.
- **Refining a panel:** 12 panels upscaled to 1280 x 720 (lanczos, VAE Encode, MOSS KSampler `denoise_mode exact`): ArcFace panel
  to refined 0.572 / 0.508 / 0.451 at denoise 0.25 / 0.35 / 0.45, sharpness (variance of the Laplacian) x 1.18 / 1.28 / 1.36,
  mean change 6.2 / 8.6 / 11.5 of 255; about 2.7 s a panel. By eye the same woman at all three values.
- **The node on the pilot's 36 real sheets** (`find gutters`, trim 2): 72 of 72 gutters found, no even-cut fallback; panels
  994-1018 x 547-569 px (smaller where a plain outer border of the gutters' colour was cut too); no gutter pixels left on the
  panel edges.
- **Three views (AGENTS.md):** LoadImage -> Storyboard Split -> Preview Image + Preview as Text, frontend 1.59.6. Classic canvas
  with HaDeS widgets (banner, rows, ran: 4 panels of 1007 x 561), the `even grid` mode run (4 of 1024 x 576); classic canvas with
  standard widgets (ran, saved and loaded again with its values); Nodes 2.0 / Vue (rows typed into its field, 1 x 2 ran: 2 panels).
  Not checked: manual resizing, zoom.
- **Storyboard example** (`examples/advanced/`, the woman's medium-shot story of the pilot as one prompt, Turbo v2.0 auto, the
  frames refined with the character sentence alone as the prompt, denoise 0.3 exact, 1280 x 720): seeds 11 / 23 / 37 / 71 each
  14.6 s with the models loaded (sheet, split, four frames), the same workflow sent again 0.01 s. Gutters found on all four.
  ArcFace panel (lanczos to 1280 x 720) to refined frame: seed 11 0.20 / 0.67 / 0.44 / 0.63 (the 0.20: a small face seen from
  the side), 23 0.45 / 0.53 / 0.51 / 0.55, 37 0.51 / 0.66 / 0.63 / 0.50, 71 0.41 / 0.61 / 0.60 / 0.63; the frames' sharpness
  against the lanczos panel x 0.55-1.15 (with one shared prompt the pass smooths as often as it sharpens; the pilot's
  per-panel prompts gave x 1.18-1.36), so the example does not promise more detail. Seed 23 chosen (every face visible, the
  steadiest figures). The JSON loaded and ran in the clean 8189 frontend with local file names (24.2 s on a fresh server,
  models loading included).
- **Video (Advanced workflow #9, `tools/moss_video.py adv_storyboard`, 2026-12-15):** the workflow built in the clean 8189
  frontend from an empty canvas, models loaded off camera. Measured first through the API (`measure.py`): the sheet alone
  6.57 s with the prompt encoded (5.95 s with it cached), the whole workflow after it 9.13 s (only the new nodes ran), sent
  again 0.0 s, seed 37 14.53 s. In the take: 8.93 s, 9.50 s, 0.01 s and seed 71 15.39 s (so the voice says "under ten
  seconds" and "about ten seconds"); the info said 4 panels of 1009 x 561 as in the example. Seed 37 at full size: a second
  woman in the same red coat behind her in the bakery panel (a clone figure), shown in the video as a limit; seed 71: one
  woman, her face visible in all four panels. The four separate images on screen are pilot 2's seed 23. Retaken the same day with
  "1.1.0" in the last line: 8.89 s, 9.46 s, 0.01 s and seed 71 14.99 s.
- **Tests:** `tests/test_moss_storyboard.py`, 11 tests (gutters off the centre, reading order, outer border, a dark picture edge
  kept, a wide plain stretch not taken for a gutter, the even-cut fallback, even grid, 1 x 3 with trim, a batch of sheets, errors,
  the info trailer).

## MOSS Background Key: game assets pilot (2026-12-16)

Can one prompt draw a sheet of game items that cut into separate transparent PNGs? Clean ComfyUI at 8189, Base bf16 + Turbo
8-steps v2.0 auto (8 steps, CFG 1), seeds 11 / 23 / 37 / 71. Evidence in `I:/HaDeS_MOSS/game_assets_pilot` (`PILOT_RESULTS.md`).

- **Item sheets:** 1536 x 1536, a 3 x 3 grid of nine named items (sword, shield, potion, chest, coins, staff, boots, key, scroll)
  on "a plain pure white background", in three styles (16-bit pixel art, hand-painted, flat UI icons), 24 sheets. 5.8 s a sheet
  with the model loaded (first run 13.3 s). All nine items in their cell on 24 of 24 sheets (216 of 216, by eye); an item reaches
  its cell edge on 3 sheets (painted seeds 23 / 37, icon seed 23; the worst: a staff lying across that runs off the sheet's right edge). Within a
  sheet the items share one style; between seeds the style moves (bold outlines on icon seed 71 only).
- **Green background ignored:** the same 12 prompts with "a plain flat bright green background" gave white backgrounds (border
  median 253 / 254 / 254) and nearly the same images as with "white": so the key works on white, no chroma green.
- **Background:** very flat (std of the background pixels 0.9-2.9 of 255 on all 24 sheets). A plain colour key (every pixel near
  white made transparent) punches holes in white parts inside the objects (the pixel sword's highlight, the potion glass); a key
  that removes only the white connected to the cell border keeps them. Tolerance 16 with a soft edge from 8 to 16 is clean on
  the three styles; at 32 a flat icon potion's glass leaks out through a gap in its outline.
- **Pixel art** reads as pixel art but is not: 53,285 colours on one sheet, antialiased block edges. Not a promise of sprites.
- **Turnaround sheets** (2048 x 1152, front / three-quarter / side / back): the knight 4 of 4 sheets with four consistent views
  (seed 71 adds made-up Japanese-like text); the wizard's last view reaches the right edge on 3 of 4 (seed 71 adds a fifth figure
  cut by the edge). Drawn anime / cel although the prompt says concept art.
- **The node on the 24 sheets** (Storyboard Split `even grid` 3 x 3, trim 0, then Background Key tolerance 16, crop, margin 8):
  0.40-0.48 s a sheet on the CPU, crops 279-512 x 337-442 px, no empty item. Its warning (an edge that is not plain background)
  fired on exactly the three sheets where an item reaches its cell edge (painted 23: 3 items, painted 37: 2, icon 23: 1). By eye
  on 7 sheets (63 items): clean cut-outs; the one flat-icon potion with no outline lost its pale glass; enclosed background (the
  hole of some key bows) stays white, as designed.
- **Three views (AGENTS.md), frontend 1.59.6:** Load Image -> Storyboard Split -> Background Key -> Save Image + Preview as Text.
  Classic canvas with HaDeS widgets (banner, rows, `margin` faded when `crop` is off, ran with crop off: 9 of 512 x 512; the
  `tolerance` tag shortened to TOL, the full word was cut), the workflow saved, the page reloaded and loaded again with its values;
  classic canvas with standard widgets (tolerance 24 and crop on, ran: cropped to 468 x 419; sent again: all five nodes cached,
  0.009 s); Nodes 2.0 / Vue (tolerance typed into its field, 20, ran). Save Image wrote RGBA PNGs (alpha 0-255). Not checked:
  manual resizing by dragging.
- **Game Assets example** (`examples/advanced/`, painted style, seed 11, the pilot's prompt): the sheet is pixel for pixel the
  pilot's painted_white_11 (mean difference 0.0). 17.1 s on a fresh 8189 server (models loading included), the same workflow sent
  again 0.01 s (every node cached). Background Key: 9 items, background (254, 254, 254), 59-95 % of each cell transparent, cropped
  to 469 x 419, no edge warning. By eye at full size: nine clean cut-outs; the potion keeps a thin white rim drawn around it, the
  key's bow hole stays white (enclosed background).
- **Video take timings** (8189, models loaded, after a warm-up run of the whole workflow with another prompt and seed): built
  node by node, the first run (sheet only, prompt encoded) 6.47 s in the measurement, 8.26 s in the test take and 8.94 s in the final take (recording
  and voice running on the same machine), so the video says "under ten seconds"; the second run (Storyboard Split, Background
  Key, Save Image; the sheet from the cache) 0.81 s, 0.92 s and 0.87 s, "under a second"; nothing changed 0.01 s.
- **Tests:** `tests/test_moss_background.py`, 9 tests (white inside an outline kept, a gap lets the background in, the soft
  edge, any plain colour, crop to one size, all background, a rough border reported, errors, registration).

## Storyboard to Video: MiniMax H3 first / last frame clips (2026-12-15)

The Storyboard example's four refined frames (seed 23) as keyframes for MiniMax H3 (core nodes `MiniMaxH3ImageToVideo`,
`SamplerCustomAdvanced`, `ConcatenateVideo`), clean ComfyUI 0.46.0 on an RTX 5090. MiniMax H3 fl2va int8 ConvRot, the Qwen3-VL-32B
nvfp4 AWQ text encoder, video VAE int8 ConvRot, audio VAE fp32; 1344 x 768, 124 frames (5.2 s at 24 fps), res_multistep / simple,
20 steps, BasicGuider, seed 1, no turbo LoRA (the settings of ComfyUI's template `video_minimax_h3_i2v`). License: the MiniMax H3
Community License covers its open weights outside the EU, the UK, South Korea and the USA; inside them MiniMax grants a license on
request (platform.minimax.io/h3-license).

- **One clip per frame (first frame only):** 152-179 s a clip (the first one loads the models). ArcFace (buffalo_l, faces 60 px
  wide or more, every 6th frame) against the frame it started from: mean 0.59 / 0.76 / 0.53 / 0.68, minimum 0.32 / 0.64 / 0.28 /
  0.55 (the low ones when she turns away or looks down); faces found 13 of 21 on the bus stop clip (she turns her back), 21 of 21 on
  the others. The mean face of one clip against another: 0.33, about the storyboard sheet's own 0.33 across panels.
- **First and last frame, two different places (bus stop to bus):** 163 s. Not a morph: the bus pulls in, its doors open, a hard
  cut to her seated inside; the last frame against the bus frame 0.965.
- **One 15 s clip with the four frames as guides** (`MiniMaxH3AddGuide` at frames 120, 240 and the last): four shots with hard cuts,
  but uneven (about 2.7 / 6.8 / 2.7 / 2.6 s) and 986 s, against about 3 x 160 s for three first / last clips.
- **The example run** (`examples/advanced/HaDeS MOSS Suite - Storyboard to Video.json`: the Storyboard workflow, then three first /
  last clips 1 to 2, 2 to 3, 3 to 4, joined): 533.4 s for the whole workflow, sheet and frames included, models loaded from disk in
  the run (527.1 s a second time, after other graphs had run); sent again unchanged 0.02 s; only clip 3's prompt changed:
  164.6 s (clip 3 and the join run again). The film: 15.5 s, 372 frames, 1344 x 768, AAC sound. ArcFace on every 6th frame against the
  nearer of its clip's two frames: 62 of 62 faces, mean 0.69 / 0.70 / 0.63 per clip, minimum 0.30. By eye at full size: the same
  woman and coat throughout, no clone figure.
- **Objects can change between frames:** with "she takes the paper bag, walks out of the bakery ... drinks from a cup of coffee" the
  bag turned into the cup as she stepped outside. Saying what she does with the bag ("puts the paper bag of bread into her coat
  pocket, picks up a cup of coffee from the counter") kept both (159.2 s); the example uses that prompt. The example's film with
  that prompt (527.1 s run): ArcFace 62 of 62 faces, mean 0.69 / 0.70 / 0.58 per clip, minimum 0.30 (clip 2's bakery end, in profile
  looking down at the counter); clip 1's last frame against frame 2 0.969, clip 2's last against frame 3 0.834, clip 3's last
  against frame 4 0.872.
- Sound: every clip has a stereo track (mean about -27.5 dB); not judged by ear here.
- **The video take** (Advanced workflow #10, `tools/moss_video.py adv_storyboard_video`, 8189 instance): the whole workflow
  528.5 s, sent again unchanged 0.42 s, only clip 3's prompt changed 168.6 s; the take's film is a new one
  (`HaDeS_MOSS_storyboard_film_00004_`), played in the video with its sound.

## Comic page and manga page: speech balloons from one prompt (2026-12-16)

Clean ComfyUI (8189), RTX 5090, MOSS-Image Base bf16 + Turbo 8-steps v2.0 auto (8 steps, CFG 1) unless said. Scripts and pages in
`I:/HaDeS_MOSS/comic_page_pilot` (not in the repository). One prompt per page: `A comic book page: a 2 x 3 grid of six panels (two
columns, three rows) separated by thin white gutters, the same character in every panel: <character>. Panel 1 (top left): <scene>,
with a single speech balloon containing the words: "<words>". ... <style>`; style `European comic book illustration, clean ink line
art, flat colours.`

- **Pages:** two stories (a lighthouse keeper, a woman in her forties; a mechanic, a man in his twenties, with a robot) x two formats
  (portrait 1152 x 2048, 2 x 3; landscape 2048 x 1152, 3 x 2) x six seeds = 24 pages, 6.0-6.95 s each (first 19.4 s). A clean grid
  with six panels in order on 24 of 24 (by eye, full size); column widths not always even.
- **Balloons (144):** the right words in 143 by eye on every page at full size and by Qwen (Prompt Enhancer layout mode on each panel,
  line breaks ignored). The miss: one balloon split in two, the second with an invented word ("Ship saved." + "Roon Tea cold.").
  One more page has an extra empty balloon next to the right one; 22 of 24 pages fully clean.
- **Character (by eye, not ArcFace):** the mechanic held on all 12 of his pages; the keeper changed on about 4 of 72 panels (once
  reads as a man, once dark hair, once a brown coat). One odd extra pair of legs in one panel.
- **MOSS Text Check** (layout = the Prompt Enhancer's as-written draft, so the quoted words are the texts asked for): passed 23 of 24
  pages and failed the "Roon" page (`close`, 0.79), the same with `strict` on; it passed the page with the extra empty balloon (it
  checks that the asked texts are there, not that nothing else is). About 1 s a page once loaded. A batch of six pages: 5.5 s, the
  best page passed on in all four batches (the "Roon" page was not picked).
- **x2 pass** (four pages, seed 11: lanczos to 2304 x 4096 / 4096 x 2304, VAE Encode, MOSS KSampler exact, the page prompt):
  35.2-39.0 s a page; Qwen read the same words on 48 of 48 balloons at denoise 0.2 and 0.3. By eye at 0.3: cleaner ink lines and
  letters, small slips gone, no text changed.
- **Comic Page example** (the mechanic, portrait, four pages in one batch, Text Check, the best page at x2 denoise 0.3, Storyboard
  Split 3 x 2): 61.0-71.8 s for the whole workflow on seeds 11 / 23 / 37 / 42, 0.01 s run again unchanged. Text Check passed every
  page of the four batches; by eye the refined page had an extra balloon in panel 5 ("Hello, friend.", where he and the robot meet)
  on seeds 11 ("Idarn.") and 23 ("Here.."), clean on 37 and 42; the example uses seed 37. Every extra balloon of the mechanic
  (1 of 12 pilot pages, 2 of 4 example pages) came in that panel, where two characters face each other.
- **Manga on HaDeS MOSS Sakuga8 v1.0** (8 steps, CFG 3.5, euler / simple, flow shift 9, its negative `worst quality, bad anatomy,
  jpeg artifacts, 3D render, realistic`; no turbo LoRA): a delivery rider, a woman in her twenties, six panels with "manga speech
  balloon" and a quoted sound effect "VROOOM", portrait, six seeds, two looks. 11.3-14.6 s a page (one 23.0 s). Text Check, the six
  balloons: colour 34 of 36 exact (one word doubled, one letter missing), black and white 33 of 36 (one letter missing twice, one word
  added). It also passed a "mednight" seen by eye at full size, so it can miss a one-letter slip. The sound effect came out with
  more or fewer O's: exact on 3 of 12 by Text Check. By eye (sheets, not full size): the same woman on every panel of the 12 pages, the old man in
  panel 5 on all; "Black and white manga, ... no colour" still painted the yellow jacket and red scarf named in the prompt.
- **Manga Page example** (the same workflow on Sakuga8, colour look, sound effect in single quotes 'VROOM' so Text Check checks only
  the six balloons, seed 23): 121.2 s with Sakuga8 loading, 111.2 s loaded (seed 24), 0.00 s run again unchanged; Text Check passed
  the first page (6 of 6); by eye the refined page clean, 'VROOM' drawn.
- **Video take** (Advanced workflow #11, recorded in the 8189 instance with both examples warmed up on another prompt): first run, the
  four drafts, 25.5-27.3 s in three takes (26.4 / 25.5 / 27.3); second run, check + x2 + panels with the drafts cached, 40.1-40.2 s;
  the Manga Page workflow after switching the model, 111.3-112.9 s. Text Check: comic 6 of 6 on all four pages (best image 1),
  manga 6 of 6 on the first page.
- **Not measured:** ArcFace on the character, other comic styles, more than six panels, long lines, whether Text Check's best page
  is the best looking one.

## MOSS AnyPaint: port, Turbo v2.0 and crop mode (2026-12-17)

MOSS AnyPaint (Suite node) ports the moss-anypaint ComfyUI nodes (github.com/alexw5702-afk/moss-anypaint, commit b1df126, MIT) for the
MOSS AnyPaint LoRA (Hugging Face yijunwang2/moss-anypaint, `moss_anypaint_rank32.safetensors`, 148,693,368 bytes, SHA256
`151701bc1a4f572bb62af22e4bc2c6db5b3a755b95c1ae93ad1a388d1ec17078`, the hash Hugging Face lists). Base bf16, flux2-vae, Qwen3.5 int8,
8 steps, euler / simple, CFG 1, clean ComfyUI on port 8189 (RTX 5090). Records in `<archive>/anypaint`.

**Same image as the original nodes.** The twelve cases of the LoRA's showcase (inpaint, outpaint, both; seed 2026, the manifest's
prompts), with lodestones' Base 8-steps DMD2 as the card asks, through the original three nodes and through MOSS AnyPaint: 12 / 12
identical pixel for pixel. Against the author's own result images: mean difference 1.0 to 5.6 (0-255) on the inpaints, 8.1 to 16.2
on the outpaints (same pictures by eye; the author's runtime is not ComfyUI).

**Turbo v2.0 in place of DMD2.** The same twelve cases with HaDeS MOSS Turbo 8-steps v2.0: every object and extension drawn, by eye as
good as DMD2. Change of the kept area against the source (outside the mask and the 32 px seam): 0.80 to 5.91 with v2.0, 0.91 to 5.63
with DMD2 (0-255; the VAE round trip of a whole-canvas pass).

**Crop mode (crop_size), pilot 1.** Six large pictures (2048 to 3840 px), one small mask each, Turbo v2.0. With the scene prompt (the
card's advice: describe the whole picture) the crop paints the scene's main subject inside the crop (a small fisherman, knight,
astronaut, violinist): the model takes the crop for the whole picture. With a prompt of the crop's content it draws the object.
Factor 2 left a visible disc or ring round the painted part on 3 of 6; factor 3 did not.

**Crop mode, pilot 2.** Twelve 2048 / 3072 px pictures (Base + Turbo v2.0 at 1024 or 1024 x 1536, then x2 with a 0.3 redraw), an
empty spot masked with a small ellipse, one object asked for (bowl of oranges, cat, backpack, beach ball, mug, coffee and croissant,
canoe, potted plant, lantern, teacup, robin, toy robot); photographs, a fantasy illustration, an anime illustration, a watercolour, a
3D render. Seeds 7 and 8. Whole canvas with the scene prompt against crop_size 1024 with crop_factor 3 and 4 and a prompt of the
crop's content; a large crop is painted at its own size. Object drawn and in place, by eye on the full-size crops (24 each):

| Mode | Object drawn | Change outside the mask (0-255) | Time a picture |
|---|---|---|---|
| Whole canvas, scene prompt | 10 / 24 | mean 1.45, max 3.56 | mean 44.8 s |
| Crop 1024, factor 3, crop prompt | 21 / 24 | mean 0.012, max 0.032 | mean 10.0 s |
| Crop 1024, factor 4, crop prompt | 21 / 24 | mean 0.015, max 0.033 | mean 11.0 s |

Whole canvas missed the mug, the canoe, the plant, the lantern and the robin on both seeds, and cut the beach ball at the mask's
edge once. The crop misses: the canoe on seed 7 (factor 3 and 4), the plant (factor 3 drew a glass dome and a vase, factor 4 a pot of
grass once), the robin once with factor 4 (a tiny bird outside the spot). The watercolour showed paler patches round the crop's
robin; the other pictures no visible edge. Change outside the mask in crop mode is the soft edge (feather 16) only.

Settings kept: crop_size off by default (the card's whole-canvas pass; the crop needs a prompt of its own content), crop_factor 3 when
it is on (as good as 4, a little faster, no ring), feather 16 (the only value run).

- **AnyPaint example** (`examples/advanced/`, 2026-12-18; Base + Turbo 8-steps v2.0, 8 steps, CFG 1): branch 1 is the pilot's
  desk / mug case (2048 px, the ellipse mask as Load Image's alpha, crop 1024, factor 3, feather 16, seed 7, the crop prompt);
  branch 2 an outpaint of the beach picture brought down to 1024 px, 256 px added left and right, the scene prompt, seed 1. The
  inpaint is pixel for pixel the pilot's crop3/desk/7 (mean difference 0.0). The outpaint (1536 x 1024), by eye at full size: palm
  trees drawn on both new sides, no visible join. 37.7 s on a fresh 8189 server (models loading included), the same workflow sent
  again 0.58 s (nothing sampled again).
- **Found on the example and fixed:** the Image Saver read its settings only from a MOSS KSampler, so after AnyPaint `%seed%` came
  out empty and the A1111 line had no steps / seed / size; it now takes them from AnyPaint's info when there is no KSampler (and
  the shift, now in AnyPaint's info), and lists the AnyPaint LoRA and the turbo among the LoRAs (test in
  `tests/test_moss_anypaint.py`). In the HaDeS view, steps and CFG were not faded while a turbo that is on is connected (the
  backend uses the turbo's): the node now has its own installer as the Face Detailer (faded steps / CFG, the banner shows the
  turbo's settings and the crop size; regression test in `tests/test_moss_widgets.mjs`). Labels `reference_size` (cut in the HaDeS
  view) and `anypaint_lora` (cut in Nodes 2.0) shortened to REF PX and ANYPAINT.
- **Three views (AGENTS.md), frontend 1.59.6, clean 8189 instance**, the example loaded: classic canvas with HaDeS widgets (banner
  with the turbo's settings, steps / CFG faded under the turbo, crop_factor / feather faded with crop off, advanced fold opened,
  the outpaint seed typed into its dialog, ran; Image Compare showed the mug under its slider with its report); classic canvas
  with standard widgets (seed raised with its arrow, ran: the inpaint branch's 10 nodes came from the cache); the workflow saved,
  the page reloaded and loaded again with all values of both nodes; Nodes 2.0 / Vue (same fading, seed typed into its field,
  ran, the inpaint branch cached again). Not checked: manual resizing by dragging.
- **Video take** (Advanced workflow #13, 2026-12-19, recorded in the 8189 instance after a warm-up of the whole example with other
  prompts and seed 99): first run (the inpaint branch built node by node, prompt encoded, 2048 x 2048, crop 1024) 11.22 s in the
  measurement, 17.59 s in the test take, 14.41 / 14.26 / 14.57 s in three English-only takes, 17.55 / 18.25 / 14.14 s in three
  takes with the four dubbed tracks; second run (the outpaint branch, the inpaint from the cache) 15.87 s in the measurement,
  16.40 / 16.98 / 16.91 s in the English-only takes, 20.72 / 21.97 / 17.36 s in the dubbed takes. The times move by several
  seconds from take to take (cause not looked into; the models reload with dynamic VRAM loading on each run), so the voice gives
  no number: lines 29 and 52 say the time of the run is on screen, and the screen shows the take's own time (final take: 14.1 s
  and 17.4 s). The take's mug and beach are the example's images (seed 7 crop3/desk/7; seed 1 beach: palm trees on both new
  sides, no visible join, by eye at full size).

## Outside audit of ed91888: checks after the fixes (2026-12-18)

- AnyPaint example re-run on the clean 8189 after the LoRA loading changed to one read per file (`apply_lora`): the inpaint is
  pixel for pixel the pilot's crop3/desk/7 image again (mean abs diff 0.0, max 0.0).
- UI on frontend 1.59.6: CFG number box on MOSS AnyPaint opened on a first and a second click, 2.5 typed and kept (classic
  HaDeS view); the per-node widget switch shows greyed out while the global standard-widgets setting is on; Layout Editor box
  text edited in its dialog and kept in the draft, height fixed in the HaDeS view and free in the standard view (1500 px kept);
  Layout Editor in Nodes 2.0 shows the selected box's rows in full. Not checked by eye: the LoRA picker (it lists the user's
  LoRA names), two quick + ADD LORA clicks.
- Tests: suite 186 (2 skipped), AnyPaint 9, detailer 24, audit fixes 12, the other test files, widgets 20: all pass.

### Example workflows regenerated (2026-12-18)

- `tools/make_examples.py` on the clean 8189 changed 12 of the 31 examples, in two ways only: the Turbo LoRA node's CFG left at
  its default, 0 (auto, since 2026-12-10), where the files had 1.0 (9 nodes in 8 examples), and the Layout Editor's `prompt`
  and `latent` outputs added to the saved node (4 examples; ComfyUI already added them on load, unconnected).
- Auto takes CFG 1 and shift 5 from the metadata of every turbo file these examples use (Turbo v0.6, 8-steps v0.7, v1.0, v2.0),
  the model's own shift. Each of the 8 turbo examples (Turbo, Turbo 8 steps + Upscale x2, Metadata, Face Detailer, Prompt
  Enhancer, Fixed Pose, Low VRAM, Two Stages, Two Models) was run as generated and with CFG 1.0: every saved image is the
  same pixel for pixel (mean abs diff 0.0). Two Stages, Two Models first differed by 1/255 on a few pixels (mean 0.007) when its
  second run kept the models loaded; with ComfyUI's models and cache emptied (/free) before each run the difference is 0.0,
  and a second run that only changes the turbo strength by 1e-7 (CFG 1.0 both times), without the reset, differs the same way, so it is the reuse of loaded weights, not the CFG.
- The Layout Editor and Layout from a Sentence examples load in the browser with every link in place and the six outputs.
- `make_examples.py --run`: a required widget an example leaves out now takes its default, as in the editor file (the Face
  Detailer's `target`, added after its example, failed validation).

## Prompt recipes: the same image from a library, and UI check (2026-12-22)

- **Setup:** RTX 5090, clean ComfyUI on 8189 (`--use-sage-attention`), MOSS-Image Base bf16. An image is made and kept by MOSS Prompt Save
  (`recipe_info` from the MOSS KSampler); another graph loads the entry with MOSS Prompt Library, every setting wired, and the same model
  and LoRAs loaded by hand. Models and memory freed between making the images and drawing them again. Difference per channel, 0-255.

| Recipe | Settings | Loaded through | Max difference |
|---|---|---|---:|
| caption prompt, Faithful v0.1 x 0.9 in the Multi-LoRA | 832 x 1216, 8 steps, CFG 3.5, er_sde / simple, shift 9 | Prompt Enhancer / CLIP Text Encode | 0 / 0 |
| layout prompt, Turbo v2.0 on the turbo input | 1216 x 832, 8 steps, CFG 1, euler / simple, shift 5 | Prompt Enhancer / CLIP Text Encode | 0 / 0 |
| sample recipe: fisherman at sunrise | 1216 x 832, 8 steps, CFG 1, euler / simple, Turbo v2.0 in the Multi-LoRA | Prompt Enhancer | 0 |
| sample recipe: travel poster | 832 x 1216, the same | Prompt Enhancer | 0 |
| sample recipe: heron in watercolour | 1024 x 1024, the same | Prompt Enhancer | 0 |

- **Not measured:** another GPU, attention, PyTorch or ComfyUI version; int8 and HMS files; 25-step images; AnyPaint, img2img and edits
  (the recipe does not hold their images, and its notes say so).
- **UI, frontend 1.59.6, in the three views** (classic canvas with HaDeS widgets, with the standard widgets, Nodes 2.0): the line with the
  number of prompts and the entry chosen, OPEN, the links to the KSampler and the Latent. The example ran from Nodes 2.0, twice: the same
  recipe was added once. Workflow saved and loaded again in the two classic views: the same links and values.
- **Window, on a throwaway library:** search, rename, move by number (the node's index followed its entry), save, a file changed
  meanwhile (refused, then saved on request), a wrong number (named, nothing written), closing with unsaved changes (asks), a read-only
  sample saved as a new library; typing in a field did not trigger ComfyUI's shortcuts (after a click on the list they did: found by
  the audit below, fixed); a 64-bit seed came back unchanged. A 398-prompt library
  opened in 32 ms and searched in 2 ms.
- **Route:** a request from another origin gets 403, a body that is not JSON 415, a file outside `models/moss_prompts` 404.
- **Blank linked rows, found here:** frontend 1.59 marks a widget whose input is linked as suppressed by the connection and draws nothing
  for a custom one, so linked rows of every HaDeS node were empty on the classic canvas. Fixed in the shared row code.
- **Untested:** touch screens, subgraphs, dragging links by hand onto the new outputs.
- Files: `I:/HaDeS_MOSS/prompt_library_recipes` (`identity.py`, `sample.py`).

## Outside audit of a3f2d25: the fixes checked (2026-12-22)

- **Findings:** 26 reported; 24 real, each reproduced or read in the code first. Not changed: library names such as `NUL` or `CON` (saved
  without trouble on Windows 11; Windows 10 not tried), and links inside `models/moss_prompts` (ComfyUI follows links in every
  model folder on purpose).
- **Keys with the window open, real key presses, frontend 1.59.6:** before, after a click on a prompt, `n` opened the Node Library, Ctrl+S
  ComfyUI's save dialog, and Escape did nothing; Delete removed no node. After, with the focus on the page itself: `n` opens nothing
  (pressed on the classic canvas with HaDeS and with standard widgets; Nodes 2.0 uses the same window), Ctrl+S opens no dialog and Escape closes the window.
- **Linked rows:** a click on the linked denoise row moved its hidden value from 1 to 0.3 in Nodes 2.0 (not on the classic canvas); now it
  stays at 1, and the same slider without a link still moves. A linked advanced row no longer shows under SHOW N ADVANCED.
- **Slow answers (the first one held 1.2 s):** two clicks on OPEN keep the edit typed in the window; a node removed while its library is
  read opens no window; a Multi-LoRA removed with its LoRA list open, or while it loads, leaves no list behind.
- The Prompt Recipes example ran after the changes.
- **Read in the code, not seen on screen:** the library list of nodes inside subgraphs, the Layout Editor's summary on a draft without one.
