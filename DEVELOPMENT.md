# HaDeS MOSS Suite: tests and tools

For people working on the Suite or repeating its measurements. This page, the tests and the tools are in the git repository only, not in the Comfy Registry package.

## Tests

`tests/test_moss_suite.py` checks the nodes against the real ComfyUI core on a tiny synthetic MOSS-Image model (CPU, a few seconds, no model download). From the ComfyUI folder:

```bash
python custom_nodes/HaDeS-MOSS-Suite/tests/test_moss_suite.py
```

Frontend setting tests (Node.js, no extra packages):

```bash
node --test custom_nodes/HaDeS-MOSS-Suite/tests/test_moss_widgets.mjs
```

Node checks without a model (CPU): `tests/test_moss_prompt_library.py` (Prompt Library / Prompt Save, on a temporary folder), `tests/test_moss_storyboard.py` (Storyboard Split, on drawn sheets), `tests/test_moss_background.py` (Background Key, on drawn items), `tests/test_moss_anypaint.py` (AnyPaint canvas, reference and patch), `tests/test_moss_detailer.py`, `tests/test_moss_imagecompare.py`.

Dev Tools and tool checks (CPU, no model loading): `python custom_nodes/HaDeS-MOSS-Suite/tests/test_moss_dev_nodes.py`, `tests/test_moss_pair_check.py`, `tests/test_moss_edit_eval.py`.

Every new node also requires real frontend acceptance in classic HaDeS, classic standard widgets, and Nodes 2.0 / Vue. The Dev Tools were checked in all three on frontend 1.57.4; mode-switch fixes and execution evidence are in [`tools/RESULTS.md`](tools/RESULTS.md#three-view-frontend-acceptance-2026-11-11).

Set `HADES_MOSS_TEST_CUDA=1` to include the CUDA quantized-export checks; the default run uses CPU. CI tests ComfyUI v0.43.0 on Linux and Windows, and upstream master on Linux. A second CI job checks the Comfy Registry package as a user gets it: `comfy node pack` builds the zip from the commit, `tests/check_package.py contents` checks what ships and what must not (tests, CI, docs, the other tools, the Dev Tools), and a clean ComfyUI with only the unpacked zip must register exactly the distributed nodes, serve their frontend files, log no import failure and know every node of every example with its widget count (`tests/check_package.py server`). These checks use small synthetic weights; they do not measure image quality or full-model VRAM. Audit-fix evidence: [`docs/AUDIT_0.6.1.md`](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/docs/AUDIT_0.6.1.md).

## Tools

- `tools/moss_pair_check.py reference.png candidate.png [--no-prompt]`: checks that two images saved by the MOSS Image Saver (or two Telemetry json files) are a fair A / B pair: same size and the same seed, steps, CFG, sampler, scheduler, shift, denoise, SLG and prompt. A different model or LoRA is listed, not rejected. Exit code 1 when a setting differs.
- `tools/moss_edit_eval.py --mode spectra | prepare | run | report`: controlled-reference MOSS-edit layer ablations against a running ComfyUI. Persistent images and exact run records go to `--out`; protocol and measured results: [`tools/RESULTS.md`](tools/RESULTS.md#moss-edit-layer-ablation-2026-11-10).
- `tools/moss_native_mix_convert.py`, `moss_codec_capture.py`, `moss_hms_calibrate.py`, `moss_hms_gptq.py`, `moss_hms_assemble.py`: the HMS v1 quantization recipe (mixed native W4A8 / W6A8, GPTQ-calibrated, loaded by the stock `UNETLoader`; about 3.96 GB for MOSS-Image Base or HaDeS MOSS v1.0 Turbo). Steps, measurements and the research that led to it (native baselines, rejected codecs): [`tools/RESULTS.md`](tools/RESULTS.md), from "Experimental quantization". Evaluation helpers: `moss_quant_grid.py`, `moss_hms_score.py`, `moss_quant_compare.py`, `moss_text_eval_batch.py`, `moss_text_score_fails.py`.
- `tools/moss_eval.py --mode bias | compare`: ethnic bias on neutral and explicit prompts, SFT vs Base on photo, illustration, text and layout prompts, with stock nodes only.
- `tools/moss_eval.py --mode groups`: which layer groups carry the SFT → Base change (needs this suite installed).
- `tools/moss_eval.py --mode lora --lora <name> --lora-model <file>`: which layer groups carry a LoRA's effect.
- `tools/moss_lora_atlas.py --lora <name> --out <dir>`: a LoRA's per-group profile and block recipes checked on other prompts. On three LoRAs no recipe beat the full LoRA or a strength change ([`tools/RESULTS.md`](tools/RESULTS.md#lora-atlas-block-recipes-on-three-loras-2026-11-17)); a research tool.
- `tools/moss_eval.py --mode bias_merge`: ethnic bias of SFT / Base merges.
- `tools/moss_eval.py --mode shift`: square sizes x flow shifts (composition scale, native detail).
- `tools/moss_eval.py --mode slg`: skip-layer guidance blocks on text and portrait prompts, SFT and Base.
- `tools/moss_eval.py --mode schedulers`: sampler x scheduler x steps against a 60-step reference.
- `tools/moss_eval.py --mode attention | progressive`: attention backends and int8 speed; two-resolution sampling.
- `tools/moss_eval.py --mode turbo | turbo_groups | turbo_files`: few-step LoRAs against each other, which layer groups carry them, LoRA files at any prompt set, size or aspect (`--height`).
- `tools/moss_dmd_train.py`: trains a few-step LoRA by DMD on one GPU (shared base, hooked LoRAs, regression term, gradient checkpointing, atomic checkpoints and resume); the turbo LoRAs come from it.
- `tools/moss_pcm_train.py`: trains a phased-consistency (PCM) LoRA on one GPU from a DMD run's regression pairs; the Detailer comes from it. It checks that every pair's prompt has its embedding and, for an older untagged cache, that the data run's report records the same draw, and writes the pairs it used to `data_manifest.json`. Both trainers seal a run's recipe (`run_identity.json`, `--steps` included) and refuse to resume with another one; more updates are allowed.
- `tools/moss_activations.py`, `tools/moss_bias_turbo.py`, `tools/moss_bias_fit.py`: per-step biases in place of (or on top of) a few-step LoRA.
- `tools/moss_edit_train.py`: trains a MOSS-Image LoRA on one GPU (flow matching, shift 5, gradient checkpointing, held-out previews, resumable checkpoints): an edit LoRA from reference / target pairs, or with `--t2i` a plain text-to-image LoRA from images and captions (style or identity).
- `tools/moss_edit_pairs.py`: removal pairs for an own edit LoRA by reversed inpainting, checked by Qwen3.5-9B, with review sheets.
- `tools/moss_slider_train.py`: image-free slider LoRAs (a direction between two prompt suffixes, or between image pairs the model renders itself).
- `tools/moss_dataset_inventory.py`, `tools/moss_forge_dataset.py`: a read-only CSV inventory of image folders, and a text-to-image dataset picked from it, captioned by the MOSS text encoder.
- `tools/moss_qwen_dataset.py`: daily Qwen-Image dataset batches (random prompts, renders, automatic checks, review sheets).
- `tools/moss_turbo_v10_prompts.py`: the training prompts of Turbo v1.0.
- `tools/moss_baked_turbo_eval.py`, `tools/moss_v094_range_eval.py`, `tools/moss_v094_sft_heldout.py`, `tools/moss_v094_vs_v07_eval.py`, `tools/moss_v094_vs_v09_eval.py`: the measurements behind the HaDeS MOSS v0.9.4 Turbo card ([`tools/RESULTS.md`](tools/RESULTS.md)).
- `tools/make_examples.py`: regenerates `examples/` from the node definitions of a running ComfyUI.
