# Changelog

All notable changes to the **HaDeS MOSS Suite** are documented in this file.
The project adheres to [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Fixed

- **A second tooltip on HaDeS Anima Suite nodes:** with both packs installed, the MOSS tooltip also showed on Anima's rows and
  buttons, and in Nodes 2.0 Anima's could show on the MOSS banner buttons. MOSS tooltips now show only on MOSS nodes.

## [1.4.0] - 2026-12-22

### Added

- **Prompt recipes.** MOSS Prompt Save has a `recipe_info` input: with the MOSS KSampler's (or MOSS AnyPaint's) info it keeps the
  seed, size, steps, CFG, sampler, scheduler, denoise and shift with the prompt, and the names, strengths and hashes of the model
  and LoRAs. MOSS Prompt Library gives them back in nine new outputs (after `info`, so saved workflows keep their links). Five
  recipes gave their image again pixel for pixel on the same machine (`tools/RESULTS.md`). Entries without a recipe work as before.
- **A window for the prompt library** (OPEN, on MOSS Prompt Library): search, read, choose, add, edit, rename, move and delete
  prompts, and edit their recipe, without leaving ComfyUI. The node shows how many prompts the library holds and which one is
  chosen. It uses the Suite's first server route, `/hades_moss/prompts`, which only reaches the files in `models/moss_prompts`.
- **README with pictures**, and shorter: the front page shows what the Suite does; the node reference is now `NODES.md`, the example
  workflows `EXAMPLES.md`, and the tests and tools `DEVELOPMENT.md`. The pictures stay on GitHub, not in the Registry package.
- `HaDeS MOSS sample recipes.json` (three recipes, read only) and the example `HaDeS MOSS Suite - Prompt Recipes.json`.

### Fixed

- A row whose input is linked was drawn blank on the classic canvas with ComfyUI frontend 1.59 (the MOSS KSampler's seed, for
  one). It stays and says that its value comes from the linked input; the KSampler's and the Latent's status lines no longer show
  values that a cable replaces.
- Outside audit of a3f2d25, the findings that were real (each reproduced or read in the code first):
  - MOSS Background Key: a NaN pixel no longer reaches its outputs. MOSS Prompt Enhancer: an answer whose caption is null is refused
    instead of going on as the prompt `null}`. MOSS Metadata Reader: a file with a malformed recipe no longer makes the node run
    again every time.
  - MOSS Model Block Merger, LoRA groups and the HMS saver say that a model is not MOSS-Image instead of failing on a missing `layers`.
  - MOSS Image Saver: two LoRAs of the same name, one in a subfolder, keep both hashes in any order. MOSS Image Compare: alpha outside
    0-1 is clamped, as the colours are. MOSS Storyboard Split: a plain margin wider than its search window is left whole, not cut
    half way. MOSS Face Detailer: feather 0 is 0 for the eyes too.
  - Multi-LoRA's LoRA list closes when its node is removed; the Layout Editor's summary can be written on a draft that has none.
  - Prompt libraries: NaN is never written, a file that is not UTF-8 is named, two images with another text encoder or VAE are two
    recipes, and a new library cannot take the name of the Suite's sample (it would hide it).

## [1.3.0] - 2026-12-19

### Added

- **MOSS AnyPaint** (2 Fix and Guide): inpaint, outpaint and both at once with the MOSS AnyPaint LoRA (yijunwang2, Apache-2.0,
  downloaded by the user), ported in one node from the moss-anypaint ComfyUI nodes (alexw5702-afk, MIT; the license in
  `licenses/moss-anypaint-MIT.txt`): the same image as the original nodes on the LoRA's twelve showcase cases, pixel for pixel;
  the reference placement is an object patch of the node's own model copy; the Suite's `turbo` input (Turbo 8-steps v2.0 works
  as well as the card's DMD2); a crop mode for small masks on large pictures (21 of 24 objects drawn against 10 of 24 on the
  whole canvas, about 4x faster, the rest of the picture unchanged; the prompt then describes the crop) and an `info` output.
  Measured in `tools/RESULTS.md`; tests (`tests/test_moss_anypaint.py`, in CI). Example workflow
  `examples/advanced/HaDeS MOSS Suite - AnyPaint.json` (an inpaint in crop mode and an outpaint).
- **MOSS Image Saver** reads MOSS AnyPaint's info when there is no MOSS KSampler: steps, sampler, CFG, seed, size and shift in
  the A1111 line and `%seed%` in the file name; the AnyPaint LoRA and its turbo are listed with the LoRAs.

### Fixed

- Outside audit of ed91888 (findings checked against the code one by one, the real ones fixed; tests in
  `tests/test_moss_audit_fixes.py`, in CI, and in the widget tests):
  - Turbo, Draft Preview and AnyPaint LoRAs read their file once and, under a control adapter, a LoRA made for MOSS's own
    `video_embedder` is fitted to the widened one instead of dropped; the control check reads the embedder module's own width.
  - AnyPaint: crop mode with a mask on the GPU, a mask batch that does not fit refused in crop mode, the info says when the crop
    could not be used (padding set or no mask).
  - Model Saver: the bias of a quantized layer is saved, and a bad file name fails before HMS v1 calibrates; HMS v1 retries GPTQ
    with more damping on a Hessian that does not factor.
  - Image Saver: a Loader read by a later node is no longer dropped from the info list in a long session; two LoRAs with the same
    file name in different folders keep both hashes; `%width%` / `%height%` with no size known are filled by ComfyUI.
  - Background Key: can be cancelled mid image, crop padding in each image's background colour, NaN pixels; Depth Map frees GPU
    memory first and defaults to a file that is there; Compare Sheet keeps transparency; Image Compare clamps both images.
  - LoRA Resize and LoRA Merger read a file replaced under the same name again; a merge of a model that is not MOSS-Image says so.
  - Metadata Reader, Prompt Library, Text Check, Prompt Enhancer and Telemetry: malformed metadata, JSON or answers are reported
    instead of crashing (paths on another drive, null captions, unclosed think blocks, boolean or NaN boxes).
  - Frontend: a slider's number box opens again on a second click; sliders show as many decimals as their step (0.001 shows
    three); the per-node widget switch is greyed out while the global setting is on; the Layout Editor's text dialog keeps an
    edit after a run changed the draft; popups clean up their listener and close with their node; one LoRA picker per click;
    Multi-LoRA and Layout Editor heights follow their content in Nodes 2.0; the Layout Editor can be stretched in the standard
    view; Python tooltips are escaped; a text row keeps 0 and its input's min / max.
- Example workflows regenerated: the Turbo LoRA node's CFG at 0 (auto, from the LoRA file: the same images as the 1.0 the files
  had, pixel for pixel, measured in `tools/RESULTS.md`), and the Layout Editor's `prompt` / `latent` outputs saved.

## [1.2.0] - 2026-12-16

### Added

- **MOSS Background Key** (1 Generate): makes the plain background of an image transparent, for game assets and stickers: the
  background colour comes from the image's border and only the background connected to the border is removed, so white parts
  inside an object stay; soft edge, optional crop to the object (one size for a batch), outputs `rgba` (for Save Image's PNG
  with transparency), `image`, `mask` and `info`. Torch only. On the game assets pilot's 24 item sheets (216 items) it keyed
  every item in about 0.4 s a sheet (`tools/RESULTS.md`). Tests (`tests/test_moss_background.py`, in CI); checked in the three
  views.
- **Game Assets** advanced example: one prompt draws a 3 x 3 sheet of nine game items on a plain white background, MOSS
  Storyboard Split cuts the even grid and MOSS Background Key makes each item a transparent PNG (Save Image); Base + Turbo
  8-steps v2.0, about 6 s a sheet (`tools/RESULTS.md`).
- **Comic Page** and **Manga Page** advanced examples: a six-panel page with a speech balloon per panel from one prompt, four
  pages in a batch, MOSS Text Check passing on the page whose balloons are right, a x2 pass at denoise 0.3 and Storyboard
  Split for the panels; Comic Page on Base + Turbo 8-steps v2.0 (about 1 minute), Manga Page on HaDeS MOSS Sakuga8 (about
  2 minutes); measured in `tools/RESULTS.md`.
- **Storyboard to Video** advanced example: the Storyboard workflow's four frames as keyframes for three MiniMax H3 first /
  last frame clips (ComfyUI core nodes), joined by Concatenate Video into a 15 s film with sound; about 533 s on an RTX 5090
  (`tools/RESULTS.md`). The note names MiniMax H3's license (its open weights exclude the EU, the UK, South Korea and the USA
  unless MiniMax grants a license). `tools/make_examples.py` writes autogrow inputs (Concatenate Video's videos).

## [1.1.0] - 2026-12-15

### Added

- **MOSS Storyboard Split** (1 Generate): cuts a storyboard sheet (one image with a grid of panels) into its panels, as a batch
  of the same size: finds the gutters between panels near the grid's lines and cuts them away (an even cut where none is
  found), with `rows`, `columns`, `mode` (`find gutters` / `even grid`) and `trim`. On 36 MOSS-Image sheets of the pilot it
  found all 72 gutters; a character keeps its face better across the panels of one sheet than across separate images (12 of
  12 sheets, `tools/RESULTS.md`). Tests (`tests/test_moss_storyboard.py`, in CI); checked in the three views.
- **Storyboard** advanced example: one 2 x 2 sheet asked for in the prompt, cut by MOSS Storyboard Split into four frames,
  each scaled to 1280 x 720 and redrawn at denoise 0.3 (exact); Base + Turbo 8-steps v2.0, about 15 s a run.

## [1.0.9] - 2026-12-14

Hotfix, the same day as 1.0.8.

### Fixed

- **Nodes ran again on every run (1.0.7 and 1.0.8):** ComfyUI passes the hidden inputs the Suite added in 1.0.7 (for the Image
  Saver to read the workflow) to `IS_CHANGED` too; the MOSS Loader's and the Metadata Reader's did not take them, so ComfyUI
  logged a warning and treated them as changed: the Loader and everything after it (Prompt Enhancer, KSampler, Image Saver)
  ran again on every Run, even with nothing changed. Now an unchanged workflow comes from the cache, and a node added to a
  workflow that already ran is the only one that runs (the same workflow sent again: 0.01 s instead of 6.4 s;
  an image `as written` 3.7 s instead of 5.1-5.5 s on an RTX 5090, `tools/RESULTS.md`). Regression test.
- **MOSS Prompt Library** stays in the node list when its library folder is deleted while ComfyUI runs (ComfyUI's cached file
  list raised, and the node was missing until a restart). Regression test.

## [1.0.8] - 2026-12-14

### Added

- **MOSS Prompt Library** and **MOSS Prompt Save** (`HaDeS/MOSS/1 Generate`): keep prompts in a library file
  (`models/moss_prompts`, `.json`; a `.txt` with one prompt per line is read too) and load one again by index, by name or at
  random. Save takes the Prompt Enhancer's prompt and info (mode, style, seed kept with it), never adds the same prompt twice
  and writes atomically; Library reads a file again when it changes and lists its names in `info`. The Suite brings a read-only
  sample library (`prompt_library/`). Standard library only. New example `Prompt Library`; tests
  (`tests/test_moss_prompt_library.py`, in CI).

### Changed

- A number input with its own *control after generate* (Prompt Library's `index`) gets the styled AFTER RUN row in the HaDeS
  view, as seeds do; before, its control was drawn as a plain ComfyUI widget above the node's title row.

### Fixed

- The node library lists the Suite's categories in their numbers (1 Generate, 2 Fix and Guide, 3 LoRA, 4 Models, 5 Compare and
  Check, 6 Dev Tools); 1.0.7 showed 1, 4, 3, 2, 5, the order in which each category's first node was registered.
- Face Detailer example's note: target `eyes` / `hands` is now measured (denoise sweep on 12 images, `tools/RESULTS.md`): hands
  at 0.50 (0.65 at most; at 0.80 they broke in 12 of 12), eyes up to 0.65 with a look at the iris colour; the note no longer
  lists hands as not measured.

## [1.0.7] - 2026-12-10

### Added
- **MOSS Face Detailer:** a `target` option (`face`, `eyes`, `hands`; default `face`, last widget, so saved workflows load unchanged). `eyes` redraws only the eyes, which Qwen finds inside each face's crop (91 % of the eyes found there, 46 % on the whole image); `hands` redraws each hand (Qwen boxed 52 of the 54 hands Impact Pack's hand model found, and hands it missed), cropped 0.1 wider than `crop_factor` with an ellipse that reaches the box's corners. Blind sheets on 48 images with hard hands: eyes clearly better, hands more subtly (more detail, the nails) (`tools/RESULTS.md`, 2026-12-10). The Image Saver's A1111 line and the node's info name the target; the status line shows it; small boxes (eyes) are outlined thinner in `boxes`. Tests; the Face Detailer example has the new widget; checked in the three views.

### Changed (polish, 2026-12-10)
- **Large images decode without closing ComfyUI:** ComfyUI plans the flux2-vae decode at 5 to 7 times less memory than it uses (4.3 GiB planned, 28.6 used at 2048 x 2048); past the card the driver spilled into system RAM (2048 x 3072: 56 s, 21 GB of RAM) or stopped with a CUDA error its tiled retry does not catch (2944 x 3840, the 2026-11-30 crash). MOSS KSampler, Draft Preview and Face Detailer now ask for the measured memory, so ComfyUI makes room, and decode in the largest tiles that fit only when the image still does not: 2944 x 3840 finished in 43 s; 2048 x 2048 stays whole. Tiles shift the colour slightly (tools/RESULTS.md), and the KSampler's info says when they were used.
- **MOSS Layout Editor:** two new outputs at the end, `prompt` and `latent`, the Layout Compiler's own for this draft (one image): the editor goes straight into the Prompt Enhancer and the KSampler. Saved workflows keep their links; the Compiler stays for batches and drafts written by hand. An unfinished draft stops the run only when one of the two is wired on.
- **MOSS Image Saver without Suite Telemetry:** with `metadata` not connected, the Saver follows the wires up from `images` and reads the HaDeS nodes that made them: each node with an `info` output keeps its last one in ComfyUI's memory (by node and inputs, so cached nodes count and another workflow's node with the same id does not). On every example with a Saver and Telemetry, both runs on the 8189: the PNG `parameters` text was identical on 16 of 23; the rest are the synthetic Dev example and six two-stage pipelines without `primary_stage_metadata`, where Telemetry takes the first KSampler and the graph the one that made the saved image (tools/RESULTS.md). With several KSamplers the settings are those of the one nearest to the images and its stage, the LoRA hashes those of every stage; with two Prompt Enhancers the prompt is the one on the KSampler's `positive`. Connected, `metadata` works as before. Suite Telemetry is now a diagnostic tool; the Basic Generation example drops it (six nodes, as in the first video). Every node with an `info` output gets two hidden inputs (the workflow and its id); ComfyUI then keys its cache by node, so two identical copies of a node each run.
- **MOSS Turbo LoRA:** `steps` and `cfg` start at 0, **auto**: the settings the LoRA file asks for, read from its metadata (every HaDeS MOSS turbo file; Turbo Faithful also gives shift 9, used when the KSampler's `flow_shift` is 0) or from `N steps` in its name at CFG 1; `info` says where they came from. The old default of 4 steps ran today's 8-step LoRAs at half their steps. A file that names neither stops with a clear message; saved workflows keep their numbers.
- **MOSS Prompt Enhancer:** `mode` starts on `as written` (the prompt as typed), as every example uses; `caption`, `detailed` and `layout` are one click away. Saved workflows keep their mode.
- **Menu:** the nodes are grouped by task under `HaDeS/MOSS`: `1 Generate` (Loader, Latent, Prompt Enhancer, KSampler, Turbo LoRA, Draft Preview, Image Saver), `2 Fix and Guide` (Face Detailer, Control, Depth Map, Layout Editor, Layout Compiler), `3 LoRA` (Multi-LoRA, LoRA Extractor, Merger, Resize, Block Weight), `4 Models` (Block Merger, Multi-Model Merger, Model Saver, Metadata Reader), `5 Compare and Check` (Compare Sampler, Compare Sheet, Image Compare, Text Check, Suite Telemetry, Sampler Metadata); the Dev Tools under `6 Dev Tools`. Saved workflows are not affected.
- **Faded rows:** rows the current choice does not use are drawn faded (still editable), as the KSampler already did with a turbo: MOSS Latent's custom width / height unless `custom` (megapixels when it is), Model Saver's `hms_*` unless HMS, `rounding` unless bfloat16, author / title with metadata off, Control's `colors` / `blur` unless `flat regions`, Multi-Model Merger's `seed` (DARE only), `density`, `scale` and weights per method, Compare Sheet / Sampler's `blind_seed` with blind off.
- **MOSS LoRA Block Weight** is deprecated: `MOSS Multi-LoRA` gives each row the same weight per group of 6 layers. It no longer shows in the node search; saved workflows still load and run.
- **MOSS Model Saver** saves into `models/diffusion_models` (was `output/`), so the MOSS Loader lists the file without moving it; default prefix `MOSS_HaDeS_Merged`. A saved prefix starting with `diffusion_models/` (the old default) saves there too, not in a nested folder.
- **LoRA Extractor, Merger and Resize** keep a subfolder in `export_filename` (`MOSS/my_lora` saves to `models/loras/MOSS/`); it used to be dropped and every file went to the root of `models/loras`. The file still cannot leave `models/loras`.
- **Advanced inputs folded:** the inputs a first image does not need (KSampler `slg` / `denoise_mode`, Face Detailer `crop_size` / `feather` / `max_faces`, Image Saver `hashes` / `write_metadata`, Model Saver `rounding` / author / title, Enhancer `max_tokens`, Compare `blind_seed` / `write_metadata`, LoRA tools `dynamic_energy` / `overwrite_existing`, besides the Loader's and Text Check's) are marked advanced. Nodes 2.0 folds them under its *Show advanced inputs* button, also with the HaDeS widgets (until now their HaDeS rows stayed in view); the classic canvas gets a **▸ SHOW N ADVANCED** row. One per-node state (`showAdvanced`, saved with the workflow) for both views; values are kept and applied while folded.
- **README:** starts with *Your first image* (install, open Basic Generation, the four files and where they go, Run); the nodes are grouped as in the menu; the examples are listed in the order of the video tutorials; the model list and the version summary moved down. **tools/RESULTS.md** opens with an index of its 96 sections by topic.
- **Tooltips:** the 18 longest (up to 799 characters) cut to one or two sentences with the measured figure and its RESULTS section.

### Fixed (outside audit of 38b8f4f, 2026-12-10)
- **MOSS Layout Editor / Layout Compiler:** an invalid draft no longer sizes a latent (a broken 65536 x 65536 draft asked for 8 GiB with nothing wired on); a draft's canvas goes up to 4096 px a side and the Compiler's batch up to 64, the MOSS Latent's own limits. The editor reads the draft as the Compiler does: `null` and duplicate keys are problems it shows, not errors, while only `draft` is wired on.
- **MOSS Image Saver without Telemetry:** two KSamplers equally near the images (a switch or a composite fed by two branches) are no longer resolved by input order: the settings stay the first KSampler's and the note asks for `primary_stage_metadata`. Two identical nodes keep their own info (the node id is part of the key, as in ComfyUI's cache).
- **A / B pair check:** the Face Detailer's `target` is compared (face against eyes or hands is not a fair pair; a pass saved before the option counts as face).
- **MOSS Face Detailer:** with `target` eyes, an eye answer that could not be read is reported apart from "no eyes found"; with a turbo LoRA the faces are sampled at the shift the LoRA file asks for (Turbo Faithful: 9), as in the MOSS KSampler, and the info records the shift used.
- **Large-image decode:** tiles one image of the batch at a time, as the whole decode; the info says when even the smallest tile is above the free memory.
- **MOSS Depth Map** moves its model to the GPU inside its cleanup, and **HMS v1** calibration installs its hooks inside its cleanup, so a failure half way leaves nothing behind.

## [1.0.6] - 2026-12-08

### Added
- **MOSS Face Detailer** (new node): an ADetailer-style face fixer for MOSS-Image. MOSS-Image's own text encoder finds the faces (no YOLO, SAM or other node pack); each face is cropped, sampled again at about 1 MP (default denoise 0.50, 8 steps, CFG 1, optional MOSS Turbo input) and pasted back with a soft edge. Outputs the image, the mask, the faces found drawn as boxes, and `info`. Measured against Impact FaceDetailer on 12 full-body images: its boxes held all 14 faces Impact's YOLO detector found plus two small background faces, ArcFace to the original 0.68 against Impact's 0.71, indistinguishable in a blind review; the face pass needs about the VRAM of generating the image (`tools/RESULTS.md`, "Turbo face detailer"). Suite Telemetry names it. With a turbo connected and on, `steps` and `cfg` are drawn faded and the banner shows the turbo's settings, as in MOSS KSampler.
- **MOSS Image Compare** (new node): two images under one slider (A | B, a zoom on the area that changed, a heat map of what changed; as in rgthree's Image Comparer the slider is at the pointer's x while it is over the image, and A is shown whole anywhere else) and the figures of what changed: identical or not, SSIM, the changed area's box, and for the whole image and inside / outside an optional mask the mean and largest difference, share of pixels changed, PSNR, sharpness B / A and colour shift. Outputs the heat map, a mask of the changed pixels and `info`. SSIM and PSNR checked against scikit-image; the default threshold (8 / 255) measured against a rerun and a VAE round trip (`tools/RESULTS.md`, "MOSS Image Compare"). The Face Detailer example uses it in place of the Preview of the image before the detailer. Suite Telemetry names it.
- **Examples:** `HaDeS MOSS Suite - Face Detailer`, the thirteenth video tutorial's workflow: a turbo image on Base (Turbo 8-steps v2.0, 1152 x 1536, seed 7) and MOSS Face Detailer after it, with a note on what was measured.
- **Examples:** `HaDeS MOSS Suite - Styles`, the twelfth video tutorial's workflow: the Prompt Enhancer's style list on HaDeS MOSS Sakuga8 (`Ukiyo-e woodblock print` on the video's short prompt, seed 1200, 1344 x 1792, 8 steps, CFG 3.5, flow shift 9), with a note on the styles, `random` and short prompts. Run on a clean ComfyUI it gives the video's image pixel for pixel.

### Fixed (outside audit of 1.0.5, 2026-12-08)
- **MOSS Face Detailer:** `denoise 0` returns the image as it is (no VAE round trip or rescaling of the faces); `max_faces` counts the faces redrawn, so a face skipped for its size no longer uses up the limit; a box Qwen repeats is one face, not two passes; an answer that is not a list of boxes is reported (`info`, console) instead of passing as an image with no face; the seed of the next faces wraps inside the seed range (the maximum seed with two faces failed in PyTorch); the `denoise` tooltip tells Impact's sweep apart from this node's own figures.
- **MOSS Image Saver:** a turbo LoRA used only by the Face Detailer is in the A1111 resources and hashes (with the same replaced-file check), and the settings line has a `Face detailer` field (denoise, steps, CFG, faces redrawn, turbo).
- **A / B pair check (`tools/moss_pair_check.py`):** a Face Detailer pass on one side only, or with other settings, is a mismatch, also when the PNG's primary stage is read (`--detailer-test` lists it instead, for a test of the detailer); a plain pass of a current MOSS KSampler now closes in `--strict` (an absent `steps_run` / `schedule_steps` means what the sampler's contract says); a seed unknown on both sides is unverified, not equal.
- **MOSS Text Check:** of equally close readings the one written letter for letter wins (strict mode failed `OPEN` read as `OPEN` and `OPEN!`); each read line goes to one text only (`NEW / YORK` passed both `NEW YORK` and `YORK`).
- **MOSS KSampler / Compare Sampler:** the walk up to the model files visits each node output once (mergers reusing one branch in both inputs made it grow exponentially).
- **MOSS Metadata Reader:** a header whose tensor bytes do not match their dtype and shape, or leave a gap, is reported as invalid, as the safetensors library would refuse it.
- **MOSS Compare Sheet:** the blind key is written atomically, and if it cannot be written the sheet is removed, so no blind sheet is left without its key.
- **CI:** the Face Detailer tests run in CI, and a test fails when a test file is not in CI. The training guard documents its limit: an image changed with the same size and date keeps the dataset's identity.

### Fixed (outside audit of the 1.0.6 fixes and MOSS Image Compare, 2026-12-08)
- **A / B pair check:** every Face Detailer pass of the full chain counts when a PNG's primary stage is read (a second pass after one inside the stage was hidden and the pair passed as fair); a pass that recorded it redrew no face (denoise 0, no face found) is listed instead of being a mismatch, while an entry saved before the Suite recorded `redrawn` still counts as a pass.
- **MOSS Text Check:** among texts read equally well, the one read letter for letter gets its line first (`OPEN!` and `OPEN` asked for, `OPEN` read: `OPEN` passes and `OPEN!` is missing, not the other way round).
- **MOSS Image Saver:** with `primary_stage_metadata`, the A1111 line and the resources include the Face Detailer passes made after that stage; a face pass that redrew no face does not list its turbo as a resource.
- **MOSS Image Compare:** every pair of a batch reaches the viewer (up to 32), with arrows to step through them, and the report says when a shorter batch repeats its last image or a mask batch does not match; the figures compare RGB, and an alpha channel is compared apart (`IDENTICAL in RGB` and an `alpha` line); the mask's cut (above 0.5 is inside) is in the tooltip and the report, and the figures where a soft mask is 0 are given apart; a NaN or infinity in an input is reported with the input and the image; each pair's Laplacians are computed once and the changed box from rows and columns.
- **MOSS Metadata Reader:** bytes after the last tensor are reported, as the safetensors library refuses such a file.

## [1.0.5] - 2026-12-07

### Added
- **MOSS Prompt Enhancer:** a `style` list with 295 styles that MOSS-Image models recognise, plus `off` and `random` (the seed picks one). The style goes in front of the prompt as `<Style>. <prompt>` in every mode; in `caption`, `detailed` and `layout` the model also writes the description in that style. Franchise, studio, game and brand entries have a generic name of our own and are prompted as "In a style inspired by <name>"; the README says the Suite is not affiliated with them. There are no names of artists or other people. Each style was measured on SFT, Base and Sakuga8 (4 subjects each) and kept after a review by eye; see `tools/RESULTS.md`, "Prompt Enhancer style list".

### Fixed (outside audit of 1.0.4, 2026-12-07)
- **Examples:** every example workflow saves the Prompt Enhancer's new `style` widget (`off`). Workflows saved before the style list still load, with `style` off.
- **MOSS KSampler, MOSS Compare Sampler:** a LoRA strength wired from another node no longer stops the KSampler after sampling (the LoRA is counted as applied), and a failure while writing the info report is a console warning, never a lost image.
- **MOSS KSampler:** the `beta` scheduler at high step counts (150 and more at denoise 1) no longer stops the node after sampling; the start sigma and the steps run come from the schedule ComfyUI actually ran (beta merges repeated sigmas: 150 steps run 149).
- **MOSS KSampler, Image Saver:** a model file replaced under the same name while ComfyUI keeps the old one loaded is no longer credited with the new file's hash; the signature is the one the loaded model was first sampled with, so the Saver writes no hash. Two files of one name in different model folders are two sources (a merge), not one.
- **MOSS Text Check:** in strict mode the batch's best image, the count and the mask use the strict criterion, so an image that matches letter for letter is no longer passed over for one that differs in punctuation; a text asked for twice needs two readings.
- **MOSS Control:** strength 0 leaves the conditioning untouched, as the tooltip says: no control adapter is needed and the maps are not encoded (they still show in the preview).
- **MOSS Depth Map:** a flat prediction gives a plain mid-grey map instead of values that are not numbers; a model that returns NaN stops with an error.
- **MOSS Multi-LoRA, LoRA Block Weight, Turbo LoRA, Draft Preview, Depth Map:** a LoRA or depth checkpoint replaced under the same name is read again instead of reusing the cached result.
- **MOSS Multi-LoRA:** two control adapters on one model (each replaces `video_embedder`) stop with an error instead of silently dropping a LoRA fitted to the first.
- **MOSS Multi-LoRA, Suite Telemetry:** few-step LoRAs are recognised at the CFG their metadata names (Turbo Faithful: 8 steps, CFG 2), not only at CFG 1; the banner and Telemetry compare the KSampler with that CFG.
- **MOSS Metadata Reader:** a truncated safetensors file (an interrupted download) is reported as truncated instead of read as valid.
- **MOSS Image Saver:** the A1111 settings line records the denoise schedule (mode, start sigma, steps run) of a partial denoise, and the steps run when fewer than asked.

### Fixed
- **HaDeS widgets:** with HaDeS Anima Suite also installed, a MOSS tooltip (e.g. MOSS Latent's AFTER RUN) stayed on screen after its menu was opened, until the row was clicked again: both suites used one global flag and the MOSS listeners that hide it were never added. Over an open menu no tooltip shows.
- **HaDeS widgets:** a list opens scrolled to the value already chosen, marked (the Prompt Enhancer's style list opened at the top, so a style near the end meant scrolling down again).

## [1.0.4] - 2026-12-05

### Added
- **Photo to Anime** advanced example (`examples/advanced/`): a photograph to an anime drawing in two styles from one photo, an illustration (the Anime2Photo edit LoRA at 0.25 and a second pass) and a manga version (akhaliq's armV5 edit LoRA at 0.75, Japanese TV anime character design), with MOSS Depth Map, two Prompt Enhancers (a description, then the photo as the edit reference), MOSS Control (depth only) and Turbo Faithful v0.1. Measurements in `tools/RESULTS.md`, "Photo to Anime workflow".

### Fixed
- **MOSS Model Saver:** `nearest` bakes LoRAs the way ComfyUI's Dynamic VRAM loading applies them (in the compute dtype at sampling time), so the file renders like the live LoRAs again on a recent ComfyUI: a MossYume bake with two LoRAs went from the same compositions with other details to pixel-identical images on 12 of 12 prompts. Classic loading keeps its path.

### Changed
- **MOSS Turbo LoRA:** `cfg` goes up to 6 (it stopped at 4), for LoRAs made for CFG above 1 such as Turbo Faithful; above 3 is untested.

## [1.0.3] - 2026-12-03

### Added
- **MOSS Draft Preview** (`HaDeS/MOSS Samplers`): a rough, fast preview of the final image at the final's size, seed and prompt, to try prompts and seeds before the full render. For a 25-step final on Base or SFT it applies Turbo Faithful v0.1 inside the node only (4 steps, CFG 2, shift 9: the best of the drafts measured, about 4-6 times faster than the final on an RTX 5090); for a model that already carries a turbo it samples that model at CFG 1. New example `HaDeS MOSS Suite - Draft Preview`. Measurements in `tools/RESULTS.md`, "Draft preview".
- **Anime to Photo** advanced example (`examples/advanced/`, Advanced workflow #7): an anime or cartoon drawing to a live-action photograph with MOSS Depth Map, two Prompt Enhancers (a description, then the drawing as the edit reference), MOSS Control (depth only) and the HaDeS MOSS Edit Anime2Photo SFT v0.1 LoRA (Hugging Face DeVilDoNia/HaDeS-MOSS-Edit). Measurements in `tools/RESULTS.md`, "Anime to Photo workflow". Needs 1.0.3 (the fix below).

### Fixed
- **A LoRA that changes `video_embedder` next to the MOSS control adapter** (e.g. an edit LoRA in the Anime to Photo workflow). The adapter replaces the embedder with a wider one (the latent channels plus the control image's), and ComfyUI could not apply the LoRA's 128-channel embedder part to it: it dropped it with only a console error ("shape '[3072, 384]' is invalid"). Worse, once ComfyUI kept the widened weight in its cache, the next run of MOSS Multi-LoRA stopped with "shapes do not fit this model" (until a restart). MOSS Multi-LoRA and LoRA Block Weight now check the LoRA against the embedder's own 128 channels and apply it to the latent channels of the widened embedder, in either order. Measured on the Anime to Photo workflow: the images change little (`tools/RESULTS.md`).

### Documentation
- README and the HaDeS MOSS Turbo model card list Turbo Faithful v0.1 and Turbo Fast v0.1 (for Base), now also on Hugging Face, with their measurements.
- README lists HaDeS MOSS Edit (Anime2Photo SFT v0.1, Hugging Face DeVilDoNia/HaDeS-MOSS-Edit) with the models made with the suite.

## [1.0.2] - 2026-12-02

### Fixed
- **MOSS Model Saver failed on every int8 ConvRot model** (GitHub issue #1, merged or not): "Only Tensors of floating point and complex dtype can require gradients". When ComfyUI has not baked the weights in VRAM, the core's saving path wraps each int8 piece in a torch Parameter, which torch refuses. The Saver now walks the model itself in that case, with the same lazy casting and patches. Checked in a clean ComfyUI: Base int8 alone to bfloat16, and a Block Merger of Base int8 + HaDeS MOSS v1.0 Turbo int8 to bfloat16 and to int8; the saved weights match the dequantized originals and the 0.5 / 0.5 mix.
- **LoRAs on HMS v1 models were refused** (1.0.0-1.0.1): the LoRA shape check added in 1.0.0 compared the LoRA with the packed storage of HMS v1's 4 / 6-bit weights (e.g. 9216 x 2304 for a 9216 x 3072 qkv), so every LoRA on an HMS model, the Turbo of the Low VRAM example included, stopped with "shapes do not fit this model". It now uses the quantized layer's in / out features; a real mismatch is still an error. Checked with MOSS-Image Base HMS v1 + Turbo 8-steps v1.0 in a clean ComfyUI.
- **MOSS Image Saver: `%date:...%` in `filename_prefix`** (reported on YouTube). ComfyUI's frontend expands `%date:...%` only for its own save nodes, so in the Saver it stayed literal and the `:` broke the file name. The Saver now expands it itself with the same tokens (`yyyy` `yy` `MM` `M` `dd` `d` `hh` `h` `mm` `m` `ss` `s`; `HH` / `H` also mean hours), e.g. `MOSS/%model%_%date:yyyy-MM-dd_hh-mm-ss%`.

## [1.0.1] - 2026-11-28

1.0.0 was flagged on the Comfy Registry, as 0.9.9 was; the Registry gives no reason. The only code in both that 0.9.8 (approved) did not have is MOSS Depth Map's loading: a pickle `.pth` read with `torch.load`, a search in another node pack's folder and an environment variable. 1.0.1 removes all three; the rest is 1.0.0.

### Changed
- **MOSS Depth Map reads only a safetensors file from `models/depth_anything`**: `model.safetensors` of Hugging Face `depth-anything/Depth-Anything-V2-Large-hf` (1.34 GB), saved as `depth_anything_v2_vitl_hf.safetensors` (the Base-hf and Small-hf files work too; the size is read from the weights). No `torch.load`, no pickle, nothing read from `comfyui_controlnet_aux`'s folder, no environment variable; the `.pth` is no longer read. The map is identical to 1.0.0's (square, portrait and panorama, transformers 4.57 and 5.24.1; `tools/RESULTS.md`). The Fixed Pose example names the new file and carries its download link.

## [1.0.0] - 2026-11-28

### Added
- **MOSS Text Check `strict`** (advanced, off by default): `passed` then also needs case and punctuation to match, for a check used as a typography acceptance (audit 0.9.9 M8).

### Changed
- **MOSS Depth Map no longer uses another node pack's code.** The 0.9.9 node added `comfyui_controlnet_aux`'s folder to `sys.path` and replaced its attention at run time, the likely reason the 0.9.9 package was flagged on the Registry. It now runs Depth Anything V2 on `transformers` (installed with ComfyUI) with the original weights, read from `models/depth_anything` or from where `comfyui_controlnet_aux` keeps them (`torch.load` with `weights_only`); `comfyui_controlnet_aux` is no longer needed. The map is 0.004 / 255 from the clean map on the fisherman; the Fixed Pose knight keeps its pose (0.991) with small changes in detail (`tools/RESULTS.md`).

### Fixed
Audit 0.9.9, 19 findings, all checked and fixed, each with a regression test (`tools/RESULTS.md`):
- **A LoRA whose factors do not fit the model is an error** (A1). Multi-LoRA, LoRA Block Weight and the KSampler's turbo input counted such a LoRA as applied while ComfyUI kept the weight unchanged with only a console error. Every factor is now checked against its weight (or the q / k / v slice of a fused `qkv`); a control adapter may widen `video_embedder`. The published LoRAs pass.
- **The PNG never credits a replaced model file** (A2). Two signatures of the same file that disagree (the Loader read one, the KSampler saw another) now leave the hash out with a note, whatever the order of the metadata; the MOSS Loader loads again when one of its files is replaced under the same name.
- **PCM and DMD seal `--steps`** (A3): resuming a run with other steps (other phases / another sigma schedule) stops; more updates are still allowed. An older `run_identity.json` gets the option added with a note.
- **PCM checks its data** (A4): an untagged regression cache is used only when the data run's own report shows the same draw; every pair's prompt must have an embedding before training; the pairs used are written to `data_manifest.json` and a resume must read the same ones.
- **KSampler stops when MOSS Control has no adapter** (M1): the control map was dropped in silence by a model with a 128-channel `video_embedder`.
- **Telemetry checks a few-step LoRA only against the KSampler that sampled with it** (M2): each KSampler and Compare Sampler branch records the LoRAs its model carries; a two-stage workflow no longer gets a false warning.
- **MOSS Depth Map** (M3-M5): the attention is fixed on the node's own model only (the pack's class is untouched), with a single-scale attention that uses about half the VRAM on a panorama; a weights file replaced under the same name is loaded again; the file checked is the one loaded; the `resolution` tooltip says the inference runs at 518 px on the short side.
- **Mergers and the Extractor refuse a model missing a weight** (M6) instead of skipping it, and the Block Merger compares weights after the fp16-fixed rescale, so an equal raw weight is still rescaled.
- **Layout Editor: one queue hook for every editor** (M7); two DRAFT LAYOUT runs each get their own request, and a request that never reaches the queue stops waiting after 15 s.
- **Text Check keeps a sign that reads `NONE` or `TEXT: ...`** (M8) when that is the text asked for.
- **Image Saver hashes nothing and validates nothing when it writes no metadata** (M9).
- **PCM: a non-finite gradient skips only the optimizer step** (M10); the last update still saves the checkpoint and the LoRA, the report counts optimizer steps and skipped steps, and 20 in a row stop the run with the checkpoint saved.
- **Compare Sheet, blind:** its own footer shows only the prompt, and `write_metadata` off writes no Suite chunk (B1).
- **Multi-LoRA's few-step badge** is read again after a minute, and after 10 s when the first read failed (B2).
- **Metadata Reader** reports a corrupt tensor entry as an invalid file (B3).
- README's Control example points to MOSS Depth Map (B4); KSampler no longer rebuilds a core schedule of more than 4096 steps just to report the start sigma (B5).
- Telemetry's int8 note gives the measured numbers of 2026-11-27.

## [0.9.9] - 2026-11-28

### Added
- **MOSS Depth Map:** a depth map for MOSS Control with Depth Anything V2, made with the attention scaled once. `comfyui_controlnet_aux` 1.1.6's own node scales DINOv2's attention twice and gives a blur with no outline on our install, so the control followed only the rough layout. The node uses that pack's model and weights, fixes the attention for its own call only (the pack is restored afterwards, also on an error) and downloads nothing: without the pack or the weights it says what to install. On the fisherman at 1024 its map is identical to the clean map (0 / 255), 2.8 s the first run and 0.6 s after on an RTX 5090 (`tools/RESULTS.md`). Tests with a stand-in for the pack; checked in the three views.

### Changed
- **Fixed Pose** example: the map is made in the workflow (Load Image with your photo → MOSS Depth Map) instead of loading a ready `depth_map.png`; the knight at seed 1013 is identical to the measured render.

## [0.9.8] - 2026-11-26

### Added
- **Advanced example workflows** in `examples/advanced/`, starting with **Production Poster**: a poster with three texts on HaDeS MOSS v1.0 Turbo from the Layout Editor's boxes to a checked 2048 x 3072 PNG: four seeds from the Layout Compiler's batch, MOSS Text Check passes on the candidate with the most texts exact (`best_image`), RealESRGAN x2 and a MOSS pass at denoise 0.25, a second Text Check on the final image, Suite Telemetry and the Image Saver. Measured on three seeds (`tools/RESULTS.md`); the package check covers the new folder.
- **Merge Lab** (`examples/advanced/`): SFT and Base mixed two ways (the sixth video's test recipe in the Block Merger, SLERP in the Multi-Model Merger), judged blind against both parents on one Compare Sampler sheet (the key in a file apart, Telemetry kept off the sheet), and a muted HMS v1 Model Saver to keep the winner with its recipe, plus the Metadata Reader. Measured: the blind sheet, the HMS v1 of the test recipe and that file against the live merge (`tools/RESULTS.md`).
- **Two Stages, Two Models** (`examples/advanced/`): Base + Turbo 8-steps v1.0 makes the picture, SFT + Turbo 8-steps v0.7 redraws its latent at denoise 0.3 (`denoise_mode` exact), with Telemetry and the Image Saver. The denoise comes from a sweep (0.3-0.7, two neutral prompts x 16 seeds) scored with ArcFace identity against Base's image and by eye; the people stay Base's (`tools/RESULTS.md`).
- **LoRA Surgery** (`examples/advanced/`): Bulle d'Encre's extracted LoRA (style and half a turbo) with the turbo taken out by a negative weight in the LoRA Merger, then the style alone with the full Turbo 8-steps v1.0 at 8 steps, and (muted) both in one file and a rank-32 copy. The weight, -0.30 rather than the recipe's -0.5, comes from the LoRA weights (the extracted LoRA carries about two thirds of the half turbo); -0.5 gave dark images at 15 steps (`tools/RESULTS.md`).
- **Fixed Pose** (`examples/advanced/`): one depth map, any character in that pose. Base + the color / depth control adapter + Turbo 8-steps v1.0 at 8 steps, then the same latent redrawn without the adapter or control at denoise 0.3 (exact), which brings back the detail the adapter softens, then x2. Measured on three characters x 4 seeds with Depth Anything V2 of each result against the map: pose correlation 0.62 without control, 0.977 with it, 0.976 after the redraw and after the x2; 18.2 s for the whole workflow (`tools/RESULTS.md`).
- **Low VRAM** (`examples/advanced/`): the smallest published files, Base in HMS v1 (3.96 GB) and the w4a8 text encoder (7.3 GB), with Turbo 8-steps v1.0: 11.6 GB of files against 20.3 GB. Measured against Base bf16 + int8 with a new prompt each image: 2.4 s against 3.6 s and 10.8 against 19.5 GB peak VRAM on the whole card; with ComfyUI limited to about 8 GB (an emulation), 2.7 s against 4.5 s and 5.2 against 8.3 GB of ComfyUI's RAM; images 0.52 of a seed from the full files, the harbor sign right in 7 of 8 texts (`tools/RESULTS.md`).

### Fixed
- **Compare Sampler and Compare Sheet name how a merge was made.** A Block Merger and a Multi-Model Merger of the same two models were both labelled `merge: a + b`, on the sheet and in a blind key (found while building the Merge Lab). The label now says the Multi-Model Merger's method or the layers the Block Merger takes from model2, e.g. `merge (SLERP): sft + base` and `merge (blocks 18-35 x0.5): sft + base` (up to three runs of layers, otherwise `blocks custom`); a model name that is not a file keeps its dots instead of being cut as a file extension. Regression test.

### Changed
- The Control (color, depth) example's note says to look at the depth map before using it: Depth Anything V2 from `comfyui_controlnet_aux` 1.1.6 as installed here gave a blurred map with no silhouette (`tools/RESULTS.md`, Fixed pose).
- **MOSS Text Check reads a whole batch.** It read only the first image, so a batch of seeds could not keep the one with the text right (found while building the advanced poster workflow). Every image is now read; a new `best_image` output gives the one with the most texts exact (ties: the closest reading, then the first), and `report`, `passed` and `failed_mask` describe that image. With a batch the report starts with a line per image saying which texts were not exact, and `info` carries `best_image` and the per-image results. One image works as before; the new output is the last one, so saved workflows keep their links. About 0.5 s per image with one text and 0.9 s with two on an RTX 5090 (`tools/RESULTS.md`).

## [0.9.7] - 2026-11-25

### Fixed
The 16 findings of the 0.9.6 audit (`docs/AUDIT_0.9.6.md`), each with a regression test:
- **F04 Quantization named right.** The Metadata Reader reads each tensor's own `comfy_quant` descriptor (an HMS file was called "int8 ConvRot"; now "HMS v1: W6A8 96 + W4A8 72 weights", unknown formats said as such); the MOSS Loader tells W6A8 from W4A8 by the packed width (it said "int8").
- **F14 Units and wording.** The Model Saver gives sizes in decimal GB, as the docs (an HMS file showed 3.68 "GB" for 3.96 GB); the Image Saver's note on a stage without a model no longer blames a missing MOSS Loader when a core loader could be traced.
- **F12 A LoRA at 0 is not a resource.** With every group of a Multi-LoRA row or a LoRA Block Weight at 0 nothing is patched, and the LoRA is no longer counted, listed in the image metadata and hashes, labelled on a Compare Sheet, or taken for a turbo by Telemetry. Weight counts are now the weights applied.
- **F02 Compare Sampler branches name their model.** A model from Load Diffusion Model was named on the sheet but not in the branches Telemetry reads; each branch's KSampler entry now carries its `model_files`.
- **F06 Publishing controls.** New `write_metadata` switch on MOSS Image Saver, Compare Sheet and Compare Sampler (on by default, as before): off writes no A1111 parameters and no Suite metadata, apart from `embed_workflow`. A saved blind sheet now carries no names, no key and no workflow (whose blind seed rebuilds the order); they go to a separate `<sheet>_key.json` and to the info output.
- **F05 Image A sets the height.** In blind mode the shuffle decided which image fixed the sheet's height; A now does, whatever the order; a very thin panel keeps at least 1 px.
- **F07 Irregular layout answers.** The Prompt Enhancer normalises a layout answer to the compiler's contract (numeric captions as text, unknown canvas and non-list meta / palette left out with a note, non-finite or boolean coordinates sent to `dropped`), so what it writes always compiles.
- **F10 Telemetry diagnostics.** Malformed Compare Sampler branches are reported instead of raising; with nothing readable connected the report says "No data checked" instead of "No findings".
- **F03 PNG saves never overwrite.** Image Saver and Compare Sheet reserve each file name exclusively and write through a temporary file, as the Model Saver does: two ComfyUIs sharing an output folder get two files, and an interrupted save leaves no partial PNG.
- **F08 Hashes of the file that was used.** Loader, KSampler, Multi-LoRA and LoRA Block Weight record each file's size and modification time when they use it; the Image Saver writes no hash for a file replaced on disk since then, and says so.
- **F11 HMS checks before calibrating.** The Model Saver checks a MOSS-Image model, the MOSS-Image text encoder, a CUDA device, comfy-kitchen's W4A8 / W6A8 functions, the four fused projections in every layer and their widths before a minute of sampling; the README states that scope and where the speed and VRAM were measured.
- **F01 / F09 Trainers (repository tools).** `tools/moss_train_guard.py`: the output folder is locked exclusively; each run is sealed (`run_identity.json`: every argument that changes the result, and the identity of model, encoder, VAE, prompts and datasets) and a launch with another recipe on the same folder stops before loading its checkpoint or caches; operational arguments (total updates, intervals) may change. DMD regression targets are keyed by their prompt too (older `reg_pairs.pt` caches are regenerated); caches are written atomically.
- **F13 Links.** README links to files the Registry package leaves out point to the repository; the Turbo card's two images missing from the checkout point to Hugging Face; the package check fails on a relative link to a missing file.
- **F15 Tests stay in their folder.** The test suite's previews go to its own temporary folder, never the host ComfyUI's.
- **Node size in the standard-widgets view.** Reloading a workflow in the standard-widgets view shrank every Suite node to its minimum, losing the size it was given (found while checking `write_metadata`, not part of the audit). Nodes now record the view they were saved in and keep a larger saved size; a node saved in the taller HaDeS style still shrinks to fit the standard widgets.
- **F16 Pair check verdicts.** `tools/moss_pair_check.py` tells "fair pair" (everything compared) from "fair on what was recorded" and "NOT ENOUGH EVIDENCE" (a required field not compared, exit 2); `--strict`; it reads two branches of a Compare Sheet PNG (`sheet.png:A sheet.png:B`).

### Added
- **Img2Img example**, for the tenth video tutorial: `Load Image` → `VAE Encode` → `MOSS KSampler` (Base + Turbo 8-steps v1.0, 8 steps, CFG 1) with `denoise_mode: exact` at `denoise 0.9` (`start_sigma 0.978`), `Suite Telemetry` and `MOSS Image Saver`. Measured on the tutorial fisherman (`tools/RESULTS.md`, "Img2Img: `denoise_mode` `core` vs `exact` on the tutorial fisherman"): `core` at `0.9` starts at `1.0000` (pure noise, MAE 78.3–87.0) and replaces the composition, whereas `exact` starts at `0.9783` (MAE 59.3–72.1, 3.18 s) and keeps the centered subject.
- **HMS v1 Converter example**, for the eleventh video tutorial: `MOSS Loader` → `MOSS Model Saver` (`HMS v1 (W4A8 / W6A8, calibrated)` with `clip` and `recipe` wired) and `PreviewAny`. Live comparison measured on RTX 5090 (`tools/RESULTS.md`, "HMS v1 vs BF16 live comparison on Base"): 25 steps `er_sde / simple`, `BF16` 13.83 s vs `HMS v1` 6.23 s (2.22× faster), fisherman MAE 8–9 / 255, `"HARBOR COFFEE"` / `"OPEN DAILY"` spelled right in both.

### Changed
- **Control (color, depth) example**, rebuilt for the ninth video tutorial (Control, color / depth): MOSS-Image Base + `moss-color-depth-control` + Turbo 8-steps v1.0 (8 steps, CFG 1, `euler / simple`), `MOSS Control` with `maps` preview, and full `Suite Telemetry` (including `MOSS Latent`), keeping only core + Suite nodes so it loads without third-party packs (the note explains swapping Load Image for Depth Anything V2). Measured on RTX 5090 (`tools/RESULTS.md`, "MOSS Control (color / depth) on Base, SFT and Turbo"): Base 14.14 s / SFT 14.21 s at 25 steps; Base + Turbo v1.0 3.29 s (4.3× faster) and SFT + Turbo 8-steps SFT v1.0 3.26 s (4.4× faster); `off (depth only)` vs `flat regions` vs `as given` documented.

## [0.9.6] - 2026-11-24

### Fixed
- **Nodes 2.0: a link dropped on a styled (HaDeS) field connects.** In the Vue node view a link dragged onto a styled row (for example the Prompt Enhancer's `width`) went nowhere; only the standard widgets took it. Each styled row now carries its hidden backing input, as the classic canvas already did. Checked by dragging in the classic canvas (HaDeS and standard widgets) and in Nodes 2.0 (both).
- **Caption mode keeps the canvas size.** With `caption` / `detailed` / `as written`, the Prompt Enhancer's `width` / `height` (typed or linked, e.g. from MOSS Latent) did not reach the Layout Compiler, whose latent stayed 1024x1024. The caption draft now carries `width` / `height`; the Compiler uses them, and the Layout Editor's NEW LAYOUT FROM THIS CAPTION starts on that canvas. A caption draft without a size (older Suites, written by hand) still gives 1024x1024. Measured: MOSS Latent 16:9 at 1 MP linked into the Enhancer gives a 1360x768 latent in caption mode (was 1024x1024) and in layout mode (unchanged).

## [0.9.5] - 2026-11-23

### Added
- **Model Saver: HMS v1 precision.** Saves any MOSS-Image model (merges included) in HMS v1 with the lab's recipe (C1 + GPTQ calibrated on the model itself with the seven fixed prompts; needs the `clip` input). Bit-identical to the lab's SFT HMS v1 file (942/942 tensors); in a real ComfyUI on an RTX 5090, 8-10 minutes per model; MOSS-Image Base in HMS L1@64 4.12 % from BF16, text exact 109/110 (BF16 107/110); a merge lands slightly darker than its BF16 save (`tools/RESULTS.md`, "Model Saver: HMS v1 precision"). Base and SFT in HMS v1 on Hugging Face: [DeVilDoNia/MOSS-Image-HMS](https://huggingface.co/DeVilDoNia/MOSS-Image-HMS).
- **HMS v1 quantization recipe (tools, not in the Registry package):** MOSS-Image Base and HaDeS MOSS v1.0 Turbo in about 3.96 GB with the stock `UNETLoader` and ComfyUI's native W4A8 / W6A8 kernels: attention and the FFN of blocks 30-41 in W6A8, the other FFN in W4A8, GPTQ-calibrated on scenes and quoted text. Measured against BF16 (`tools/RESULTS.md`, "HMS v1: decision"): Base L1@64 4.13 % (W6A8 4.05 %), text 139/143 (BF16 140/143); Turbo text 108/110 (= BF16); about 2x faster and 11.6 GB peak VRAM instead of 17.8 GB; judged practically equal to BF16 in a blind review. Tools: `moss_native_mix_convert.py`, `moss_codec_capture.py`, `moss_hms_calibrate.py`, `moss_hms_gptq.py`, `moss_hms_assemble.py`, with the evaluation helpers and the research tools of the experiment (native baselines, rejected codecs).

## [0.9.4] - 2026-11-22

### Fixed
- **Model Block Merger and Multi-Model Merger, a saved merge's recipe left out a model loaded with Load Diffusion Model** (or another core loader): only a model from the MOSS Loader was named, so SFT merged with Base from Load Diffusion Model was saved with a recipe naming SFT alone and the Metadata Reader showed only SFT. A merger now follows the cable of an input that carries no Suite recipe up the workflow to its file, as the MOSS KSampler does since 0.9.3, and records it like a MOSS Loader's model. Checked in a clean ComfyUI: the test recipe saved by the Model Saver and read back names `mossImage_sft_bf16` and `mossImage_base_bf16`.
- **MOSS Compare Sampler and Compare Sheet labelled a model from Load Diffusion Model as "unknown model"** (or by its slot letter): the Compare Sampler now follows a model's cable up the workflow to its file (through LoRA nodes and mergers) when the model carries no Suite recipe, and the Compare Sheet takes the model from the KSampler's traced model files when the branch has no MOSS Loader. Checked in a clean ComfyUI: SFT, Base, a merge and Bulle d'Encre read `mossImage_sft_bf16`, `mossImage_base_bf16`, `merge: ...` and `HaDeS_MOSS_preview_beta`; a Compare Sheet of two Base seeds `mossImage_base_bf16 · seed 1013` / `· seed 1014`.

### Changed
- **Layout from a Sentence example**, rebuilt for the eighth video tutorial: the fisherman poster on HaDeS MOSS v1.0 Turbo (was a night street on SFT), the title "NORTH SEA" and the signature "HaDeS" in quotes, enhancer seed 2, image seed 1013, 8 steps, CFG 1, with MOSS Text Check's report on a text preview and HaDeS MOSS v1.0 Turbo's download link. Run in a clean ComfyUI with the measured draft: pixel-identical to the video. Measured (`tools/RESULTS.md`, "Layout and Text Check on a poster"): over 6 enhancer seeds the title, the fisherman and the signature in their region 6 / 6, the sun its own box 3 / 6; over 8 image seeds title, sun and signature in their boxes 8 / 8 and both texts `exact` 8 / 8; the sun moved to the horizon followed its box 8 / 8; Text Check 0.7-1.0 s.
- **Compare Models example**, rebuilt for the seventh video tutorial: SFT, Base, the sixth video's test recipe and Bulle d'Encre on one Compare Sampler sheet (the fisherman, seed 1013), a muted group with Bulle d'Encre's extracted LoRA at four strengths through four Multi-LoRAs, and a muted Compare Sheet with two seeds. Run in a clean ComfyUI: the sheet matches the video's (max pixel difference 1). Measured (`tools/RESULTS.md`, "Compare models and LoRAs"): each column is the MOSS KSampler's image; the sheet takes the same time and memory as four KSamplers; the LoRA's distance to Bulle d'Encre off 0.86, x0.5 0.74, x0.8 0.59, x1.0 0.26.
- **Merge, Save and Telemetry example**, rebuilt for the sixth video tutorial: a test recipe made for the video, not a recommendation (SFT with half of Base in layers 18-35), on the first video's fisherman (seed 1013), with the Model Saver taking its recipe from the merger's info, a Metadata Reader and a SLERP Multi-Model Merger (muted), and a note with the measurements. Run in a clean ComfyUI: the image is pixel-identical to the video's. Measured (`tools/RESULTS.md`, "Merge, save and telemetry: a test recipe"): the recipe lands between SFT and Base in the same render time; East Asian faces on two neutral prompts, SFT 10 / 16 and 16 / 16, the recipe ~3 / 16 and ~13-14 / 16, Base ~1-2 / 16 and ~6 / 16; the bf16 file (10.16 GB) renders the live merge's image, int8 ConvRot (5.41 GB) faster with small changes; SLERP 0.5 about the Block Merger at 0.5.

### Added
- **`tools/moss_video.py layout_text`:** the eighth tutorial (a poster laid out from a sentence, a box moved, the text read back).
- **`tools/moss_video.py compare`:** the seventh tutorial (four models on one sheet, a LoRA at four strengths, blind mode, the Compare Sheet).
- **`tools/moss_video.py merge_save`:** the sixth tutorial (the Block Merger, the bias counts, Telemetry, the Model Saver in bf16 and int8, the files loaded back, the Metadata Reader, the Multi-Model Merger).

## [0.9.3] - 2026-11-21

### Fixed
- **MOSS Image Saver, the Model field named the wrong model** when the KSampler's model did not come from the first MOSS Loader (a Loader kept only for its text encoder and VAE, a model merged in the workflow, a second stage): the field and its hash came from the first Loader in Telemetry. The MOSS KSampler now follows its `model` cable up the workflow, through LoRA nodes and mergers, to the loaders that read a file (MOSS Loader, Load Diffusion Model, Load Checkpoint) and records them in its `info`; the Saver names that file with its hash, or `Model: merge: a + b` with no model hash for a merge made in the workflow, and `%model%` follows. Older KSampler infos fall back to the first Loader. Checked in a clean ComfyUI: the LoRA Toolkit example now writes `Model: merge: mossImage_sft_bf16 + mossImage_base_bf16`, Basic Generation and Turbo 8 steps + Upscale x2 still `Model: mossImage_base_bf16` with its hash. Telemetry's report shows it as `model=a + b`.
- **MOSS Image Saver, a LoRA used in two stages was listed twice** in `Lora hashes` (the turbo on the generation and on the upscale pass); each file is listed once.

### Changed
- **LoRA Toolkit example**, rebuilt for the fourth video tutorial around Bulle d'Encre (was a placeholder LoRA and finetune): Metadata Reader on Bulle d'Encre, its base rebuilt with the Block Merger, the Extractor at rank 64, the Multi-LoRA with the extracted LoRA and a Turbo 8-steps v1.0 row at 0.5, the Merger and the Resize, with Bulle d'Encre's download link and a note giving the steps in order. Run in a clean ComfyUI as it opens and with the Multi-LoRA on: both images are pixel-identical to the measured ones. Measured (`tools/RESULTS.md`, "The LoRA toolkit on Bulle d'Encre"): rank 64 (252 MB, 97.0 %) brings Bulle d'Encre back at 0.19 of a seed-to-seed distance (rank 32 0.33, rank 128 0.22); with the Turbo row at 0.5, 8 steps / CFG 1 keep the scene and look in 2.2 s against 8.0 s; layers 24-29 and 30-35 each carry about three quarters of the change; the merged file is A + 0.5 B within 0.24 % per layer; rank 32 resize (126 MB) stays within the noise, dynamic 0.90 (40 MB) drifts.
- **Prompt Enhancer example**, rebuilt for the third video tutorial: MOSS-Image Base with Turbo 8-steps v1.0 (was SFT at 25 steps with a bookshop idea), the first video's fisherman in `detailed` mode with "a photograph of", its own enhancer seed, Suite Telemetry reading the turbo too, and a note with every mode's measurements. Run in a clean ComfyUI: the image is pixel-identical to the video's. Measured (`tools/RESULTS.md`, "Every mode on one short idea"): caption 56-118 words, detailed 168-238; with no medium in the idea detailed chose an oil painting in 8 / 9 seeds, and "a photograph of" gave 6 / 6 photographs; the negative `hat` made the enhancer write "no hat" and 0 / 6 images had one (5 / 6 without it); an answer takes 1.6-2.5 s. The note also explains corrections: the detailed prompt pasted back as the idea with "Corrections: ..." at the end (measured: a hat and a cat 6 / 6 with the rest of the scene kept; "a young man" kept "white beard" in 5 / 6 texts and about 3 / 6 images looked younger, naming the beard too gave 6 / 6; a Spanish note applied in 6 / 6 texts, written in English).
- **Turbo 8 steps + Upscale x2 example**, rebuilt for the second video tutorial: MOSS-Image Base with Turbo 8-steps v1.0 (was SFT with v0.7) on the first video's fisherman (seed 1013); the MOSS pass is on, all three images go through the MOSS Image Saver with Suite Telemetry's metadata, and Telemetry reads both samplers and the turbo. Run in a clean ComfyUI: the 1024, x2 and x2 + MOSS pass images are pixel-identical to the video's. Measured on Base + v1.0 (`tools/RESULTS.md`): 2.9 s at 1024, 1.1 s for RealESRGAN x2, 10.7-11.1 s for the pass at 2048 (denoise 0.25); by eye on 100 % crops the pass adds skin pores, beard hairs and sharper net threads, and 0.40 redraws more.

### Added
- **Metadata example** (fifth video tutorial): the Turbo 8 steps + Upscale x2 workflow with a Generate stage and a Refine stage Telemetry on the Savers' `primary_stage_metadata`. Run in a clean ComfyUI: the 1024 and x2 PNGs carry the generation's settings, the refined PNG `Size: 2048x2048, Denoising strength: 0.25`, each with no note and with `hades_moss` and `hades_moss_primary_stage`. Measured (`tools/RESULTS.md`, "What the MOSS Image Saver writes"): the first save with hashes 5.7 s for the 10 GB model, the next 0.06 s; what `hashes` off and `embed_workflow` off leave in the PNG.
- **`tools/moss_video.py metadata`:** the fifth tutorial (the PNG's text read back on camera and lit field by field, the PNG dropped back into ComfyUI, two stages, a merge, privacy). The overlay's `show()` no longer loses its layer to a `hide()` issued just before.
- **`tools/moss_video.py lora_toolkit`:** the fourth tutorial (the whole toolkit from an empty canvas, the 100 s extraction fast-forwarded; the 3 images on camera are pixel-identical to the measured ones). Recording now turns the node search's preview off and sets a new node's values the moment it is created, so no default file name from the user's folders is drawn.
- **`tools/moss_video.py prompt_enhancer`:** the third tutorial (every Prompt Enhancer mode on the fisherman: as written, caption, detailed, random prompts, the negative, tags an image as input and corrections after the image; the 11 images on camera are pixel-identical to the measured ones). The recording ComfyUI gets its own `--input-directory` (`comfy_input`), so no file of the user's input folder can appear in a Load Image list.
- **`tools/moss_video.py upscale_telemetry`:** the second tutorial (the first video's workflow rebuilt with the mechanical parts fast-forwarded, Suite Telemetry and its report, RealESRGAN x2 and the MOSS pass, with 100 % crops and the times from ComfyUI's history). `--captions none` records without burned captions and writes only the EN / ES .srt files.

## [0.9.2] - 2026-11-20

### Added
- **Basic Generation example:** the six nodes of the first video tutorial (Base at 25 steps, then Turbo 8-steps v1.0 at 8 in the `turbo` input), with a note; made by `tools/make_examples.py` with the official file names and download links. Suite Telemetry feeds the Image Saver's `metadata`, so the PNG carries the prompt, settings and model / LoRA hashes as A1111 parameters (the graph built in the video leaves `metadata` empty and its PNG has none). Run in a clean ComfyUI: the 8-step image is pixel-identical to the video's, and with the turbo node switched off the KSampler's own 25 steps run.
- **`tools/moss_video.py basic_generation`:** builds that workflow on an empty canvas (node search by double-click, a click drops the new node, wires dragged slot to slot, list widgets set by code so no file list opens), runs it at 25 and 8 steps and shows both images and 100 % crops with the times ComfyUI's history recorded (13.4 s and 3.2 s on an RTX 5090). `--resolution 1440p` records a 2560 x 1440 page (Chrome's screencast ignores the device scale), with the cursor, overlays and captions scaled to match; `--until N` stops a test take after line N.

### Fixed
- **The red frame of a missing model stays after picking the right file in a Suite widget:** the Suite's widgets set the value and called its callback but not `node.onWidgetChanged`, the hook from which the ComfyUI frontend clears a node's errors, so the frame stayed until a reload (running the workflow did not clear it either). `setWidgetValue` now calls it as LiteGraph does for its own widgets. Checked in a clean ComfyUI with the Basic Generation example (official file names, local files named differently): the Loader's frame (3171 red pixels) is gone after the pick, while a value set without the hook keeps its frame; a widget test covers the call.

## [0.9.1] - 2026-11-20

### Added
- **CI: the published package checked as a user gets it** (suggested by audit 0.8.1): `comfy node pack` builds the zip, `tests/check_package.py` checks its files and loads it in a clean ComfyUI (no git checkout), which must register exactly the distributed nodes, serve their frontend, log no import failure and know every example's nodes and widget counts. Run locally on the 0.9.0 tree, with a stand-in for comfy node pack (git-tracked files minus .comfyignore) and a clean CPU ComfyUI 0.43.0: 37 files, 23 nodes, 4 frontend files, 10 examples, all checks passed.

### Fixed
- **MOSS Compare Sheet / Compare Sampler memory** (audit 0.8.1 #9): the sheets of a batch are built, saved and copied into the output one at a time. Measured with 4 panels, batch 4 at 1344 x 1792: the peak RAM added falls from 1 112 MB to 555 MB, of which 475 MB is the `IMAGE` output itself; the output and the saved PNGs are bit-identical (`tools/RESULTS.md`).
- **MOSS Layout Editor, an unfinished box:** a box without its caption (drawn on the canvas, outlined in red) stopped the editor itself, so not even DRAFT LAYOUT could bring a new draft to replace it. The editor now runs, says in `info` what is missing and still offers `draft_in`; the Layout Compiler refuses to generate from it, and its message names the box: *box 5 in the Layout Editor: select it and write its caption, or delete it*.
- **MOSS Layout Editor, picking a box:** a click takes the smallest box under the pointer (the topmost of equal sizes). A box covering the whole canvas, drawn on top, made the boxes inside it impossible to select, move or resize; it is now picked where no other box is.
- **MOSS Text Check with a caption prompt:** a caption draft (the Prompt Enhancer in `caption` / `detailed` mode) on `layout` stopped the workflow with *nothing to check*. Its texts in quotes (`a sign that reads "OPEN"`) are now the texts looked for; with no text asked for at all, the node says so, `passed` is true and the workflow goes on.

## [0.9.0] - 2026-11-19

### Added
- **MOSS Layout Editor: `DRAFT LAYOUT` and `GENERATE` buttons** under the canvas. `DRAFT LAYOUT` (shown when `draft_in` is connected) runs only the nodes the editor needs, e.g. the Prompt Enhancer in `layout` mode, without the sampler, and the boxes it writes replace the canvas at once; move, resize or delete them, then `GENERATE` runs the whole workflow with them (the same as Run). Any other run still only offers `draft_in` with `IMPORT`. The editor is now an output node, which ComfyUI needs for that partial run (the same as Run selected).
- **Example workflows:** `Layout from a Sentence` (Prompt Enhancer layout → DRAFT LAYOUT → Layout Editor → GENERATE → Text Check) and `Compare Models` (Compare Sampler, with a muted Compare Sheet group). Sampler Metadata is in the Turbo example and LoRA Block Weight (muted) and Metadata Reader in the LoRA Toolkit, so every node of the pack is in an example.

### Changed
- **Behaviour an existing workflow may notice:** MOSS Compare Sampler's `images` output now carries every image of every batch (it gave one per model); MOSS Text Check no longer passes an empty read (a workflow that relied on `passed` can now stop there, rightly); a Compare Sheet footer leaves out what not every panel carries; MOSS Model Saver `nearest` files hold the weights of a whole-in-VRAM load. Details under Fixed.
- **Example workflows** regenerated from the current node definitions (the `info` outputs, Turbo's `enabled` switch and the newer widgets were missing in some).

### Fixed
- **Audit 0.8.1** (findings and changes in `docs/AUDIT_0.8.1.md`):
  - **MOSS Compare Sheet / Compare Sampler footer:** a value goes in the footer only when every panel carries it. With one branch without `info` (an image from disk or another pack), the other branch's seed, steps and prompt were written in the footer as if the whole sheet shared them; they now stay on that panel's label.
  - **MOSS Text Check:** an empty read no longer matches visible text (`!!!` read as nothing was `exact` and `passed`); a text made only of punctuation is compared as written. Each item says whether the literal text matched, and the report adds *case or punctuation differ* to an `exact` that is not literal. A thin box (1024 x 4) is upscaled at most to 2048 px on its long side before the reader (it made a 98304 x 384 tensor). The verdicts measured on 75 + 20 texts do not change.
  - **MOSS Model Saver:** the file name is reserved (`O_EXCL`) when the weights are ready, so two exports to the same folder and prefix (two ComfyUI instances) get two numbers; the counter was read before the weights were computed and the later export replaced the earlier one.
  - **MOSS Layout Editor, DRAFT LAYOUT:** imports the draft of its own run only, by the `prompt_id` the server gave it; a job already in the queue no longer cancels the import, and an earlier run of the editor no longer imports its older draft. The editor's event listeners are removed with the node. Checked in the classic view with HaDeS and standard widgets and in Nodes 2.0 (Vue) with both, with a job running when DRAFT LAYOUT was pressed (`tools/RESULTS.md`).
  - **MOSS Layout Editor, standard widgets:** DRAFT LAYOUT and GENERATE buttons under the draft's JSON, where the canvas buttons are hidden.
  - **MOSS Compare Sampler, `images`:** every image of every batch (A's batch first); it gave only the first image of each model.
  - **LoRA Merger / Resize / Extractor:** a failed export removes the empty file reserved for it; it stayed in `models/loras` under the final name.
  - **Suite Telemetry:** an incomplete `info` is named and left out, and the checks run on the others; it replaced every finding with one warning.
  - **MOSS LoRA Resize:** a LoRA of full differences only is told apart ("no rank to reduce") from one that does not apply to the model.
  - **Dev Tools import (git checkout):** a broken `moss_dev_nodes.py` is logged with its traceback instead of hidden; the rest of the pack loads. Absent, as in the Registry package, it stays silent.
- **Suite Telemetry, canvas check:** with a Layout Editor in the pipeline, the canvas of a Prompt Enhancer in `layout` mode that wrote the editor's first draft is no longer compared: the editor's canvas (resizable) is the one used. It gave a false *Canvas mismatch* error when the editor's canvas was resized, or before DRAFT LAYOUT had brought the draft in. The editor, the Layout Compiler, the latent and the KSampler are still compared.
- **MOSS Model Saver, `rounding` nearest:** computes the patched weights itself, the way ComfyUI does for a model loaded whole in VRAM (the weight cast to the GPU's LoRA compute dtype, the patches applied, rounded once), so the file no longer depends on what else is in VRAM. It used the core's lazy saving, whose result depends on how much of the model is loaded: run alone it gave exactly these weights, but in a running server (text encoder loaded too) it gave a file that rendered visibly different from the live LoRAs at the same seed. Checked on an RTX 5090: 0 elements differ from ComfyUI's whole-in-VRAM load in the 12 of 168 patched tensors compared (`tools/RESULTS.md`). Live renders made while the model is only partly in VRAM use LoRAs applied another way and can still differ a little from the file; the tooltip says so.

## [0.8.1] - 2026-11-18

### Added
- **`MOSS Text Check`** (new node): reads the text in a generated image with MOSS-Image's own text encoder (Qwen3.5-9B, whose file holds the vision tower; no other model is loaded) and compares it with what was asked: each layout text item inside its box, or expected texts anywhere. Verdicts exact / close / missing / outside its box, a mask of the boxes that failed for a retry, `passed`, and `info`. On 75 images with text drawn in common fonts (28-110 px) every verdict was right (exact 40/40, a one-letter typo 20/20 close, empty box 15/15 missing; `tools/RESULTS.md`); on 20 texts painted by MOSS itself 19 verdicts were right (the miss: a word cut by the image edge read as whole). A text split over several lines is matched joined.
- **`MOSS Compare Sheet` blind mode:** `blind` shuffles the panels and numbers them 1 to 4 without names; the key goes to `info` and the PNG, never onto the sheet. `blind_seed` sets the order.
- **`tools/moss_lora_atlas.py`:** per-group profile of a LoRA (each 6-layer group alone and left out), block recipes built from it, and their check on other prompts. Measured on three LoRAs (`tools/RESULTS.md`, LoRA atlas): layers 24-29 carry much of what a LoRA adds, but no recipe beat the full LoRA or a plain strength change for the user, so it stays a research tool.
- **`tools/moss_edit_train.py --hold-out-ids`:** holds out the given scenes instead of a random draw, so two runs can be compared on the same held-out images.
- **`MOSS Compare Sampler`** (new node): samples up to four models with the same prompt, latent, seed and settings (each as the MOSS KSampler would, turbo included) and saves the labelled sheet, with one `info` for Suite Telemetry, which checks every branch from it. Labels come from the recipe each model carries, not from the wiring: a Multi-LoRA switched off shows the bare model, a merge shows `merge: a + b`.
- **MOSS Turbo LoRA:** an `enabled` switch (optional, last, default on, so saved workflows keep their widget order). Off, the MOSS KSampler applies no turbo and samples with its own steps, CFG, sampler, scheduler and SLG, and draws those widgets at full strength again; before, its settings only came back by unplugging the cable or setting strength 0. The turbo node keeps its strength and settings, and its `info` says it is off.

### Changed
- **MOSS Turbo LoRA:** `strength` moves in steps of 0.01 (was 0.05), to try values such as 0.22 when the turbo is used at low strength over a LoRA; 1.0 stays the only strength measured.

### Fixed
- **`MOSS Compare Sheet` labels:** a branch with the turbo on and no LoRA of its own was labelled with the turbo alone; it now shows the model file and then the turbo. A merge's name holding ' + ' is no longer repeated on its label. A model named by only some branches no longer goes in the footer as if every panel used it (found in the three-view acceptance: a merge loaded with the stock loader was shown under the Base name); the Compare Sampler labels a model without a recipe `unknown model`.

Audit of 0.8.0 (every finding checked first; details and tests in `docs/AUDIT_0.8.0.md`):
- **`MOSS KSampler` turbo input:** a LoRA that changes no weight of the model (made for another model) is now an error; before, the few-step settings still ran and the metadata named the turbo. Strength 0 means no turbo.
- **`MOSS KSampler` denoise:** denoise 0 no longer crashes (the latent passes through); in `exact` mode the reported start sigma and steps are those of the schedule actually run (they differed with schedulers that start below sigma max).
- **`MOSS Image Saver`:** with several sampling stages in `metadata` and no `primary_stage_metadata`, the node now says that the A1111 parameters come from the first stage and the LoRA hashes from all of them.
- **Saving weights:** Model Saver, LoRA Extractor, Merger and Resize write to a temporary file and rename it at the end, so an interrupted save leaves neither a partial file nor a lost one; a free name is reserved at once.
- **`MOSS Compare Sheet`:** settings equal in every branch go in the footer once (model, steps, CFG, sampler / scheduler, size); what differs (model, seed, steps...) goes on each panel's label. One LoRA on two checkpoints no longer gives two identical labels.
- **Prompt Enhancer layout mode:** an answer whose items all lack a usable box keeps a draft with them in `dropped` for the Layout Editor; a dropped text item without text comes back as an object.
- **Multi-Model Merger TIES:** keeps exactly the planned share of entries when magnitudes tie at the cut (a constant tensor was zeroed); Model Stock no longer rejects weights summing to 0.
- **Validation:** Multi-LoRA reads `"on": "false"` and rejects unknown group names; Control rejects start_percent ≥ end_percent; Metadata Reader caches headers, rejects a non-object header and no longer calls FP8 files int8 ConvRot; Telemetry and Compare Sheet ignore malformed HADES_META trailers instead of crashing.
- **`tools/moss_pair_check.py`:** compares the schedule actually run (denoise mode, start sigma, schedule steps); its test runs in CI.
- **`tools/moss_edit_train.py`:** a pair may list several captions (`captions`), one drawn per step.

## [0.8.0] - 2026-11-15

A new node, `MOSS Compare Sheet`, for comparing LoRAs or checkpoints inside the Suite; the Layout Editor places layout items the Prompt Enhancer dropped.

### Added
- **`MOSS Compare Sheet`:** up to four images (A to D) side by side in one PNG, each labelled with the LoRA its branch used, read from that branch's `info` (Multi-LoRA rows with their strength, LoRA Block Weight, the KSampler's turbo, else the Loader's model), with seed and prompt underneath (from the KSampler and Prompt Enhancer infos). Labels and footer can be typed instead. Images of other sizes are scaled to image A's height. Saves to `MOSS/compare/` (or only previews), keeps the workflow in the PNG and the labels in a `hades_moss_compare` chunk, and returns the sheet and an `info` for Suite Telemetry. Comparing checkpoints of one LoRA no longer needs stitch nodes or a script.
- **Dropped layout items can be placed again:** in `layout` mode the `MOSS Prompt Enhancer` used to leave out, with only a note in `info`, the items whose answer had no box or a box outside the canvas. It now keeps them in a `dropped` list in its draft (label, caption, text and the reason). After IMPORT, the `MOSS Layout Editor` shows one row per dropped item under the canvas: PLACE, then drag on the canvas, and the item joins the layout with its label, caption and text; DISCARD removes it. The `MOSS Layout Compiler` accepts `dropped` and leaves it out of the model prompt; its `info` and the editor's say how many are still unplaced. Suggested by a user.

### Changed
- **README:** the introduction lists the models and LoRAs made with the suite (HaDeS MOSS v1.0 Turbo, Turbo 8-steps v1.0 for MOSS-Image Base, the earlier SFT turbo LoRAs), and `MOSS Turbo LoRA` names v1.0 and says to leave the `turbo` input empty with HaDeS MOSS v1.0 Turbo; it used to describe only the SFT LoRAs. Prompt Enhancer modes listed one by one, its status line under Interface, all tools in `tools/` listed.
- **Example workflows:** the loaders now name the `qwen3.5_9b_int8_convrot` text encoder (and its Comfy-Org download link) instead of `qwen3.5_9b_w4a8_gptq`. The int8 file is the one used in every test on the HaDeS MOSS v1.0 Turbo card; the w4a8 file still loads (pick it in the loader for less VRAM).

### Fixed
- **`MOSS Prompt Enhancer` status line:** in `detailed` mode it said CAPTION; it now says DETAILED, or "DETAILED · random prompt from the seed" with an empty idea and no image. The unused `width` / `height` rows are dimmed in `detailed` mode as in `caption`.
- **Dev tools:** the scripts in `tools/` have one statement per line (the Registry's validator warns about `;`, and will reject it later).

## [0.7.5] - 2026-11-14

The Prompt Enhancer gets a `detailed` mode and random prompts.

### Added
- **`detailed` mode in `MOSS Prompt Enhancer`:** turns a short idea into a longer prompt (about 120-200 words) written like a photographer's or illustrator's brief: where the light comes from, lens and shot type for photographs, technique and materials for other media, concrete and slightly imperfect details, no quality tags. Unlike `caption`, it may add setting, props and story details beyond the idea; it keeps the idea's subject, medium, counts, exclusions and visible wording. Offered as another option, not measured against `caption`. The `caption` instructions are unchanged. The idea's medium is kept and named first, with no camera words outside photographs (a first version turned an anime idea into a photograph).
- **Random prompts in `MOSS Prompt Enhancer`:** `detailed` mode with an empty `idea` and no `image` invents a prompt. The seed draws a medium (26), a subject area (20) and a place / time (20) from fixed lists, so prompts vary by construction rather than drifting to the model's favourite scenes; `info` names the draw.

## [0.7.4] - 2026-11-13

Registry release: the listing of 0.7.3 still named two nodes removed in that version.

### Added
- **`tools/moss_turbo_v10_prompts.py`:** writes the training prompts of Turbo v1.0. It takes the 1024 prompts of Turbo v0.9 and replaces 230 of the no-person prompts with photographs of people whose ethnicity is not given, against the café bias.
- **Turbo v1.0 measurements in `tools/RESULTS.md`:**
  - On the neutral café prompt, about 8 / 16 East Asian faces, against about 11-12 for v0.9, and the count stays flat through training.
  - Text is right as often as with v0.9.
  - Images are brighter and less saturated than v0.9 (median luma 120 against 110, saturation 74 against 89).
- **Edit benchmark in `tools/RESULTS.md`:** 24 edit instructions on 8 SFT references, 3 seeds, chinoll's MOSS-edit, HQ armV5 and no edit LoRA, scored blind by the maintainer.
  - Clean removals: armV5 11 / 21, chinoll 7 / 21, none 0 / 21.
  - Other instructions done: armV5 46 / 51, chinoll 42 / 51; chinoll changes less of the rest of the image.
  - The Prompt Enhancer's edit mode renders pixel-identical to the core `TextEncodeMOSSImageEdit` on four checked cases.
- **`tools/moss_edit_pairs.py`:** builds removal pairs for an own edit LoRA. B is a clean MOSS SFT scene; an editor (Qwen-Image-Edit 2509 with the Lightning 8-step LoRA, or a MOSS edit LoRA) adds an object; only the changed area is pasted back onto B, so A equals B outside it. The pair is A + "Remove the X." → B. Qwen3.5-9B checks that the object is present in A and absent in B. Also writes review sheets.
- **`tools/moss_edit_train.py`:** trains a MOSS-Image edit LoRA from zero on those pairs (flow matching, shift 5, Moss-Image-Edit reference format, gradient checkpointing: about 20 GB and 3.1 s / step at 512 px with accumulation 4). Holds out whole scenes, writes previews, resumable checkpoints and a report.
  - Overfit check on 74 pilot pairs, 500 steps: the four training previews remove their object cleanly; on two unseen scenes, one clean removal and one partial. A pilot, not a result.
- **Edit LoRA tools, second round:**
  - `moss_edit_pairs.py check` also asks how many of the object are in A; a usable pair has exactly one (Qwen-Image-Edit sometimes adds two). On the pilot it dropped 5 pairs, all with two or more of the object. Requests to ComfyUI retry on a dropped connection.
  - New modes: `propose` (scenes from a prompt list, three objects per scene proposed by Qwen3.5-9B from offered kinds, the edit benchmark's objects excluded, a position each), `scenes` (B for that plan) and `combine` (objects added separately to the same B pasted together, each one removed with the others kept; on the 1000-scene run, 482 extra pairs from 241 scenes, no GPU).
  - `moss_edit_train.py`: `--hold-out-objects` (whole objects out of training), `--vary-instruction` (Remove / Erase / Get rid of ...), `--t2i` (plain text-to-image LoRA on images and captions).
- **First own removal LoRA, v0.1 (not published):** 3000 steps at 512 px on 1384 pairs of 62 objects. In ComfyUI it removes cleanly at 512 and copies the reference at 1 MP: 0 / 21 on the benchmark's removal tasks at 1 MP. At 512 it removed only objects close to its 62 training objects (a sign 3 / 3, a car 1 / 3; mug, lamp post, floor lamp, dock and desks 0 / 3). Next: train at 1024 on far more kinds of objects.

### Changed
- **`pyproject.toml` description:** no longer names MOSS Pair Guard and MOSS Recipe Preview (removed in 0.7.3) or the repository-only Dev Tools, so the Comfy Registry listing matches the package.
- **MOSS KSampler, `denoise_mode` tooltip:** now gives the measured result instead of "not measured yet". On img2img with Turbo v1.0 at 4 and 8 steps (112 images, `tools/RESULTS.md`):
  - up to denoise 0.5 the two modes give the same image;
  - above 0.5, `exact` moves smoothly, while the core mode repeats an image and, at 0.9, starts from pure noise.

## [0.7.3] - 2026-11-11

First Comfy Registry release since 0.6.0: it also carries 0.6.1, 0.7.0, 0.7.1 and 0.7.2 below.

### Added
- **MOSS Prompt Enhancer, tag prompts:** Danbooru count tags (`1girl`, `1boy`, `2girls`, `multiple_boys`) are written as adults ("a young woman", "a young man") unless the idea states an age; written as "girl", a recycled `1girl` prompt rendered a childlike figure. Checked through ComfyUI on four tag prompts x two seeds: 8 / 8 adult wording, `elderly` kept.
- **MOSS KSampler `denoise_mode`:** `exact` makes denoise continuous at few steps (a point on the model's noise-time axis, every step run from there with the scheduler's spacing); the default `steps / denoise (core)` keeps the stock schedule. `info` records the start sigma and, in core mode, the steps the core actually builds.
- **`tools/moss_pair_check.py`:** checks that two images saved by the MOSS Image Saver (or two Telemetry json files) are a fair A / B pair: same size, sampling settings and prompt; a different model or LoRA is listed. Replaces the Pair Guard node.

- **`tools/moss_v094_range_eval.py`:** HaDeS MOSS v0.9.4 Turbo at 6-50 steps and CFG 1-3, and the café bias count; results in `tools/RESULTS.md` and the v0.9.4 model card.

### Changed
- **Every node has an `info` output with HADES_META, read by Suite Telemetry:** MOSS Turbo LoRA, MOSS Sampler Metadata, MOSS Image Saver and MOSS Suite Telemetry get an `info` output (added last, so saved workflows keep their links). Telemetry lists them by name instead of counting them as foreign inputs, and a test keeps every node's trailer and Telemetry's names in step.
- **Dev Tools are repository-only:** `moss_dev_nodes.py`, `web/moss_dev_tools.js` and `examples/dev/` are left out of the Comfy Registry package; the Suite loads without them. `pyproject.toml` no longer lists `web` and `examples` under `includes`: comfy-cli forces listed folders in past `.comfyignore`, and both are packaged anyway as git-tracked files.
- **Removed MOSS Pair Guard and MOSS Recipe Preview** (Dev Tools, repository-only): the pair check is now `tools/moss_pair_check.py`, for saved images; Recipe Preview repeated what the `info` outputs and the Metadata Reader show. Their Dev example is removed; the Dev Tools README section is rewritten in the Suite's format.
- **Suite Telemetry, denoise:** a warning when a core-mode denoise below 1 runs the full schedule from pure noise (e.g. 0.9 at 4 steps: the input is ignored), and a note when step rounding gives the same image across a range of denoise values. From ComfyUI's own schedule code; reported independently by lilting.ch.
- **Suite Telemetry, LoRA energy:** the 97.9% energy warning for LoRA Resize / Merger is now a note with both measurements: a style LoRA drifted at about 90% energy, while few-step LoRAs cut to rank 2 rendered the full LoRA's images, so energy alone does not predict the image. LoRA Extractor keeps a warning, at its own measured threshold (95.9%).
- **`tools/RESULTS.md`:** GPT, Gemini and assistant preferences on the blind sheets moved to a section marked qualitative; the experiments' conclusions cite only the maintainer's votes and the metrics. The v0.9.4 Turbo model card likewise counts only the author's votes.

### Fixed
- **Dev Tools report widget:** the read-only report no longer fails when the frontend gives the widget no `inputEl` (Nodes 2.0 / Vue).
- **Docs:** `tools/RESULTS.md` and the README no longer carry local drive paths, chat attachment identifiers or an internal working note.

### Tests
- int8 ConvRot model + LoRA saved as int8: the LoRA'd layers are requantized, the untouched ones are written byte for byte.

## [0.7.2] - 2026-11-11

### Added
- **MOSS Pair Guard:** verifies that reference and candidate image batches have matching geometry and pair counts before running image audits. Optional stage-specific Telemetry inputs enforce matching sampling controls (seed, steps, CFG, sampler, scheduler, flow shift, denoise, size, SLG, prompt/negative) while allowing model/LoRA differences.
- **MOSS Recipe Preview:** previews the exact recipe text that `MOSS Model Saver` will embed as `hades/recipe`, validates `HADES_META` trailers, and cross-checks with the model patcher's attached recipe.
- **Dev examples organization:** model-free development workflows now reside under `examples/dev/` (`Dev Tools`, `Pair Guard and Recipe Preview`, `Stage Metadata`), keeping `examples/` dedicated to generation workflows; `tools/make_examples.py` updated accordingly.

## [0.7.1] - 2026-11-11

### Added
- **Image Saver stage metadata:** an optional `primary_stage_metadata` input takes a stage-specific Telemetry JSON. The selected stage supplies A1111 settings, model/LoRA hashes and filename tokens; the full pipeline remains in `hades_moss`, with the selected stage in a separate PNG chunk. Existing workflows retain their first-KSampler behavior.
- **Model Card:** complete model card and sample manifest for `HaDeS_MOSS_v0.9.4_Turbo` under `tools/model_cards/`.
- **Baked Turbo measurement:** `tools/moss_baked_turbo_eval.py` archives paired CFG / step sweeps, exact graphs, image metrics and blind comparison sheets on the experiment drive. First results are in `tools/RESULTS.md`.

### Fixed
- **Interface:** standard ComfyUI widgets toggle keeps native output previews (such as core Save Image / Image Saver previews) visible.
- **MOSS Loader:** model filename metadata no longer collides with the model patcher argument when recording a loader recipe. The collision prevented the loader from completing; a regression test covers the metadata contract.

## [0.7.0] - 2026-11-11

### Added
- **Dev Tools:** `MOSS Layout Regions` makes binary masks from selected layout boxes; `MOSS Image Audit` measures paired images globally and inside / outside a mask, with per-image JSON, color deltas and a difference map. No model loading or added dependencies. Includes a model-free example and geometry / numerical / frontend regressions.
- **Edit-LoRA measurement tool:** `tools/moss_edit_eval.py` generates controlled references, compares full / keep-only / leave-out layer configurations through a running ComfyUI, and archives images, hashes, graphs, metrics and contact sheets on the experiment drive. Protocol and observations: `tools/RESULTS.md` (MOSS-edit layer ablation, 2026-11-10).

### Fixed
- **Dev Tools interface:** reports remain visible with standard ComfyUI widgets and are read-only in Nodes 2.0 / Vue as well as the classic canvas. Both nodes were exercised in all three Suite views; acceptance evidence is in `tools/RESULTS.md`.
- **LoRA export:** factors and full diffs on the same weight are added before saving; diff-only merges finish with compression energy marked as not applicable. Merger and Resize protect source files by filesystem identity, including Windows filename case and hard links.
- **Image Saver:** ComfyUI's `--disable-metadata` now suppresses every embedded text chunk, including A1111 parameters and `hades_moss`.
- **Model merges:** zero-weight models no longer amplify TIES / DARE-TIES. SLERP uses linear interpolation for zero-length and nearly antiparallel inputs. Recipe overrides and Multi-LoRA JSON reject non-finite strengths.
- **Model Saver:** quantized inputs are converted to the requested int8 ConvRot layout with matching scales and configuration; existing matching int8 weights and scales are preserved.
- **Recipes:** merger info includes complete ratios / weights, seed and sources known to the Suite; the Metadata Reader follows these nested recipes and invalidates its cache when a source changes or appears.
- **Interface:** the MOSS classic-widget switch leaves other suites untouched and preserves individual node preferences.

### Tests
- Added real-core export / reload regressions, Windows source-file identity checks, frontend setting tests and opt-in CUDA export checks. CI now includes ComfyUI v0.43.0 on Linux and Windows, plus upstream master on Linux. Local measurements and remaining limits: `docs/AUDIT_0.6.1.md`.

## [0.6.1] - 2026-11-10

Edit mode in the MOSS Prompt Enhancer.

### Added
- **MOSS Prompt Enhancer, edit mode:** `edit_format` (`off`, `Moss-Image-Edit`, `ai-toolkit`, `ai-toolkit (kv_cache off)`, the core's formats), `vae` and `edit_megapixels`: with an image-edit LoRA in the Multi-LoRA (e.g. `MOSS-edit` / `Moss-Image-Edit`, or an `ai-toolkit` edit / pose LoRA), the image becomes the reference latent of both the positive and negative outputs, replacing two core `Text Encode MOSS-Image Edit` nodes. Use `as written` for a direct edit instruction (e.g. on `MOSS-edit`, which also runs cleanly with `HaDeS MOSS Turbo 8-steps` on the KSampler's `turbo` input) or `caption` to have the model write the full target description from the image and the idea. The reference is resized to `edit_megapixels` with its aspect kept (16 px grid) and `width` / `height` out give its size for the MOSS Latent. Shown in the status line and `info`.

## [0.6.0] - 2026-11-10

MOSS Control (color / depth), and fixes for MOSS Latent and the MOSS Image Saver.

### Added
- **MOSS Control (color / depth):** color / depth control for a MOSS-Image control adapter loaded as a LoRA, on the Prompt Enhancer's conditioning: maps resized in pixels to the latent before the VAE, `color_mode` off (depth only) / flat regions (a photo reduced to flat colors) / as given, strength and step range, a `maps` preview and `info`. Suite Telemetry notes a strength other than 1.0 and `as given`; the Metadata Reader names a control adapter (widened `video_embedder`) and says it is applied at full strength whatever the LoRA strength.
- **Example workflow "Control (color, depth)":** a depth map through MOSS Control with the adapter in the Multi-LoRA. The other examples gain the MOSS Turbo LoRA's cfg / sampler / scheduler widgets at their defaults (no change in output).

### Fixed
- **MOSS Latent:** `custom_width` / `custom_height` were ignored unless `aspect_ratio` was `custom`: editing them now switches it to `custom`, and when they are linked from another node they are used whatever the combo says.
- **MOSS Image Saver:** without its `metadata` input connected the node did not run and no image was saved. `metadata` is optional now: the images are saved with the workflow and the prompt texts given, and a note says the sampling settings are missing.

## [0.5.0] - 2026-11-09

The MOSS Metadata Reader, recipes stored in saved models and LoRAs, and a turbo input that can run above CFG 1.

### Changed
- **MOSS Turbo LoRA:** `cfg`, `sampler_name` and `scheduler` widgets; the MOSS KSampler's turbo input samples at them instead of fixed CFG 1, euler / simple. The defaults are those settings, so saved workflows render as before. Above CFG 1 the negative prompt takes part and each step runs twice (about 1.9x the time). Measured with one seed per prompt (`tools/RESULTS.md`, "Turbo LoRAs above CFG 1"): Turbo 8-steps at 1.5 rendered 10 hard prompts on SFT and Base without burning; on a merge with a turbo baked in, 1.25–1.5 brought back prompt details lost at 1.0, saturation rose with every step and 2.5 looked overdone; texture-heavy prompts looked better at 1.0–1.2. The KSampler's status line shows the turbo node's sampler and CFG.
- **Suite Telemetry:** a turbo LoRA above CFG 1 or a few-step LoRA in Multi-LoRA above CFG 1 is now a note with what was measured (it was a warning for Multi-LoRA); a note for a turbo LoRA with a sampler other than euler / er_sde (simple); a Multi-LoRA few-step LoRA below CFG 1 stays a warning.
- **`tools/moss_dmd_train.py`:** `--prompts-file`, a JSON list of training prompts in place of the built-in generator.

### Added
- **MOSS Model Saver:** an optional `recipe` input (text, or the `info` of the MOSS Loader, Multi-LoRA or a merger), written into the file as `hades/recipe`, so a model with merges and LoRAs baked in keeps how it was made. Empty, the file is as before.
- **MOSS LoRA Extractor:** optional `tuned_name` and `base_name`, written into the LoRA as `hades/model_tuned` / `hades/model_base`.
- **MOSS Metadata Reader:** shows a LoRA's and / or a diffusion model's safetensors metadata and what its tensors show (size, dtypes, LoRA kind, rank and alpha, the MOSS-Image layers and modules touched, MOSS-Image or not, parameters, fused q/k/v, int8 ConvRot), reading only the file header. For LoRAs from the Suite's Merger, Resize and Extractor it follows the `hades/*` recipe into the source files still in `models/loras` (also when moved to another subfolder) and gives each original file's weight in the result. For models it shows the Model Saver's `hades/recipe` and follows the model (MOSS Loader) and LoRAs (Multi-LoRA, LoRA Block Weight) named in it into their own recipes; for extracted LoRAs, the model names when the Extractor was given them. Optional SHA256. Outputs `info` (with HADES_META) and `metadata_json`.

### Fixed
- **MOSS Model Saver:** a `recipe` connected with `include_metadata` off was dropped without a word; `info` now says it was not saved.
- **MOSS Metadata Reader:** a model recipe listed Multi-LoRA and LoRA Block Weight LoRAs at their strength without their group weights, so a LoRA applied to some layer groups only read as applied everywhere; the groups are shown now.
- **Suite Telemetry:** a Metadata Reader `info` was counted as an input without a HaDeS MOSS trailer.

## [0.4.1] - 2026-11-07

The MOSS Image Saver.

### Added
- **MOSS Image Saver:** PNG images with the generation settings as A1111 `parameters` (prompt, negative prompt, steps, sampler, CFG, seed, size, model and LoRAs with SHA256 hashes, cached per session) read from Suite Telemetry's `json`, plus ComfyUI's workflow; filename tokens `%seed%`, `%model%` and others. The MOSS Loader's info now carries the model and text encoder file names, and the Prompt Enhancer's its prompt and negative text, for it; Telemetry's report leaves those out.
- **Example workflows:** saved through the MOSS Image Saver, with the Prompt Enhancer's info in Telemetry.

## [0.4.0] - 2026-11-07

New nodes MOSS Loader, Multi-LoRA, Layout Editor and Prompt Enhancer, a shared seed on MOSS Latent, stochastic rounding in the Model Saver, example workflows rebuilt on the Suite's own nodes, and the fixes of the pre-release audit (`docs/AUDIT_0.4.0.md`).

### Added
- **Comfy Registry icon:** `Icon` in `[tool.comfy]`, so the Suite's card shows `web/icon.png`.
- **MOSS Model Saver:** a `rounding` input for `bfloat16` output, `stochastic` by default: weights with merge / LoRA patches are rounded up or down with probability by distance (seeded per weight, so the same inputs give the same file); `nearest` is ComfyUI's own saving. Unpatched weights are copied unchanged either way. Measured with two LoRAs whose changes are smaller than a bfloat16 step: rounded to nearest the file kept about 80–85% of their effect, stochastic all of it (`tools/RESULTS.md`, "Baking subtle LoRAs into bfloat16"). The chosen rounding is written in the file's metadata and the info output. Files saved before were rounded to nearest.
- **MOSS Prompt Enhancer:** a positive / negative prompt box for the sampler (conditioning outputs, an `as written` mode with no generation, the official template's negative when empty) that also writes a detailed prompt, in the suite's canvas style (status line for the mode, rows the mode does not use faded) (a caption, or a pixel Layout draft compiled by the Layout Compiler's code) from a short idea and / or an image, with MOSS-Image's own text encoder, so no other model is loaded. Instructions adapted from OpenMOSS' official `moss-image-prompt-enhancer` (Apache-2.0). Works around a comfy-kitchen 0.2.40 decode-kernel error that stops text generation on PyTorch builds below cu130 (in the core `TextGenerate` too), only while the node generates. Tried on one seed per case (`tools/RESULTS.md`), not measured. Its seed starts on `fixed`, so the same idea writes the same prompt until you change it.
- **MOSS Latent:** a `seed` widget (with control after generate, starting on `fixed`) and a `seed` output at the end, to share one seed between the MOSS KSampler, a second sampler and the Prompt Enhancer so the whole image reproduces from the Suite; shown in the status line and `info`. Workflows saved before keep their outputs and get seed 0. The example workflows wire it to their KSamplers.
- **MOSS Loader:** diffusion model, text encoder (always type `moss_image`) and VAE in one node, as the three core loaders load them, with clear errors for a non-MOSS model, a text encoder that is not MOSS-Image's or a VAE without 128 latent channels, and an `info` output (files, precision in memory, the attention the file sets). Suite Telemetry reads it: it names the files and notes an int8 model with its measured cost or a `weight_dtype` conversion.
- **MOSS Multi-LoRA:** any number of LoRAs in one node, one row each with on / off, strength (drag, click to type, right-click for 1.0) and a foldable weight per group of 6 layers (LoRA Block Weight's code, now shared); a LoRA picker with a search box; a master switch that passes the model through. Few-step LoRAs are recognised from their file's metadata (the HaDeS MOSS Turbo files), tagged with their steps and checked by Suite Telemetry against the KSampler's steps and CFG. No group presets: none has been measured.
- **MOSS Layout Editor:** a visual editor for layout drafts. Boxes on a canvas of the draft's size, colored by label, moved, resized and drawn with the mouse on the 16 px grid; the selected box's label, caption, text and pixels edited under the canvas; canvas size changes scale the boxes; boxes still missing a caption or text outlined in red. Optional `draft_in` (imported with a button, e.g. from the Prompt Enhancer) and a background `image` (from Load Image at once, otherwise after a run) with a button to match the canvas to its aspect ratio. Its `draft` goes to the Layout Compiler; Suite Telemetry includes its canvas in the size check. Example workflow "Layout Editor".
- **`tools/moss_slider_train.py`:** trains image-free slider LoRAs on MOSS-Image: from a pair of prompt suffixes (Concept Sliders on flow matching), or with `--pairs` from image pairs the model renders itself (`--pair-kind blur` for detail, `colour` for colour), optionally on an SFT / Base merge computed in memory.

### Changed
- **Example workflows:** all load with the MOSS Loader, encode their prompts with the Prompt Enhancer (`as written`) and share the MOSS Latent's seed with their samplers; Telemetry reads the loader too. The LoRA Toolkit uses the Multi-LoRA instead of LoRA Block Weight. New example "Prompt Enhancer" (caption mode, one seed for the writing and the sampling, optional Load Image).

### Fixed
- **MOSS Model Saver, float32:** weights with merge / LoRA patches were rounded to bfloat16 before reaching the float32 file (the core's lazy saving applies patches in the model's own dtype), so changes smaller than a bfloat16 step were lost while the metadata said `rounding: none`. They are now computed in float32.
- **LoRAs for another model:** LoRA Block Weight and the LoRA tools loaded a LoRA none of whose keys match MOSS-Image as nothing (Block Weight reported it as applied). Now an error names the file, in the new Multi-LoRA too, whose `info` gives the number of weights each LoRA changes.
- **Suite Telemetry:** the canvas-mismatch error fired when a latent and a KSampler differed in size without any layout (img2img, an upscale pass); it now compares canvases only with a layout in the pipeline, and includes the Prompt Enhancer's canvas in `layout` mode.
- **README:** Telemetry warns about a LoRA below 97.9% energy (the measured threshold), not 90%.
- **`__version__`** in the package said 0.2.1 in the 0.3.0 release.

## [0.3.0] - 2026-11-06

Turbo 8-steps v0.7, a `steps` widget on MOSS Turbo LoRA and an example workflow with a 2x upscale.

### Added
- **MOSS Turbo LoRA:** a `steps` widget (default 4, the count Turbo and Turbo Diverse were trained on; 8 for Turbo 8-steps; both measured), so a few more or fewer steps can be tried; the MOSS KSampler uses it in place of the fixed 4, and its status line shows it. Workflows saved before keep 4.
- **Turbo 8-steps v0.7** (`HaDeS-MOSS-Turbo-8steps-v0.7.safetensors`, Hugging Face): a third turbo LoRA, for 8 steps. In blind pairs at 8 steps it beat akhaliq's 4-step LoRA 18 to 5 and matched lodestones' Base / Kromoss 8-step LoRA run on SFT at 1024 (10 to 7); lodestones' wins at 2048. Turbo and Turbo Diverse stay the 4-step files.
- **Suite Telemetry:** a note when a turbo LoRA runs at a step count other than 4 or 8 (the measured ones); the denoise note, the KSampler `turbo` tooltip and the README now cite the Turbo 8-steps pass at denoise 0.25 / 0.40 on a 2x-upscaled image.
- **Example workflow "Turbo 8 steps + Upscale x2":** generation with Turbo 8-steps v0.7, a 2x upscale with RealESRGAN x2 and an optional MOSS pass at 2048 (Turbo 8-steps, denoise 0.25), each in a group switched from the group's right-click menu, with a note. `tools/make_examples.py` now writes groups, notes and fixed positions.
- **tools/moss_dmd_train.py:** `--fake-updates N`, DMD2's two time-scale rule (N fake-score updates per generator update, the extra ones on fresh generator samples). With 5, seed variety held from update 1,000 to 2,000 where it collapsed without (v0.7a, `tools/RESULTS.md`).

### Documentation
- **tools/RESULTS.md:** v0.7a (two time-scale updates) checkpoint by checkpoint to update 3,000; the few-step LoRAs at 8 steps in blind comparisons (v0.7a against akhaliq's and lodestones' LoRAs, cut and full) and their colour against SFT at 25 steps.

## [0.2.1] - 2026-11-05

Fixes from the 0.2.0 audit (`docs/AUDIT_0.2.0.md`); 0.2.0 never reached the Comfy Registry.

### Added
- **MOSS Sampler Metadata:** a `turbo` output, the turbo LoRA file and strength the KSampler used (empty without one), so image-saver metadata can name it. Appended after the existing outputs; saved links keep their slots.
- **Tests:** Telemetry's turbo notes (strength other than 1.0, denoise below 1.0) and the metadata `turbo` output.

### Changed
- **MOSS KSampler (canvas):** with the turbo input connected, the rows it overrides (steps, cfg, sampler, scheduler, SLG) are drawn faded; they stay editable.
- **MOSS Layout Compiler:** the info trailer's `items` now counts every item, with `text_items` for those with text (it counted text items only, while its text said "N items, M with text").

### Fixed
- **Hugging Face model card:** the Turbo (update 1,600) cells for 2048 x 2048, 768 x 1344, the explicit prompts and the 2048 timing came from other checkpoints; measured on the file now, with a 2048 small-text row (Turbo 1 / 3, akhaliq and Turbo Diverse 2 / 3) and the 16:9 sign. `tools/RESULTS.md` records the same.
- **pyproject.toml:** punctuation of the description.

### Documentation
- **README:** the turbo LoRAs' 2048 small-text result and what was only checked to run (other base models, img2img); links to `tools/*.py` point at GitHub, since the Registry package leaves those files out.

## [0.2.0] - 2026-11-05

Turbo: our own few-step LoRAs for MOSS-Image SFT (4 steps, CFG 1, 3.4 MB each, on Hugging Face) and a turbo input on the MOSS KSampler.

### Documentation
- **README / `tools/RESULTS.md`:** upscaling a MOSS latent needs the core `Upscale Latent By`; `Upscale Latent` assumes a x8 VAE and doubles the image size on MOSS.

### Added
- **MOSS Turbo LoRA** and a `turbo` input on **MOSS KSampler**: the KSampler applies the few-step LoRA (as the stock `LoraLoaderModelOnly`) and samples at 4 steps, CFG 1, euler / simple with SLG off, the settings it was trained and measured at; its info and status line show it, and Telemetry notes a strength other than 1.0 or denoise below 1.0. Made for HaDeS MOSS Turbo and Turbo Diverse v0.6 ([Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo), 3.4 MB each), trained with `tools/moss_dmd_train.py`.
- **Example workflow "Turbo":** MOSS Turbo LoRA into the MOSS KSampler on SFT, with the LoRA's Hugging Face download link; run end to end in ComfyUI like the other examples.
- **`tools/moss_eval.py`:** an `attention` mode that times images under the attention backend the server runs and compares runs pixel by pixel. `tools/RESULTS.md` records that every measurement used SageAttention, and compares it with PyTorch attention and int8 files in speed and images.
- **`tools/moss_eval.py`:** `progressive` mode (two-resolution sampling through stock `KSamplerAdvanced`, with re-noise and backtracking), `turbo` mode (few-step LoRAs with the usual and the bypass loader) and `turbo_groups` mode (which layer groups of a few-step LoRA carry its effect). Results in `tools/RESULTS.md`: two-resolution sampling saves about 15% cleanly at 1024 x 1024; the DMD2 8-step and the 4-step LoRAs render 5.6x / 9.8x faster, lose about half their change to bf16 rounding in the early layers with the usual loader, and do their work in layers 24–41.
- **`tools/moss_eval.py`:** `turbo_files` mode (renders LoRA files derived from a few-step LoRA, any prompt set or size, against the original). Results in `tools/RESULTS.md`: cut to layers 24–41 at rank 2 (3.6 MB), both few-step LoRAs render their originals' images, text and layout prompts (54 of 54 spelled right) and 2048 x 2048 included; their directions are not readable from the SFT weights' own spectrum.
- **`tools/moss_activations.py`** and **`tools/moss_bias_turbo.py`:** record what a reduced few-step LoRA reads from the late-layer activations, and replace it by fixed per-step biases calibrated from those activations. Results in `tools/RESULTS.md`: on the qkv weights the change is nearly constant over tokens and images; with no LoRA, the calibrated biases on layers 24–41 turn SFT at 4 steps / CFG 1 into clean images and correct text on held-out seeds.
- **`tools/moss_bias_fit.py`:** fits those per-step biases with no LoRA, against SFT at 25 steps as the teacher; `moss_bias_turbo.py --biases` tests them, `--calib-only` saves calibrated ones. Results in `tools/RESULTS.md`: after 19 minutes of fitting at 512 x 512, SFT at 4 steps goes from broken to coherent images with legible text, below the LoRA's quality. `--teacher-lora` / `--blend` / `--init-biases` fit them against the few-step LoRA, or a blend of it and SFT, as the teacher: from zero in 5 minutes the biases reach the LoRA's quality with no LoRA loaded, and they keep it down to a half-LoRA teacher, losing it below. `--student-lora` fits biases on top of a few-step LoRA (`moss_bias_turbo.py --biases-on-lora` tests them): on our DMD LoRA, half-SFT biases varied the compositions but added haze and broke the lettering on a poster in 3 of 6 seeds.
- **`tools/moss_dmd_train.py`:** trains a few-step LoRA by DMD on one GPU (akhaliq's recipe with one shared base model and hooked LoRAs), with atomic checkpoints every N updates and automatic resume. Results in `tools/RESULTS.md`: a rank-2 LoRA on layers 24–41, trained from zero in 30 minutes at 512 x 512, renders the test prompts at 1024 x 1024 in 4 steps at the published 4-step LoRA's quality by eye, text included, with less variety across seeds. `--init-lora`, `--fake-warmup` and `--checkpoint` (per-block gradient checkpointing: 13.3 GB peak at 1024 x 1024) continue a LoRA at a larger size: 600 more updates at 1024 x 1024 kept the quality and lowered the variety across seeds. `--reg-pairs` / `--reg-weight` add DMD v1's regression term (latent mean squared error to teacher images rendered from fixed noises before training): it brought the seed variety past the published LoRA's, with ghosting and doubled letters at 2,000 updates; 300 more updates of DMD alone cleaned them and brought back one composition per prompt. Kept on through training at a fifth of that weight (0.05), the regression term gave clean images, every string right and the published LoRA's variety; the same LoRA holds at 2048 x 2048, on 16:9 and 9:16 canvases and on layout JSON, and is 3.4 MB in bf16 with identical images.
- **`tools/moss_eval.py`:** `turbo_files` takes the bias prompts in `--prompts` and a non-square canvas with `--height`.

## [0.1.1] - 2026-11-04

Fixes from the pre-publication audit; 0.1.0 never reached the Comfy Registry.

### Fixed
- **MOSS Model Saver:** an int8 model (e.g. an int8 ConvRot finetune) saved as `bfloat16` or `float32` kept its int8 layers and their quantization keys; they are now dequantized with their patches applied, so the file holds no int8 weights.
- **MOSS KSampler:** with the `image` output connected and no VAE, the output was `None` and the next node failed on it; the KSampler now stops before sampling and asks for the VAE.
- **MOSS Model Block Merger:** a `recipe_override` with non-numeric entries now names them in the error.
- **MOSS Suite Telemetry:** the LoRA energy warning now fires below 97.9%, the lowest energy measured within the source's noise floor, and cites the measured ranges.
- **README:** the title no longer says *work in progress*.
- **Tooltips:** the layer-group shares and the SLG note now say exactly what was measured (group taken alone or left out; on Base, SLG changed one face entirely).

### Added
- **Tests:** int8 model saved as `bfloat16` / `float32` holds no int8 tensors; int8 output matches the Comfy-Org layout; KSampler image output without a VAE is reported.

## [0.1.0] - 2026-11-04

First release: 12 nodes for MOSS-Image, every recommended value and tooltip claim measured (`tools/RESULTS.md`).

### Added
- **MOSS Model Block Merger:** merges two MOSS-Image models with one ratio per group of 6 layers (`layers_00_05` … `layers_36_41`) and for `text_embedder`, `time_modulation` (`time_embedding` + `shared_block_modulation`) and `io` (`video_embedder` + output head), or per layer through `recipe_override`. The merge is a lazy patch computed when the model loads, so no merged copy is kept in RAM. Quantized models (int8 ConvRot, fp8) are dequantized and merged with a warning in `info`: their rounding is kept, and with a quantized `model1` the result is quantized again into its format. fp16-fixed files, which store the residual stream scaled down (e.g. x 1/16) to fit fp16, are detected (a scale that leaves the latent embedder otherwise equal) and brought to model1's scale before merging. Mixed fused / split q/k/v files are rejected with a clear error.
- **MOSS Multi-Model Merger:** merges 2–4 MOSS-Image models with TIES, DARE, DARE-TIES, Task Arithmetic, Model Stock or SLERP as a lazy patch, ported from the HaDeS Anima Suite. Accepts the same quantized and fp16-fixed inputs as the Block Merger, bringing every model to the anchor's residual scale.
- **MOSS Model Saver:** saves a MOSS-Image model with its merge / LoRA patches baked in, as `bfloat16`, `float32` or `int8 ConvRot` with the same layout as Comfy-Org's `*_int8_convrot` files (layer linears in int8, int8 attention, the rest in bfloat16). The files load in the stock `Load Diffusion Model` node.
- **MOSS LoRA Extractor:** saves the difference between two MOSS-Image models as a LoRA (truncated SVD per linear layer, full diffs for norms and biases) loadable by the stock LoRA loaders. Accepts quantized and fp16-fixed inputs like the mergers.
- **MOSS LoRA Block Weight:** applies one LoRA with a strength per group of 6 layers, loading every community MOSS LoRA format through ComfyUI's key map; identical to the stock loader at 1.0. No group presets: four community LoRAs act in different layers (`tools/RESULTS.md`).
- **MOSS LoRA Merger** and **MOSS LoRA Resize:** merge two LoRAs into one file or lower a LoRA's rank, with an exact SVD of the factors per layer (fixed rank or an energy target). Any community MOSS LoRA format is read through ComfyUI's key map and written in the model's layout (split q/k/v becomes fused `proj.qkv` on fused files). Source files are never overwritten.
- **MOSS Latent:** empty 128-channel MOSS-Image latent from an aspect ratio and megapixels (1.0 = 1024x1024) or a custom size snapped to 16 px, with width / height outputs and an optional check that the VAE is the 128-channel FLUX.2 one. Square sizes from 768 to 2048 were measured clean at the default shift 5.0, with no need to raise the shift.
- **MOSS Layout Compiler:** compiles an OpenMOSS layout draft into the MOSS-Image prompt with the same validation and byte-identical output as the official `compile_prompt.py`, plus the empty latent and width / height of the draft's canvas. Its info lists multi-line text items with their box size.
- **MOSS KSampler** and **MOSS Sampler Metadata:** a KSampler with the official template settings as defaults, an optional flow shift, optional skip-layer guidance on block 22 (off by default: it did not change text accuracy in tests) and optional decode, identical to the stock graph at the same settings; the metadata node reads the settings actually used from its info.
- **MOSS Suite Telemetry:** reads the info outputs of the other nodes and reports canvas mismatches between layout, latent and sampler, quantized inputs in merges, low-energy LoRAs, settings outside the measured range and multi-line layout text, each with the measurement behind it.
- **Canvas interface:** moss-green styled rows on every node, from the HaDeS Anima Suite widget library with its own palette and icon; works in the classic canvas and Nodes 2.0. Block Merger and LoRA Block Weight get a per-layer bar chart, KSampler and Latent a status line. A *Use standard ComfyUI widgets* setting (and a per-node menu entry) restores the plain widgets, independent of the HaDeS Anima Suite one.
- **Example workflows:** Merge, Save and Telemetry; Layout Poster; LoRA Toolkit. Official Comfy-Org model names with download links; file-writing nodes come muted. Built by `tools/make_examples.py` from the live node definitions and run end to end in ComfyUI.
- **Tests and CI:** `tests/test_moss_suite.py` runs against the real ComfyUI core on a tiny synthetic MOSS-Image model (CPU, seconds): layout compilation and rejections, latent sizes, block / multi merges (ratios, layer groups, fp16-fixed rescale, int8 input), LoRA factors against the core's patch math for split and fused formats, LoRA merger / resize / extractor files loaded back by the core, LoRA block weight groups and telemetry findings. GitHub Actions runs it on the latest ComfyUI.
- **`tools/moss_eval.py`:** phase 0 checks (ethnic bias, SFT vs Base, text and layout) with stock ComfyUI nodes, a `groups` mode that measures which layer groups carry the difference between two models, a `lora` mode that does the same for one LoRA, a `shift` mode for sizes x flow shifts, `slg` and `schedulers` modes, and a `bias_merge` mode that counts the ethnic bias of SFT / Base merges. Results in `tools/RESULTS.md`.
