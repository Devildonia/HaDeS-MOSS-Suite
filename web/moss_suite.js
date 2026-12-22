import { app } from "../../scripts/app.js";
import {
    HADES_FONT,
    HADES_THEME,
    applyNodeFrameStyle,
    createSpectralBannerWidget,
    createSpectralSliderWidget,
    createStyledComboWidget,
    createStyledTextRowWidget,
    createStyledToggleWidget,
    drawRowSurface,
    finalizeHadesNode,
    hideBackingWidget,
    setGlobalClassicUI,
    setWidgetValue,
} from "./moss_widgets.js";
import { createMultiLoraWidget, multiLoraStatus } from "./moss_multilora.js";
import { createLayoutEditorWidget, layoutEditorStatus } from "./moss_layout_editor.js";
import { installImageCompare } from "./moss_image_compare.js";
import { installPromptLibrary } from "./moss_prompt_library.js";
import { api } from "../../scripts/api.js";
// the Dev Tools are in the git repository only (not in the Comfy Registry package): load their report helper when present
let addMeasurementReport = () => {};
try {
    ({ addMeasurementReport } = await import("./moss_dev_tools.js"));
} catch {
    // Registry install: no Dev Tools nodes either
}

// =============================================================================
// HADES MOSS SUITE UI
// =============================================================================
// Every widget of a HaDeS MOSS node gets a styled row from its type (combo, float slider, int / text row, toggle);
// multi-line text keeps ComfyUI's editor. Tooltips come from the Python INPUT_TYPES, where the measurements live.

// Layer groups keep the depth hues of the HaDeS Anima Suite chart; the parts outside the layers are neutral.
const GROUP_COLORS = {
    layers_00_05: "#6d8fd6", layers_06_11: "#5fa3b5", layers_12_17: "#8a84cf", layers_18_23: "#62a88a",
    layers_24_29: "#a786c4", layers_30_35: "#c49a5a", layers_36_41: "#c07a98",
    text_embedder: "#8b93a1", time_modulation: "#7d8a7a", io: "#9a8f80", other_layers: "#8b93a1",
};
const GROUPS = Object.keys(GROUP_COLORS).filter((k) => k.startsWith("layers_"));
const PARTS = ["text_embedder", "time_modulation", "io"];

const SHORT_TAGS = {
    unet_name: "MODEL", lora_name: "LORA", lora_a: "LORA A", lora_b: "LORA B", sampler_name: "SAMPLER", strength_model: "STRENGTH",
    filename_prefix: "FILE", export_filename: "FILE", flow_shift: "SHIFT", aspect_ratio: "ASPECT", megapixels: "MPIX",
    custom_width: "WIDTH", custom_height: "HEIGHT", batch_size: "BATCH", recipe_override: "RECIPE", include_metadata: "METADATA",
    overwrite_existing: "OVERWRITE", dynamic_energy: "ENERGY", target_rank: "RANK", custom_author: "AUTHOR", custom_model_title: "TITLE",
    report_title: "TITLE", time_modulation: "TIME MOD", text_embedder: "TEXT EMB", other_layers: "OTHER",
    clip_name: "TEXT ENC", vae_name: "VAE", weight_dtype: "DTYPE", clip_device: "TE DEVICE", embed_workflow: "WORKFLOW", hashes: "HASHES",
    resolution: "RES", ckpt_name: "MODEL", crop_size: "CROP PX", max_faces: "FACES", tolerance: "TOL",
    reference_size: "REF PX", anypaint_lora: "ANYPAINT",
};

// Text in a slider row next to its tag; the share each merge group carries alone of the SFT -> Base change (tools/RESULTS.md)
const SLIDER_LABELS = {
    layers_00_05: "carries 0.17–0.40", layers_06_11: "carries 0.10–0.28", layers_12_17: "carries 0.11–0.31", layers_18_23: "carries 0.20–0.48",
    layers_24_29: "carries 0.44–0.76", layers_30_35: "carries 0.37–0.65", layers_36_41: "carries 0.17–0.39",
    text_embedder: "carries 0.12–0.32", time_modulation: "carries 0.17–0.31", io: "carries 0.07–0.20",
    flow_shift: "0 = model (5.0)",
};

function tagFor(name) {
    if (SHORT_TAGS[name]) return SHORT_TAGS[name];
    const m = name.match(/^layers_(\d+)_(\d+)$/);
    if (m) return `L${m[1]}–${m[2]}`;
    return name.replace(/_/g, " ").toUpperCase();
}

// Seed + control_after_generate as HaDeS rows; the native widgets stay (hidden) so ComfyUI's control logic and serialization work unchanged.
// Also any other number with its own control_after_generate (Prompt Library's index), tagged with its own name.
function addSeedRows(node, wSeed, wControl, tag = "SEED") {
    hideBackingWidget(wSeed);
    hideBackingWidget(wControl);
    const seedLinked = () => node.getSlotFromWidget(wSeed)?.link != null;
    const origOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        origOnConnectionsChange?.apply(this, arguments);
        this.setDirtyCanvas(true, true);
    };
    node.addCustomWidget(createStyledTextRowWidget(node, wSeed, {
        tag, numeric: true, promptTitle: tag === "SEED" ? "Seed" : wSeed.name, isDisabled: seedLinked,
        disabledText: tag === "SEED" ? "From the linked seed input" : "From the linked input",
    }));
    if (wControl) {
        node.addCustomWidget(createStyledComboWidget(node, wControl, {
            tag: "AFTER RUN", isDisabled: seedLinked,
            tooltip: tag === "SEED"
                ? "<strong>Control after generate</strong><br>fixed, increment, decrement or randomize the seed after each queued run. Inactive while the seed input is linked."
                : `<strong>Control after generate</strong><br>fixed, increment, decrement or randomize ${wSeed.name} after each queued run. Inactive while its input is linked.`,
        }));
    }
}

// Styled rows for every widget, in the node's own order. `sliders` overrides the visual range of FLOAT widgets.
// The MOSS Turbo LoRA node on a sampler's `turbo` input. turboLinked: linked and on (switched off, or at strength 0, the backend
// samples with the node's own settings); turboText: the settings the turbo brings, for the banner.
function turboInput(node) {
    const turboNode = () => {
        const slot = node.inputs?.findIndex((i) => i.name === "turbo") ?? -1;
        return slot >= 0 ? node.getInputNode?.(slot) : null;
    };
    const turboLinked = () => {
        if (node.inputs?.find((i) => i.name === "turbo")?.link == null) return false;
        const t = turboNode();
        return !t || (widget(t, "enabled")?.value !== false && Number(widget(t, "strength")?.value ?? 1) !== 0);
    };
    const turboText = () => {
        const t = turboNode();
        const steps = Number((t && widget(t, "steps")?.value) ?? 0);
        const cfg = Number((t && widget(t, "cfg")?.value) ?? 0);
        const smp = `${(t && widget(t, "sampler_name")?.value) ?? "euler"} / ${(t && widget(t, "scheduler")?.value) ?? "simple"}`;
        // 0 = auto: the backend reads the LoRA file's own settings
        return `TURBO · ${smp} · ${steps > 0 ? steps : "auto"} steps · CFG ${cfg > 0 ? cfg.toFixed(2) : "auto"}`;
    };
    return { turboNode, turboLinked, turboText };
}

// Inputs marked advanced in Python: in Nodes 2.0 the row carries the flag, so the node's "Show advanced inputs" button folds it like
// a stock widget; on the classic canvas, which shows advanced inputs always, an ADVANCED row at the bottom folds them. Both read and
// write node.showAdvanced (saved with the workflow); Comfy.Node.AlwaysShowAdvancedWidgets shows them everywhere.
const alwaysShowAdvanced = () => app.extensionManager?.setting?.get?.("Comfy.Node.AlwaysShowAdvancedWidgets") === true;
const advancedFolded = (node) => !LiteGraph.vueNodesMode && !node.showAdvanced && !alwaysShowAdvanced();

// Nodes 2.0 (WidgetLegacy) reads computedHeight before computeSize; LiteGraph stores it at layout time, so a widget whose height
// changes (rows, boxes) could stay cut to an old one. Always the current computeSize, as MOSS Image Compare (audit ed91888 A12)
function liveHeight(node, widget) {
    Object.defineProperty(widget, "computedHeight", {
        get() { return widget.computeSize(node.size?.[0])[1]; },
        set() {},
        configurable: true,
    });
    return widget;
}

function foldWhenAdvanced(node, cw, backing) {
    if (!backing?.options?.advanced) return cw;
    cw.options = { ...(cw.options || {}), advanced: true };
    cw._hadesAdvanced = true;
    const { computeSize, draw, mouse } = cw;
    cw.computeSize = function (width) { return advancedFolded(node) ? [0, -4] : computeSize.call(this, width); };
    cw.draw = function (...args) {
        if (!advancedFolded(node)) return draw.apply(this, args);
        this._bounds = null;  // no hover or tooltip on a folded row
        this._btnBounds = null;
        this._rowBounds = null;  // sliders hover by their row bounds (audit ed91888 M37)
    };
    if (mouse) cw.mouse = function (...args) { return advancedFolded(node) ? false : mouse.apply(this, args); };
    return cw;
}

function advancedFoldRow(node, count) {
    return {
        name: "hades_advanced_fold",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        _bounds: null,
        _isHovered: false,
        computeSize(width) { return LiteGraph.vueNodesMode || alwaysShowAdvanced() ? [0, -4] : [width, 22]; },
        draw(ctx, n, widgetWidth, y) {
            this._bounds = null;
            if (LiteGraph.vueNodesMode || alwaysShowAdvanced()) return;
            const x = 12, w = widgetWidth - 24, h = 18, rowY = y + 2;
            ctx.save();
            drawRowSurface(ctx, x, rowY, w, h, this._isHovered);
            ctx.font = HADES_FONT.label;
            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(`${n.showAdvanced ? "▾ HIDE" : "▸ SHOW"} ${count} ADVANCED`, x + w / 2, rowY + h / 2 + 0.5);
            ctx.restore();
            this._bounds = { x, y: rowY, w, h };
        },
        mouse(event, pos, n) {
            const b = this._bounds;
            if (!b) return false;
            const inside = pos[0] >= b.x && pos[0] <= b.x + b.w && pos[1] >= b.y && pos[1] <= b.y + b.h;
            if (event.type === "pointermove" || event.type === "mousemove") {
                if (inside !== this._isHovered) { this._isHovered = inside; n.setDirtyCanvas(true, false); }
                return false;
            }
            if ((event.type === "pointerdown" || event.type === "mousedown") && inside) {
                n.showAdvanced = !n.showAdvanced;
                const need = n.computeSize()[1];
                n.setSize([n.size[0], n.showAdvanced ? Math.max(n.size[1], need) : need]);
                n.graph && (n.graph._version = (n.graph._version || 0) + 1);
                n.setDirtyCanvas(true, true);
                return true;
            }
            return false;
        },
    };
}

// decimals a slider rounds to: 2, or as many as its step needs (0.001 -> 3, 0.005 -> 3), so - / + can always move it (audit ed91888 A7)
function sliderDecimals(step) {
    const s = Math.abs(Number(step)) || 0.01;
    return Math.min(6, Math.max(2, Math.ceil(-Math.log10(s) - 1e-9)));
}

function styleWidgets(node, { sliders = {}, colors = {}, dimmed = null, zeroLabels = {} } = {}) {
    let advanced = 0;
    const advancedRow = (cw, backing) => { if (backing?.options?.advanced) advanced++; return foldWhenAdvanced(node, cw, backing); };
    for (const w of [...(node.widgets || [])]) {
        if (w._isHadesBacking || w._isHadesCustom || w.name === "control_after_generate") continue;
        const color = colors[w.name] || GROUP_COLORS[w.name];
        const isDimmed = dimmed ? () => dimmed(w.name) : null;
        const opts = w.options || {};
        const ownControl = w.linkedWidgets?.find((x) => x.name === "control_after_generate");
        if (w.name === "seed" || w.name === "noise_seed") {
            addSeedRows(node, w, ownControl ?? node.widgets.find((x) => x.name === "control_after_generate"));
        } else if (ownControl) {
            addSeedRows(node, w, ownControl, tagFor(w.name));
        } else if (w.type === "combo") {
            hideBackingWidget(w);
            node.addCustomWidget(advancedRow(createStyledComboWidget(node, w, { tag: tagFor(w.name), cleanFileNames: /_name$|_lora$|^lora_[ab]$/.test(w.name), marker: color, isDimmed }), w));
        } else if (w.type === "toggle") {
            hideBackingWidget(w);
            node.addCustomWidget(advancedRow(createStyledToggleWidget(node, w, { tag: tagFor(w.name), label: w.name.replace(/_/g, " "), onText: "ON", offText: "OFF" }), w));
        } else if (w.type === "number" && opts.precision !== 0) {  // FLOAT; the frontend gives INT widgets precision 0
            hideBackingWidget(w);
            const range = sliders[w.name] || [opts.min ?? 0, opts.max ?? 1];
            const step = opts.step2 ?? 0.01;
            node.addCustomWidget(advancedRow(createSpectralSliderWidget(node, w, {
                tag: tagFor(w.name), label: (node.type === "HaDeSMossModelBlockMerger" || !(w.name in GROUP_COLORS)) ? (SLIDER_LABELS[w.name] ?? "") : "",
                color: color || HADES_THEME.accent, marker: color || null,
                min: opts.min ?? -1e9, max: opts.max ?? 1e9, visMin: range[0], visMax: range[1], step, decimals: sliderDecimals(step), defaultVal: w.value, isDimmed,
                zeroLabel: zeroLabels[w.name] ?? null,
            }), w));
        } else if (w.type === "number" || ((w.type === "text" || w.type === "string") && !opts.multiline)) {
            hideBackingWidget(w);
            const numeric = w.type === "number";
            node.addCustomWidget(advancedRow(createStyledTextRowWidget(node, w, {
                tag: tagFor(w.name), numeric, promptTitle: w.name.replace(/_/g, " "), color: HADES_THEME.accent, emptyPlaceholder: "— empty —", isDimmed,
                displayValue: zeroLabels[w.name] ? (v) => (Number(v) === 0 ? zeroLabels[w.name] : v) : null,
            }), w));
        }
    }
    if (advanced) node.addCustomWidget(advancedFoldRow(node, advanced));
}

function banner(node, config) {
    node.addCustomWidget(createSpectralBannerWidget(node, { accentColor: HADES_THEME.accent, ...config }));
}

const widget = (node, name) => node.widgets?.find((w) => w.name === name);
const isLinked = (node, name) => node.inputs?.find((i) => i.widget?.name === name)?.link != null;
const num = (node, name, fallback = 0) => Number(widget(node, name)?.value ?? fallback);

// Bars for the 42 layers (proportional groups) and the three parts, or the per-layer recipe when one is set.
function blockMergerBars(node) {
    const recipe = String(widget(node, "recipe_override")?.value || "").split(",").map((s) => s.trim()).filter(Boolean).map(Number);
    if (recipe.length === 45 && recipe.every((v) => !Number.isNaN(v))) {
        return recipe.map((r, i) => ({ ratio: r, color: i < 42 ? GROUP_COLORS[GROUPS[Math.floor((i * 7) / 42)]] : GROUP_COLORS[PARTS[i - 42]] }));
    }
    const bars = [];
    for (let i = 0; i < 42; i++) {
        const g = GROUPS[Math.floor((i * 7) / 42)];
        bars.push({ ratio: num(node, g, 0.5), color: GROUP_COLORS[g] });
    }
    for (const p of PARTS) bars.push({ ratio: num(node, p, 0.5), color: GROUP_COLORS[p] });
    return bars;
}

function setRatios(node, values) {
    const recipe = widget(node, "recipe_override");
    if (recipe) setWidgetValue(recipe, "", node);
    for (const [name, v] of Object.entries(values)) setWidgetValue(widget(node, name), v, node);
    node.setDirtyCanvas(true, true);
}

const all = (v) => Object.fromEntries([...GROUPS, ...PARTS].map((k) => [k, v]));

const INSTALLERS = {
    HaDeSMossModelBlockMerger(node) {
        banner(node, {
            title: "LAYERS 0–41 · TEXT · TIME · IO",
            getBars: () => blockMergerBars(node),
            actions: [
                { label: "M1", tooltip: "<strong>Model 1</strong><br>Every group and part at 0.0.", onClick: () => setRatios(node, all(0.0)) },
                { label: "50/50", tooltip: "<strong>Even blend</strong><br>Every group and part at 0.5.", onClick: () => setRatios(node, all(0.5)) },
                {
                    label: "24–35 M2",
                    tooltip: "<strong>Layers 24–35 from Model 2</strong><br>The groups that carried most of the SFT → Base change (tools/RESULTS.md); the rest stays Model 1.",
                    onClick: () => setRatios(node, { ...all(0.0), layers_24_29: 1.0, layers_30_35: 1.0 }),
                },
                { label: "M2", tooltip: "<strong>Model 2</strong><br>Every group and part at 1.0.", onClick: () => setRatios(node, all(1.0)) },
            ],
        });
        styleWidgets(node, { sliders: all([0, 1]) });
    },
    HaDeSMossLoraBlockWeight(node) {
        banner(node, {
            title: "LORA STRENGTH PER LAYER GROUP",
            getBars: () => {
                const strength = num(node, "strength_model", 1);
                const vals = [...GROUPS, "other_layers"].map((g) => num(node, g, 1) * strength);
                const top = Math.max(1, ...vals.map(Math.abs));
                return vals.map((v, i) => ({ ratio: Math.abs(v) / top, color: GROUP_COLORS[[...GROUPS, "other_layers"][i]] }));
            },
        });
        styleWidgets(node, { sliders: { ...Object.fromEntries([...GROUPS, "other_layers"].map((g) => [g, [0, 2]])), strength_model: [0, 2] } });
    },
    HaDeSMossMultiLora(node) {
        const list = widget(node, "loras");
        const isEnabled = () => widget(node, "enabled")?.value !== false;
        hideBackingWidget(list);
        banner(node, { title: "MULTI-LORA", getStatusText: () => multiLoraStatus(node, list, isEnabled) });
        styleWidgets(node);
        node.addCustomWidget(liveHeight(node, createMultiLoraWidget(node, list, { groupKeys: GROUPS, groupColors: GROUP_COLORS, isEnabled })));
    },
    HaDeSMossLayoutEditor(node) {
        const draft = widget(node, "draft");
        hideBackingWidget(draft);
        if (draft?.element) draft.element.style.display = "none"; // the multi-line editor is a DOM element; the classic toggle shows the JSON
        banner(node, { title: "LAYOUT EDITOR", getStatusText: () => layoutEditorStatus(draft) });
        node.addCustomWidget(liveHeight(node, createLayoutEditorWidget(node, draft)));
        // the same two buttons for the standard ComfyUI widgets, where the canvas gives way to the draft's JSON: shown only there
        // (marked as backing widgets), never saved with the workflow
        const run = node._hadesDraftRun;
        for (const [label, action] of [["DRAFT LAYOUT", "draftLayout"], ["GENERATE", "generate"]]) {
            const button = node.addWidget("button", label, null, () => run?.[action](), { serialize: false });
            if (button) {
                button.serialize = false;
                hideBackingWidget(button);
            }
        }
        // after a run: the draft_in text (for IMPORT) and the background image the backend saw
        const origOnExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            origOnExecuted?.apply(this, arguments);
            // offered with IMPORT; the DRAFT LAYOUT run's own draft is imported by attachDraftRun from its executed message
            this._hadesDraftIn = message?.draft_in?.[0] ?? null;
            const img = message?.images?.[0];
            this._hadesLayoutBgUrl = img ? api.apiURL(`/view?filename=${encodeURIComponent(img.filename)}&type=${img.type}&subfolder=${encodeURIComponent(img.subfolder || "")}`) : null;
            this.setDirtyCanvas(true, true);
        };
    },
    HaDeSMossKSampler(node, title = "MOSS KSAMPLER", unused = null) {
        // a connected turbo input that is on overrides these in the backend: draw them faded (still editable for when it is off)
        const TURBO_OVERRIDES = new Set(["steps", "cfg", "sampler_name", "scheduler", "slg"]);
        const { turboLinked, turboText } = turboInput(node);
        banner(node, {
            title,
            getStatusText: () => {
                const shift = isLinked(node, "flow_shift") ? " · shift linked" : ` · shift ${num(node, "flow_shift") > 0 ? num(node, "flow_shift") : "model"}`;
                // a connected turbo input overrides steps / CFG / sampler / scheduler / SLG in the backend
                if (turboLinked()) return `${turboText()}${shift}`;
                const from = (name, text) => (isLinked(node, name) ? "linked" : text);
                if (["sampler_name", "scheduler", "steps", "cfg"].every((name) => isLinked(node, name))) return "settings from the linked inputs";
                return `${from("sampler_name", widget(node, "sampler_name")?.value)} / ${from("scheduler", widget(node, "scheduler")?.value)} · ${from("steps", num(node, "steps"))} steps · CFG ${from("cfg", num(node, "cfg").toFixed(1))}`
                    + `${shift}${widget(node, "slg")?.value !== "off" ? " · SLG" : ""}`;
            },
        });
        styleWidgets(node, { sliders: { cfg: [1, 8], denoise: [0, 1], flow_shift: [0, 12] }, dimmed: (name) => (TURBO_OVERRIDES.has(name) && turboLinked()) || (unused?.(name) ?? false) });
    },
    HaDeSMossFaceDetailer(node) {
        // a connected turbo input that is on brings its own steps, CFG, sampler and scheduler: steps and CFG drawn faded
        const TURBO_OVERRIDES = new Set(["steps", "cfg"]);
        const { turboLinked, turboText } = turboInput(node);
        banner(node, {
            title: "FACE DETAILER · FIND · REDRAW",
            getStatusText: () => {
                const t = widget(node, "target")?.value;
                const dn = `${t && t !== "face" ? ` · ${t}` : ""} · denoise ${num(node, "denoise").toFixed(2)}`;
                if (turboLinked()) return `${turboText()}${dn}`;
                return `euler / simple · ${num(node, "steps")} steps · CFG ${num(node, "cfg").toFixed(2)}${dn}`;
            },
        });
        styleWidgets(node, { sliders: { denoise: [0, 1], crop_factor: [1, 4] }, dimmed: (name) => TURBO_OVERRIDES.has(name) && turboLinked() });
    },
    HaDeSMossAnyPaint(node) {
        // as the Face Detailer: a connected turbo input that is on brings its own steps and CFG (drawn faded); crop_factor and
        // feather only work with crop_size on
        const TURBO_OVERRIDES = new Set(["steps", "cfg"]);
        const { turboLinked, turboText } = turboInput(node);
        banner(node, {
            title: "ANYPAINT · INPAINT · OUTPAINT",
            getStatusText: () => {
                const crop = num(node, "crop_size");
                const mode = crop > 0 ? ` · crop ${crop}` : "";
                if (turboLinked()) return `${turboText()}${mode}`;
                return `euler / simple · ${num(node, "steps")} steps · CFG ${num(node, "cfg").toFixed(2)}${mode}`;
            },
        });
        styleWidgets(node, {
            sliders: { lora_strength: [0, 2] }, zeroLabels: { crop_size: "off (whole canvas)" },
            dimmed: (name) => (TURBO_OVERRIDES.has(name) && turboLinked())
                || (["crop_factor", "feather"].includes(name) && num(node, "crop_size") === 0),
        });
    },
    HaDeSMossImageCompare(node) {
        banner(node, { title: "IMAGE COMPARE · A | B · WHAT CHANGED", getStatusText: () => `changed: a channel off by more than ${num(node, "threshold")} / 255` });
        styleWidgets(node);
        installImageCompare(node);
    },
    HaDeSMossPromptLibrary(node) {
        banner(node, { title: "PROMPT LIBRARY · LOAD" });
        styleWidgets(node, { dimmed: (name) => name === "name" && widget(node, "select")?.value !== "name" });
        installPromptLibrary(node);
    },
    // same rows as the KSampler: a turbo that is on draws steps / CFG / sampler / scheduler / SLG faded
    HaDeSMossCompareSampler(node) {
        INSTALLERS.HaDeSMossKSampler(node, "COMPARE SAMPLER · A B C D", (name) => name === "blind_seed" && widget(node, "blind")?.value !== true);
    },
    HaDeSMossPromptEnhancer(node) {
        const mode = () => widget(node, "mode")?.value;
        // rows the current mode does not use: the canvas only matters for layout, sampling settings not for "as written"
        const UNUSED = { caption: new Set(["width", "height"]), detailed: new Set(["width", "height"]),
            "as written": new Set(["width", "height", "temperature", "seed", "max_tokens"]) };
        const imageLinked = () => node.inputs?.find((i) => i.name === "image")?.link != null;
        banner(node, {
            title: "MOSS PROMPT ENHANCER",
            getStatusText: () => {
                const m = mode();
                const fmt = widget(node, "edit_format")?.value;
                const edit = fmt && fmt !== "off" ? ` · EDIT ${fmt}` : "";
                const st = widget(node, "style")?.value;
                const style = !st || st === "off" ? "" : st === "random" ? " · random style from the seed" : ` · ${st}`;
                if (m === "as written") return `AS WRITTEN · plain prompt box, no generation${style}${edit}`;
                const ideaEmpty = !String(widget(node, "idea")?.value ?? "").trim();
                const what = m === "layout" ? `LAYOUT · ${num(node, "width")} × ${num(node, "height")}`
                    : m === "detailed" ? (ideaEmpty && !imageLinked() ? "DETAILED · random prompt from the seed" : "DETAILED") : "CAPTION";
                return `${what} · temp ${num(node, "temperature").toFixed(2)}${imageLinked() ? " · + image" : ""}${style}${edit} · MOSS text encoder`;
            },
        });
        styleWidgets(node, {
            sliders: { temperature: [0, 1.5], edit_megapixels: [0.25, 4] },
            // a random style reads the seed, even in "as written"
            dimmed: (name) => ((UNUSED[mode()]?.has(name) ?? false) && !(name === "seed" && widget(node, "style")?.value === "random"))
                || (name === "edit_megapixels" && (widget(node, "edit_format")?.value ?? "off") === "off"),
        });
    },
    HaDeSMossLatent(node) {
        // editing custom_width / custom_height (or linking them) means a custom size: switch the combo so the backend uses them
        const aspectW = widget(node, "aspect_ratio");
        const toCustom = () => { if (aspectW && aspectW.value !== "custom") { aspectW.value = "custom"; aspectW.callback?.(aspectW.value); node.setDirtyCanvas(true, true); } };
        for (const name of ["custom_width", "custom_height"]) {
            const w = widget(node, name);
            if (!w) continue;
            const orig = w.callback;
            w.callback = function () { const r = orig?.apply(this, arguments); toCustom(); return r; };
        }
        const origConn = node.onConnectionsChange;
        node.onConnectionsChange = function (type, slot, connected) {
            const r = origConn?.apply(this, arguments);
            const input = type === 1 ? this.inputs?.[slot] : null;  // 1 = input side
            if (connected && input && ["custom_width", "custom_height"].includes(input.widget?.name ?? input.name)) toCustom();
            return r;
        };
        banner(node, {
            title: "MOSS LATENT",
            getStatusText: () => {
                const aspect = widget(node, "aspect_ratio")?.value;
                const seed = ` · seed ${widget(node, "seed")?.value ?? 0}`;
                if (isLinked(node, "custom_width") || isLinked(node, "custom_height")) return `size from the linked inputs${seed}`;
                if (aspect === "custom") return `${num(node, "custom_width")} × ${num(node, "custom_height")} · custom${seed}`;
                const [aw, ah] = String(aspect).split(":").map(Number);
                const unit = Math.sqrt((num(node, "megapixels", 1) * 1024 * 1024) / (aw * ah));
                const snap = (v) => Math.max(16, Math.round(v / 16) * 16);
                return `${snap(aw * unit)} × ${snap(ah * unit)} · ${aspect}${seed}`;
            },
        });
        const custom = () => widget(node, "aspect_ratio")?.value === "custom";
        styleWidgets(node, { sliders: { megapixels: [0.25, 4] },
            dimmed: (name) => (["custom_width", "custom_height"].includes(name) && !custom()) || (name === "megapixels" && custom()) });
    },
};

// Nodes without a specific installer: title banner and styled rows.
const GENERIC = {
    HaDeSMossMultiModelMerger: { title: "MULTI-MODEL MERGE", sliders: { density: [0, 1], scale: [0, 2], weight_1: [0, 2], weight_2: [0, 2], weight_3: [0, 2], weight_4: [0, 2] } },
    HaDeSMossLoader: { title: "MOSS LOADER · MODEL · TEXT ENCODER · VAE" },
    HaDeSMossModelSaver: { title: "MODEL SAVER" },
    HaDeSMossImageSaver: { title: "IMAGE SAVER · A1111 METADATA" },
    HaDeSMossCompareSheet: { title: "COMPARE SHEET · A B C D" },
    HaDeSMossTextCheck: { title: "TEXT CHECK · READ · COMPARE" },
    HaDeSMossLoraExtractor: { title: "LORA EXTRACTOR" },
    HaDeSMossLoraMerger: { title: "LORA MERGER", sliders: { weight_a: [0, 2], weight_b: [0, 2], dynamic_energy: [0, 1] } },
    HaDeSMossLoraResize: { title: "LORA RESIZE", sliders: { dynamic_energy: [0, 1] } },
    HaDeSMossMetadataReader: { title: "METADATA READER · LORA · MODEL" },
    HaDeSMossLayoutCompiler: { title: "LAYOUT COMPILER" },
    HaDeSMossSamplerMetadata: { title: "SAMPLER METADATA" },
    HaDeSMossTurbo: { title: "TURBO LORA", sliders: { strength: [0, 2], cfg: [0, 6] }, zeroLabels: { steps: "auto (from the file)", cfg: "auto" } },
    HaDeSMossDraftPreview: { title: "DRAFT PREVIEW · QUICK LOOK" },
    HaDeSMossPromptSave: { title: "PROMPT SAVE · LIBRARY" },
    HaDeSMossStoryboardSplit: { title: "STORYBOARD SPLIT · PANELS" },
    HaDeSMossBackgroundKey: { title: "BACKGROUND KEY · TRANSPARENT PNG" },
    HaDeSMossSuiteTelemetry: { title: "SUITE TELEMETRY" },
    HaDeSMossDepthMap: { title: "DEPTH MAP · DEPTH ANYTHING V2" },
    HaDeSMossControl: { title: "CONTROL · COLOR / DEPTH", sliders: { strength: [0, 2], start_percent: [0, 1], end_percent: [0, 1], blur: [0, 32] } },
};
// rows the node's current choice does not use, drawn faded (still editable for when the choice changes)
const DARE = new Set(["DARE", "DARE-TIES"]);
const UNUSED_ROWS = {
    HaDeSMossModelSaver: (node, name) => {
        const p = String(widget(node, "precision")?.value ?? "");
        return (name.startsWith("hms_") && !p.startsWith("HMS")) || (name === "rounding" && p !== "bfloat16")
            || (["custom_author", "custom_model_title"].includes(name) && widget(node, "include_metadata")?.value === false);
    },
    HaDeSMossControl: (node, name) => ["colors", "blur"].includes(name) && widget(node, "color_mode")?.value !== "flat regions",
    HaDeSMossMultiModelMerger: (node, name) => {
        const m = widget(node, "method")?.value;
        if (name === "seed") return !DARE.has(m);
        if (name === "density") return !["TIES", "DARE-TIES", "DARE"].includes(m);
        if (name === "scale") return m === "Model Stock" || m === "SLERP";
        if (/^weight_\d$/.test(name)) return m === "Model Stock" || (m === "SLERP" && ["weight_3", "weight_4"].includes(name));
        return false;
    },
    HaDeSMossCompareSheet: (node, name) => name === "blind_seed" && widget(node, "blind")?.value !== true,
    HaDeSMossBackgroundKey: (node, name) => name === "margin" && widget(node, "crop")?.value === false,
};

for (const [cls, { title, sliders = {}, zeroLabels = {} }] of Object.entries(GENERIC)) {
    INSTALLERS[cls] = (node) => {
        banner(node, { title });
        const unused = UNUSED_ROWS[cls];
        styleWidgets(node, { sliders, zeroLabels, dimmed: unused ? (name) => unused(node, name) : null });
    };
}

for (const [cls, title] of Object.entries({ HaDeSMossLayoutRegions: "LAYOUT REGIONS · DEV TOOLS", HaDeSMossImageAudit: "IMAGE AUDIT · DEV TOOLS" })) {
    INSTALLERS[cls] = (node) => {
        banner(node, { title });
        styleWidgets(node, { sliders: { difference_gain: [0, 16], change_threshold: [0, 32] } });
        addMeasurementReport(node);
    };
}

app.registerExtension({
    name: "HaDeS.MOSSSuiteUI",
    settings: [
        {
            id: "HaDeS.MOSS.ClassicUI",
            category: ["HaDeS MOSS Suite", "Appearance", "Classic widgets"],
            name: "Use standard ComfyUI widgets on HaDeS MOSS nodes",
            type: "boolean",
            defaultValue: false,
            tooltip: "Hides the HaDeS canvas widgets and shows the plain ComfyUI inputs on every HaDeS MOSS node.",
            onChange(value) {
                setGlobalClassicUI(Boolean(value));
            },
        },
    ],
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const install = INSTALLERS[nodeData.name];
        if (!install) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            origOnNodeCreated?.apply(this, arguments);
            this.serialize_widgets = true;
            applyNodeFrameStyle(this);
            install(this);
            finalizeHadesNode(this, 380);
            // room for the draft editor; a saved size wins when a workflow is loaded
            if (nodeData.name === "HaDeSMossLayoutCompiler") this.setSize([460, Math.max(this.size[1], 520)]);
            // room for the idea and negative text boxes
            if (nodeData.name === "HaDeSMossPromptEnhancer") this.setSize([440, Math.max(this.size[1], 620)]);
            // room for the box canvas
            if (nodeData.name === "HaDeSMossLayoutEditor") { this.size[0] = 520; this.setSize([520, this.computeSize()[1]]); }
            // room for the slider view
            if (nodeData.name === "HaDeSMossImageCompare") this.setSize([480, Math.max(this.size[1], 420)]);
        };
    },
});
