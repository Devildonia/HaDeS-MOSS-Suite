import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

function setup() {
    const app = { graph: { _nodes: [] } };
    const context = vm.createContext({ app, window: { addEventListener() {} }, Image: class {}, setTimeout });
    const source = readFileSync(new URL("../web/moss_widgets.js", import.meta.url), "utf8")
        .replace('import { app } from "../../scripts/app.js";', "")
        .replace(/^export /gm, "")
        .replace('new URL("./icon.png", import.meta.url).href', '"icon.png"');
    vm.runInContext(source, context);
    const node = (type, flags = {}) => ({ type, flags, size: [400, 200],
        computeSize: () => [400, 200], setSize() {}, setDirtyCanvas() {} });
    return { app, context, node };
}

test("global classic override preserves individual preferences", () => {
    const { app, context, node } = setup();
    const classic = node("HaDeSMossLatent", { classic_ui: true });
    const styled = node("HaDeSMossKSampler");
    app.graph._nodes = [classic, styled];
    context.setGlobalClassicUI(true);
    context.setGlobalClassicUI(false);
    assert.equal(classic.flags.classic_ui, true);
    assert.equal(context.isNodeClassicUI(classic), true);
    assert.equal(context.isNodeClassicUI(styled), false);
});

test("global switch leaves other HaDeS suites untouched", () => {
    const { app, context, node } = setup();
    const other = node("HaDeSAnimaLoader", { classic_ui: true });
    other._hadesCustomWidgets = [];
    other._hasHadesFrameStyle = true;
    other.setSize = () => assert.fail("MOSS resized another suite's node");
    app.graph._nodes = [other];
    context.setGlobalClassicUI(true);
    context.setGlobalClassicUI(false);
    assert.equal(other.flags.classic_ui, true);
});

test("dev reports reserve layout height, wrap text and do not serialize measured output", () => {
    const report = { inputEl: { style: {} }, options: {} };
    let oldCalls = 0, repaints = 0;
    const node = { onExecuted() { oldCalls++; }, setDirtyCanvas() { repaints++; } };
    const context = vm.createContext({ app: {}, ComfyWidgets: { STRING: () => ({ widget: report }) } });
    const source = readFileSync(new URL("../web/moss_dev_tools.js", import.meta.url), "utf8")
        .replace(/^import .*;\r?\n/gm, "").replace(/^export /gm, "");
    vm.runInContext(source, context);
    context.addMeasurementReport(node);
    assert.equal(report.options.getMinHeight(), 180);
    assert.equal(report.inputEl.style.minHeight, "0");
    assert.equal(report.inputEl.style.overflowWrap, "anywhere");
    assert.equal(report.inputEl.style.overflow, "auto");
    assert.equal(report.inputEl.readOnly, true);
    assert.equal(report.options.read_only, true);
    assert.equal(report.options.serialize, false);
    assert.equal(report.serializeValue(), undefined);
    node.onExecuted({ text: ["first", "second"] });
    assert.equal(report.value, "first\nsecond");
    node.onExecuted({});
    assert.equal(report.value, "");
    assert.equal(oldCalls, 2);
    assert.equal(repaints, 2);
});

test("measurement reports stay visible through standard / HaDeS widget toggles", () => {
    const { context, node } = setup();
    const report = { name: "measurement_report", inputEl: { style: {} }, options: {}, _isHadesCustom: true,
        hidden: false, computeSize: () => [380, 180] };
    const banner = { computeSize: () => [380, 28], draw() {} };
    const target = node("HaDeSMossImageAudit");
    target._hadesCustomWidgets = [banner, report];
    target.widgets = [report];
    context.ComfyWidgets = { STRING: () => ({ widget: report }) };
    const source = readFileSync(new URL("../web/moss_dev_tools.js", import.meta.url), "utf8")
        .replace(/^import .*;\r?\n/gm, "").replace(/^export /gm, "");
    vm.runInContext(source, context);
    context.addMeasurementReport(target);
    context.setNodeClassicUI(target, true, true);
    assert.equal(banner.hidden, true);
    assert.equal(report.hidden, false);
    assert.equal(report.computeSize()[1], 180);
    context.setNodeClassicUI(target, false, true);
    assert.equal(banner.hidden, false);
    assert.equal(report.hidden, false);
    assert.equal(report.options.read_only, true);
});

test("style switch keeps native output previews visible", () => {
    const { context, node } = setup();
    const target = node("HaDeSMossImageSaver");
    target.widgets = [];
    target.addCustomWidget = function (widget) { this.widgets.push(widget); return widget; };
    context.applyNodeFrameStyle(target);
    const banner = { name: "hades_banner_test", computeSize: () => [380, 28], draw() {} };
    const preview = { name: "image", computeSize: () => [380, 180], draw() {} };
    target.addCustomWidget(banner);
    target.addCustomWidget(preview);
    context.setNodeClassicUI(target, true, true);
    assert.equal(banner.hidden, true);
    assert.equal(preview.hidden, undefined);
    assert.equal(preview.computeSize()[1], 180);
    assert.equal(preview._isHadesCustom, undefined);
    context.setNodeClassicUI(target, false, true);
    assert.equal(preview.hidden, undefined);
});

test("layout editor picks the smallest box under the pointer, so a full-canvas box does not hide the others", () => {
    const source = readFileSync(new URL("../web/moss_layout_editor.js", import.meta.url), "utf8");
    const fn = source.match(/export function pickBox[\s\S]*?\n}\r?\n/)[0].replace("export ", "");
    const pickBox = vm.runInNewContext(`(${fn.replace("function pickBox", "function")})`);
    const background = [0, 0, 1024, 1024], moon = [700, 100, 900, 300];
    assert.equal(pickBox([moon, background], 800, 200), 0);  // the background drawn on top of the moon
    assert.equal(pickBox([background, moon], 800, 200), 1);
    assert.equal(pickBox([moon, background], 50, 900), 1);   // where only the background is
    assert.equal(pickBox([moon, background], 2000, 2000), -1);
    assert.equal(pickBox([[0, 0, 10, 10], [0, 0, 10, 10]], 5, 5), 1);  // equal sizes: the topmost
});

test("a value picked in a HaDeS widget reaches node.onWidgetChanged, so the frontend clears a missing model's red frame", () => {
    const { context, node } = setup();
    const n = node("HaDeSMossLoader");
    const calls = [];
    n.onWidgetChanged = (name, value, old, widget) => calls.push([name, value, old, widget]);
    const w = { name: "unet_name", value: "moss_image_base_bf16.safetensors", callback() {} };
    context.setWidgetValue(w, "mossImage_base_bf16.safetensors", n);
    assert.equal(w.value, "mossImage_base_bf16.safetensors");
    assert.deepEqual(calls, [["unet_name", "mossImage_base_bf16.safetensors", "moss_image_base_bf16.safetensors", w]]);
});

test("Nodes 2.0: a styled row carries its backing input's slot key, so a dropped link connects (YouTube report 2026-11-22)", () => {
    const { context } = setup();
    const made = [];
    context.document = { createElement: () => { const el = { dataset: {}, style: {}, remove() { row.children.splice(row.children.indexOf(el), 1); } }; made.push(el); return el; } };
    const row = { children: [], appendChild(el) { this.children.push(el); }, querySelector() { return this.children.find((c) => c.dataset.hadesDrop) ?? null; } };
    const canvasEl = { closest: (sel) => (sel === ".lg-node-widget" ? row : null) };
    const node = { id: 7, inputs: [{ name: "clip" }, { name: "idea", widget: { name: "idea" } }, { name: "width", widget: { name: "width" } }] };
    context.markVueDropTarget(canvasEl, node, { name: "width" });
    assert.equal(row.children.length, 1);
    assert.equal(row.children[0].dataset.slotKey, "7-in-2");
    assert.equal(row.children[0].style.display, "none");
    context.markVueDropTarget(canvasEl, node, { name: "width" }); // redraws reuse the marker
    assert.equal(made.length, 1);
    context.markVueDropTarget(canvasEl, node, { name: "gone" }); // no input behind the row: no marker
    assert.equal(row.children.length, 0);
});

test("a size saved in the standard view survives a reload; a taller HaDeS size does not grow a standard node", () => {
    const { context } = setup();
    const node = (size, loaded) => ({ size: [...size], _hadesLoadedSize: loaded, setSize(s) { this.size = [...s]; } });
    const big = node([380, 216], [500, 400]);
    context.keepLoadedSize(big);
    assert.deepEqual(big.size, [500, 400]);
    const small = node([380, 216], [300, 100]);  // smaller than the widgets need: the minimum wins
    context.keepLoadedSize(small);
    assert.deepEqual(small.size, [380, 216]);
    const hadesSaved = node([380, 216], null);  // saved in the HaDeS style: no size to keep
    context.keepLoadedSize(hadesSaved);
    assert.deepEqual(hadesSaved.size, [380, 216]);
});

function layoutQueue() {
    const source = readFileSync(new URL("../web/moss_layout_editor.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const start = source.indexOf("export const draftWaiters"), end = source.indexOf("export function attachDraftRun");
    const timers = [];
    const ctx = vm.createContext({
        setTimeout: (fn, ms) => { timers.push({ fn, ms, live: true }); return timers.length; },
        clearTimeout: (t) => { if (t && timers[t - 1]) timers[t - 1].live = false; },
    });
    vm.runInContext("let hookedApi = null;\n" + source.slice(start, end).replace(/^export /gm, "").replace("let hookedApi = null;\n", "")
        + "\nthis.draftWaiters = draftWaiters; this.hookDraftQueue = hookDraftQueue; this.waitForDraft = waitForDraft;", ctx);
    let n = 0;
    const api = { queuePrompt: async (number, data, options) => ({ prompt_id: `p${++n}` }) };
    return { ctx, api, timers };
}

test("two DRAFT LAYOUT editors share one queue hook and each gets its own request (audit 0.9.9 M7)", async () => {
    const { ctx, api } = layoutQueue();
    const orig = api.queuePrompt;
    ctx.hookDraftQueue(api);
    const hooked = api.queuePrompt;
    assert.notEqual(hooked, orig);
    ctx.hookDraftQueue(api);  // a second editor: no second wrapper around the first
    assert.equal(api.queuePrompt, hooked);
    const got = [];
    ctx.waitForDraft("3", (id) => got.push(["3", id]));
    ctx.waitForDraft("7", (id) => got.push(["7", id]));
    await api.queuePrompt(0, {}, { partialExecutionTargets: ["7"] });
    await api.queuePrompt(0, {}, { partialExecutionTargets: ["12:3"] });  // a node inside a subgraph
    await api.queuePrompt(0, {}, {});  // an ordinary run: no editor waits for it
    assert.deepEqual(got, [["7", "p1"], ["3", "p2"]]);
    assert.equal(ctx.draftWaiters.size, 0);
});

test("a DRAFT LAYOUT request that never reaches the queue stops waiting after 15 s", async () => {
    const { ctx, api, timers } = layoutQueue();
    ctx.hookDraftQueue(api);
    const got = [];
    ctx.waitForDraft("3", (id) => got.push(id));
    assert.equal(timers.at(-1).ms, 15000);
    timers.at(-1).fn();
    assert.equal(ctx.draftWaiters.size, 0);
    await api.queuePrompt(0, {}, { partialExecutionTargets: ["3"] });
    assert.deepEqual(got, []);
    ctx.waitForDraft("3", (id) => got.push(id));  // asked again: the older timer does not drop the new wait
    timers[0].fn();
    assert.equal(ctx.draftWaiters.size, 1);
});

test("Multi-LoRA's few-step badge is read again after a failure and after a minute (audit 0.9.9 B2)", async () => {
    const source = readFileSync(new URL("../web/moss_multilora.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const code = source.slice(source.indexOf("const fewStepCache"), source.indexOf("// ---- searchable LoRA picker"));
    let now = 1000, answer = { ok: false }, calls = 0;
    const api = { fetchApi: async () => { calls++; return answer.ok ? { ok: true, json: async () => answer.meta } : { ok: false, status: 500 }; } };
    const ctx = vm.createContext({ api, Date: { now: () => now } });
    vm.runInContext(code.replaceAll("export function", "function") + "\nthis.fewStepSteps = fewStepSteps; this.fewStepCfg = fewStepCfg;", ctx);
    const node = { setDirtyCanvas() {} };
    const settle = () => new Promise((r) => setImmediate(r));
    assert.equal(ctx.fewStepSteps("t.safetensors", node), null);
    await settle();
    assert.equal(calls, 1);
    assert.equal(ctx.fewStepSteps("t.safetensors", node), null);  // a failed read is kept for 10 s only
    assert.equal(calls, 1);
    now += 10001;
    answer = { ok: true, meta: { settings: "8 steps, CFG 1, euler / simple" } };
    ctx.fewStepSteps("t.safetensors", node);
    await settle();
    assert.equal(calls, 2);
    assert.equal(ctx.fewStepSteps("t.safetensors", node), 8);
    assert.equal(ctx.fewStepCfg("t.safetensors"), 1);
    // audit 1.0.4 B4: a few-step LoRA made for CFG above 1 gets its badge and its CFG; an ordinary 30-step recipe does not
    answer = { ok: true, meta: { settings: "8 steps, euler / simple, CFG 2, shift 9" } };
    ctx.fewStepSteps("f.safetensors", node);
    await settle();
    assert.equal(ctx.fewStepSteps("f.safetensors", node), 8);
    assert.equal(ctx.fewStepCfg("f.safetensors"), 2);
    answer = { ok: true, meta: { settings: "30 steps, CFG 4" } };
    ctx.fewStepSteps("o.safetensors", node);
    await settle();
    assert.equal(ctx.fewStepSteps("o.safetensors", node), null);
    calls -= 2;
    answer = { ok: true, meta: { settings: "a style LoRA" } };  // the file replaced under the same name
    now += 30000;
    assert.equal(ctx.fewStepSteps("t.safetensors", node), 8);  // still within the minute
    now += 30001;
    assert.equal(ctx.fewStepSteps("t.safetensors", node), 8);  // read again; the old answer meanwhile
    await settle();
    assert.equal(calls, 3);
    assert.equal(ctx.fewStepSteps("t.safetensors", node), null);
});

test("the MOSS tooltip listeners are added when HaDeS Anima Suite has set its own flag (2026-12-07)", () => {
    const added = [];
    const window = { _hadesTooltipGlobalInit: true, addEventListener: (type) => added.push(type) };
    const context = vm.createContext({ app: { graph: { _nodes: [] } }, window, Image: class {}, setTimeout });
    const source = readFileSync(new URL("../web/moss_widgets.js", import.meta.url), "utf8")
        .replace('import { app } from "../../scripts/app.js";', "")
        .replace(/^export /gm, "")
        .replace('new URL("./icon.png", import.meta.url).href', '"icon.png"');
    vm.runInContext(source, context);
    assert.deepEqual(added.sort(), ["pointerdown", "pointermove", "wheel"]);
});

test("a long list opens scrolled to the value already chosen (2026-12-07)", async () => {
    const { context } = setup();
    const entries = Array.from({ length: 300 }, (_, i) => ({ textContent: `style ${i}`, offsetTop: i * 16, offsetHeight: 16, style: {} }));
    const root = { isConnected: true, clientHeight: 600, scrollHeight: 300 * 16, scrollTop: 0, querySelectorAll: () => entries };
    context.scrollMenuToValue({ root }, "style 280");
    assert.equal(entries[280].style.outline.startsWith("1px solid"), true);
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(root.scrollTop, 280 * 16 - (600 - 16) / 2);
    context.scrollMenuToValue({ root: { ...root, scrollTop: 0 } }, "not in the list");  // nothing to mark: no error
});

test("a turbo input that is on is read the same way by the KSampler and the Face Detailer (2026-12-08)", () => {
    const src = readFileSync(new URL("../web/moss_suite.js", import.meta.url), "utf8");
    const start = src.indexOf("function turboInput(node)");
    const end = src.indexOf("\nfunction styleWidgets", start);
    assert.ok(start > 0 && end > start, "turboInput not found in moss_suite.js");
    const context = vm.createContext({});
    vm.runInContext("const widget = (node, name) => node.widgets?.find((w) => w.name === name);\n" + src.slice(start, end)
        + "\nthis.turboInput = turboInput;", context);
    const w = (name, value) => ({ name, value });
    const turbo = { widgets: [w("steps", 8), w("cfg", 1), w("sampler_name", "euler"), w("scheduler", "simple"), w("strength", 1), w("enabled", true)] };
    const sampler = { inputs: [{ name: "image", link: 1 }, { name: "turbo", link: 7 }], getInputNode: (slot) => (slot === 1 ? turbo : null) };
    const t = context.turboInput(sampler);
    assert.equal(t.turboLinked(), true);
    assert.equal(t.turboText(), "TURBO · euler / simple · 8 steps · CFG 1.00");
    turbo.widgets[5].value = false;  // switched off: the node's own settings are used
    assert.equal(t.turboLinked(), false);
    turbo.widgets[5].value = true;
    turbo.widgets[4].value = 0;  // strength 0 applies nothing
    assert.equal(t.turboLinked(), false);
    sampler.inputs[1].link = null;  // unplugged
    assert.equal(t.turboLinked(), false);
});

test("MOSS AnyPaint fades steps / CFG under a turbo that is on, as the Face Detailer, and the crop rows while crop is off (2026-12-18)", () => {
    const src = readFileSync(new URL("../web/moss_suite.js", import.meta.url), "utf8");
    const start = src.indexOf("    HaDeSMossAnyPaint(node) {");
    const end = src.indexOf("    HaDeSMossImageCompare(node) {", start);
    assert.ok(start > 0 && end > start, "AnyPaint installer not found in moss_suite.js");
    const body = src.slice(start, end);
    assert.match(body, /turboInput\(node\)/);
    assert.match(body, /new Set\(\["steps", "cfg"\]\)/);
    assert.match(body, /\["crop_factor", "feather"\]\.includes\(name\) && num\(node, "crop_size"\) === 0/);
    // a generic entry would replace this installer (the GENERIC loop runs after INSTALLERS is built)
    assert.ok(!/HaDeSMossAnyPaint: \{ title/.test(src), "AnyPaint must not be in GENERIC too");
});

test("MOSS Image Compare: the viewer stays in every view, repaints in Nodes 2.0, and follows a run (2026-12-08)", () => {
    // seen on the 8189: the viewer was hidden with the standard widgets (it was taken for a HaDeS decoration), and in Nodes 2.0 the
    // mode buttons changed the state but the widget's own canvas was not repainted
    const src = readFileSync(new URL("../web/moss_image_compare.js", import.meta.url), "utf8")
        .replace(/^import .*$/gm, "")
        .replace(/^export /gm, "");
    const report = { options: {}, value: "" };
    const context = vm.createContext({
        api: { apiURL: (u) => u }, app: {}, Image: class { constructor() { this.complete = true; this.naturalWidth = 1152; this.naturalHeight = 1536; } },
        ComfyWidgets: { STRING: () => ({ widget: report }) },
        HADES_FONT: {}, HADES_THEME: {}, drawRoundedRect() {},
    });
    vm.runInContext(src + "\nthis.installImageCompare = installImageCompare; this.viewFrame = viewFrame; this.REST = REST;", context);
    const node = { size: [480, 420], widgets: [], _hadesCustomWidgets: [], computeSize: () => [480, 900], setSize(s) { this.size = s; },
        setDirtyCanvas() {} };
    node.addCustomWidget = (w) => { node.widgets.push(w); node._hadesCustomWidgets.push(w); return w; };
    context.installImageCompare(node);
    const view = node.widgets.find((w) => w.name === "hades_image_compare");
    assert.ok(view);
    assert.equal(node._hadesCustomWidgets.includes(view), false);  // not hidden by the standard-widgets switch
    assert.equal(report.options.read_only, true);
    assert.equal(report.serialize, false);
    let repaints = 0;
    view.triggerDraw = () => { repaints += 1; };
    const img = (n) => [{ filename: n, type: "temp", subfolder: "" }];
    node.onExecuted({ a_images: img("a.png"), b_images: img("b.png"), diff_images: img("d.png"), box: [[10, 20, 300, 420]], text: ["figures"] });
    assert.equal(report.value, "figures");
    assert.equal(view.state.pairs[0].box[2], 300);
    assert.ok(repaints > 0);
    // a batch: every pair reaches the viewer, ◀ / ▶ step through them (audit 1.0.6 M3)
    const two = (p) => [img(`${p}0.png`)[0], img(`${p}1.png`)[0]];
    node.onExecuted({ a_images: two("a"), b_images: two("b"), diff_images: two("d"), box: [null, [1, 2, 3, 4]], text: ["figures"] });
    assert.equal(view.state.pairs.length, 2);
    view._zones = [{ kind: "next", x: 0, y: 0, w: 30, h: 20 }];
    assert.equal(view.mouse({ type: "pointerdown" }, [10, 10], node), true);
    assert.equal(view.state.pair, 1);
    assert.equal(view.mouse({ type: "pointerdown" }, [10, 10], node), true);
    assert.equal(view.state.pair, 0);  // wraps round
    view._zones = [{ kind: "prev", x: 0, y: 0, w: 30, h: 20 }];
    view.mouse({ type: "pointerdown" }, [10, 10], node);
    assert.equal(view.state.pair, 1);
    assert.equal(view.state.pairs[1].b, "/view?filename=b1.png&type=temp&subfolder=");
    view._zones = [{ kind: "mode", mode: "zoom", x: 0, y: 0, w: 100, h: 20 }];
    const before = repaints;
    assert.equal(view.mouse({ type: "pointerdown" }, [50, 10], node), true);
    assert.equal(view.state.mode, "zoom");
    assert.ok(repaints > before);  // Nodes 2.0 repaints the widget's canvas only on triggerDraw
    // over the image the slider is at the pointer's x; anywhere else on the node, or out of it, it rests: A whole, so every
    // move sets it afresh and a fast pass never leaves it behind (2026-12-08: the node's margin left of the image showed B whole)
    view.state.mode = "slider";
    view._zones = [{ kind: "view", x: 12, y: 100, w: 456, h: 608, f: { x: 12, y: 100, w: 456, h: 608 } }];
    node.onMouseMove({}, [126, 300]);
    assert.equal(view.state.split, 0.25);
    node.onMouseMove({}, [354, 20]);  // over the node's title / buttons, above the image: at rest
    assert.equal(view.state.split, null);
    node.onMouseMove({}, [354, 300]);
    assert.equal(view.state.split, 0.75);
    node.onMouseMove({}, [4, 300]);  // the node's margin left of the image: at rest, not B whole
    assert.equal(view.state.split, null);
    node.onMouseMove({}, [126, 300]);
    node.onMouseLeave();  // out of the node: at rest
    assert.equal(view.state.split, null);
    assert.equal(context.REST, 1);  // at rest: A whole
    const f = context.viewFrame(480, 0, 1152, 1536);
    assert.equal(Math.round(f.w), 456);  // as wide as the node
    assert.equal(context.viewFrame(480, 0, 300, 3000).h, 720);  // a tall image is capped at 720 px
});

test("advanced inputs fold: classic canvas behind the ADVANCED row, Nodes 2.0 behind its own button, saved in showAdvanced (2026-12-10)", () => {
    const source = readFileSync(new URL("../web/moss_suite.js", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const start = source.indexOf("const alwaysShowAdvanced");
    const end = source.indexOf("function styleWidgets(");
    assert.ok(start > 0 && end > start);
    let always = false;
    const ctx = {
        LiteGraph: { vueNodesMode: false },
        app: { extensionManager: { setting: { get: (k) => (k === "Comfy.Node.AlwaysShowAdvancedWidgets" ? always : undefined) } } },
        drawRowSurface: () => {}, HADES_FONT: { label: "" }, HADES_THEME: { textMuted: "" },
    };
    vm.runInNewContext(source.slice(start, end) + "\nthis.foldWhenAdvanced = foldWhenAdvanced; this.advancedFoldRow = advancedFoldRow;", ctx);
    const node = { size: [380, 300], showAdvanced: false, setSize(s) { this.size = s; }, setDirtyCanvas() {}, computeSize() { return [380, 200]; } };
    const draws = [];
    const row = () => ({ options: {}, computeSize: () => [380, 28], draw() { draws.push(1); }, mouse: () => true });
    const plain = ctx.foldWhenAdvanced(node, row(), { options: {} });
    const adv = ctx.foldWhenAdvanced(node, row(), { options: { advanced: true } });
    assert.equal(plain.computeSize(380)[1], 28);
    assert.equal(adv.options.advanced, true);  // Nodes 2.0 folds the row with its own button
    assert.equal(adv.computeSize(380)[1], -4);  // classic canvas, folded
    adv.draw(); assert.equal(draws.length, 0);
    assert.equal(adv.mouse(), false);
    node.showAdvanced = true;
    assert.equal(adv.computeSize(380)[1], 28);
    node.showAdvanced = false; always = true;
    assert.equal(adv.computeSize(380)[1], 28);  // Comfy.Node.AlwaysShowAdvancedWidgets
    always = false; ctx.LiteGraph.vueNodesMode = true;
    assert.equal(adv.computeSize(380)[1], 28);  // Vue decides there, from options.advanced
    const fold = ctx.advancedFoldRow(node, 2);
    assert.equal(fold.computeSize(380)[1], -4);  // no ADVANCED row in Nodes 2.0
    ctx.LiteGraph.vueNodesMode = false;
    assert.equal(fold.computeSize(380)[1], 22);
    fold.draw({ save() {}, restore() {}, fillText() {} }, node, 380, 0);
    assert.equal(fold.mouse({ type: "pointerdown" }, [100, 10], node), true);
    assert.equal(node.showAdvanced, true);
    assert.equal(fold.mouse({ type: "pointerdown" }, [100, 10], node), true);
    assert.equal(node.showAdvanced, false);
    assert.equal(node.size[1], 200);  // folding shrinks the node back to its rows
});

test("a Python tooltip is escaped before it is shown as HTML (audit ed91888 M36)", () => {
    const { context } = setup();
    assert.equal(context.escapeTooltip('size <= 2048 & "x"'), "size &lt;= 2048 &amp; &quot;x&quot;");
});

test("slider decimals follow the input's step: 0.001 shows three (audit ed91888 A7)", () => {
    const source = readFileSync(new URL("../web/moss_suite.js", import.meta.url), "utf8");
    const body = source.match(/function sliderDecimals\(step\) \{[\s\S]*?\n\}/)[0];
    const sliderDecimals = vm.runInNewContext(`(${body.replace("function sliderDecimals", "function")})`);
    assert.equal(sliderDecimals(0.01), 2);
    assert.equal(sliderDecimals(0.001), 3);
    assert.equal(sliderDecimals(0.05), 2);
    assert.equal(sliderDecimals(1), 2);
});

function promptLibrary() {
    const { context } = setup();
    context.api = { addEventListener() {} };
    context.setTimeout = () => 0;
    const source = readFileSync(new URL("../web/moss_prompt_library.js", import.meta.url), "utf8").replace(/\r\n/g, "\n")
        .replace(/^import .*;\n/gm, "").replace(/^export /gm, "");
    vm.runInContext(source, context);
    return context;
}

test("prompt library: search, move and the entry the node loads", () => {
    const c = promptLibrary();
    const entries = [{ name: "Fox", prompt: "in the snow" }, { name: "Harbour", prompt: "at night", negative: "snow" }, { name: "Night train", prompt: "x" }];
    assert.deepEqual([...c.searchEntries(entries, "snow")], [0, 1]);
    assert.deepEqual([...c.searchEntries(entries, " NIGHT train ")], [2]);
    assert.equal(c.searchEntries(entries, "").length, 3);
    assert.equal(c.moveEntry(entries, 0, 99), 2);
    assert.deepEqual(entries.map((e) => e.name), ["Harbour", "Night train", "Fox"]);
    assert.equal(c.moveEntry(entries, 2, -5), 0);
    const names = ["a", "B", "c"];
    assert.equal(c.pickedIndex(names, "index", 4, ""), 1);
    assert.equal(c.pickedIndex(names, "name", 0, " b "), 1);
    assert.equal(c.pickedIndex(names, "name", 0, "z"), null);
    assert.equal(c.pickedIndex(names, "random", 1, ""), null);
    assert.equal(c.pickedIndex(names, "index", 2 ** 60, ""), null);
    assert.equal(c.pickedIndex([], "index", 0, ""), null);
    const info = { names, recipes: [false, true, false] };
    assert.equal(c.statusLine(info, "index", 1, ""), "3 prompts · #1 B · recipe");
    assert.equal(c.statusLine(info, "name", 0, "z"), "3 prompts · no entry with that name");
    assert.equal(c.statusLine(info, "index", 1, "", true), "3 prompts · entry from the linked input");
    assert.equal(c.statusLine({ error: "gone" }), "gone");
    assert.equal(c.namedIn('[{"name":"MOSS\\\\turbo.safetensors"}]', "MOSS\\turbo.safetensors"), true);
    assert.equal(c.namedIn("other.safetensors", "turbo.safetensors"), false);
});

test("prompt library: the status row sits under the library's row and saves nothing with the workflow", () => {
    const c = promptLibrary();
    const input = (name, value) => ({ name, value, options: {}, computeSize: () => [200, 20], draw() {} });
    const lib = input("library", "a.json");
    const node = { widgets: [lib, input("select", "index"), input("index", 0), input("name", ""),
        { name: "hades_combo_library", _hadesBackingWidget: lib }, { name: "hades_combo_select" }], size: [400, 200], setDirtyCanvas() {},
        addCustomWidget(w) { this.widgets.push(w); return w; },
        addWidget(type, name, value, callback, options) { const w = { type, name, value, callback, options }; this.widgets.push(w); return w; } };
    c.installPromptLibrary(node);
    assert.deepEqual(node.widgets.map((w) => w.name), ["library", "select", "index", "name", "hades_combo_library",
        "hades_prompt_library_status", "hades_combo_select", "OPEN"]);
    for (const w of node.widgets.filter((x) => ["hades_prompt_library_status", "OPEN"].includes(x.name))) {
        assert.equal(w.serialize, false);
        assert.equal(w.options.serialize, false);
    }
    assert.equal(node.widgets.at(-1)._isHadesBacking, true); // shown only with the standard ComfyUI widgets
});

test("a row whose input is linked stays drawn and says so (frontend 1.59 drew it blank)", () => {
    const { context } = setup();
    context.LiteGraph = {};
    const texts = [], own = [];
    const ctx = new Proxy({ measureText: (s) => ({ width: s.length * 6 }), fillText: (s) => texts.push(s) },
        { get: (o, k) => o[k] ?? (() => {}), set: () => true });
    const backing = { name: "steps" };
    const row = { name: "hades_text_steps", _hadesBackingWidget: backing, _hadesTag: "STEPS", computeSize: () => [200, 28], draw() { own.push(1); } };
    let link = null;
    const node = { flags: {}, widgets: [], addCustomWidget(w) { this.widgets.push(w); return w; }, setDirtyCanvas() {}, arrange() {},
        getSlotFromWidget: (w) => (w === backing ? { link } : undefined) };
    vm.runInContext("enableNodeHeaderIcon = () => {};", context);
    context.applyNodeFrameStyle(node);
    node.addCustomWidget(row);
    row.connectionSuppressed = true; // as the frontend does on every draw
    assert.equal(row.connectionSuppressed, false);
    row.draw(ctx, node, 380, 0, 28);
    assert.equal(own.length, 1);
    link = 7;
    row.draw(ctx, node, 380, 0, 28);
    assert.equal(own.length, 1);
    assert.deepEqual(texts, ["STEPS", "from the linked input"]);
    // audit a3f2d25: no click on a linked row (M5), nothing drawn when its advanced row is folded (A2)
    let clicks = 0, height = 28;
    const other = { name: "hades_slider_cfg", _hadesBackingWidget: backing, computeSize: () => [200, height], draw() { own.push(2); }, mouse() { clicks++; return true; } };
    node.addCustomWidget(other);
    assert.equal(other.mouse({ type: "pointerdown" }, [50, 10], node), false);
    height = -4;
    other.draw(ctx, node, 380, 0, 28);
    assert.equal(texts.length, 2);
    assert.equal(own.at(-1), 2);
    link = null;
    assert.equal(other.mouse({ type: "pointerdown" }, [50, 10], node), true);
    assert.equal(clicks, 1);
});

test("prompt library: the window keeps its keys wherever the focus is (audit a3f2d25 A1)", () => {
    const c = promptLibrary();
    const page = new EventTarget();
    const seen = [], done = [];
    const release = c.holdKeys(page, { onEscape: () => done.push("close"), onSave: () => done.push("save") });
    page.addEventListener("keydown", (e) => seen.push(e.key)); // ComfyUI's shortcuts
    const press = (key, more = {}) => {
        const e = Object.assign(new Event("keydown", { cancelable: true }), { key, ...more });
        let stopped = false;
        e.stopPropagation = () => { stopped = true; };
        page.dispatchEvent(e);
        return [stopped, e.defaultPrevented];
    };
    assert.deepEqual(press("m"), [true, false]);
    assert.deepEqual(press("Escape"), [true, true]);
    assert.deepEqual(press("s", { ctrlKey: true }), [true, true]);
    assert.deepEqual(done, ["close", "save"]);
    release();
    assert.deepEqual(press("m"), [false, false]);
    assert.equal(c.newName("HaDeS MOSS sample recipes.json"), "my HaDeS MOSS sample recipes");
    assert.equal(c.newName("sub/list.txt"), "list");
});

test("prompt library: an older or a removed node's answer opens no window (audit a3f2d25 M6)", async () => {
    const c = promptLibrary();
    const answers = [];
    c.api.fetchApi = (path) => (path.includes("names=1") ? new Promise(() => {}) : new Promise((ok) => answers.push(() => ok({ ok: true, json: async () => ({ entries: [] }) }))));
    let built = 0;
    c.window = {};
    c.document = { createElement() { built++; throw new Error("window built"); } };
    const lib = { name: "library", value: "a.json", options: {} };
    const node = { widgets: [lib], size: [400, 200], setDirtyCanvas() {}, addCustomWidget(w) { this.widgets.push(w); return w; },
        addWidget(type, name, value, callback, options) { const w = { type, name, value, callback, options }; this.widgets.push(w); return w; } };
    c.installPromptLibrary(node);
    const open = node.widgets.at(-1).callback;
    const settle = () => new Promise((r) => setTimeout(r, 5));
    open(); open();
    answers[0](); await settle();
    assert.equal(built, 0); // the first click's answer: a later click took its place
    node.onRemoved();
    answers[1](); await settle();
    assert.equal(built, 0); // the node is gone
});

test("MOSS tooltips show only on MOSS nodes, in both views (2026-12-23)", () => {
    const source = readFileSync(new URL("../web/moss_widgets.js", import.meta.url), "utf8")
        .replace('import { app } from "../../scripts/app.js";', "")
        .replace(/^export /gm, "")
        .replace('new URL("./icon.png", import.meta.url).href', '"icon.png"');
    const bounds = { x: 0, y: 0, w: 200, h: 22 };
    const shown = (type, vueNodesMode, field, widget) => {
        const moves = [], made = [], canvas = {};
        const app = { canvas: { canvas, node_over: { type, pos: [0, 0], widgets: [widget] }, graph_mouse: [50, 10] } };
        const window = { addEventListener: (event, fn) => { if (event === "pointermove") moves.push(fn); } };
        const document = { body: { appendChild() {} }, createElement: () => { const el = { style: {} }; made.push(el); return el; } };
        vm.runInContext(source, vm.createContext({ app, window, document, LiteGraph: { vueNodesMode }, Image: class {}, setTimeout,
            requestAnimationFrame: (fn) => fn() }));
        assert.equal(moves.length, 1);
        moves[0]({ target: vueNodesMode ? { [field]: widget } : canvas, offsetX: 50, offsetY: 10, clientX: 50, clientY: 10 });
        return made.some((el) => el.style.display === "block");
    };
    for (const widget of [{ tooltip: "row", _bounds: bounds }, { _btnBounds: [{ ...bounds, tooltip: "button" }] }]) {
        assert.equal(shown("HaDeSMossKSampler", false, "", widget), true);
        assert.equal(shown("HaDeSAnimaKSampler", false, "", widget), false);
        assert.equal(shown("HaDeSMossKSampler", true, "_hadesMossWidget", widget), true);
        assert.equal(shown("HaDeSAnimaKSampler", true, "_hadesWidget", widget), false);
    }
});

test("in Nodes 2.0 a MOSS row marks its canvas with a name Anima does not read (2026-12-23)", () => {
    const { context } = setup();
    context.LiteGraph = { vueNodesMode: true };
    context.app.canvas = { canvas: {} };
    context.markVueDropTarget = () => {};
    const widget = { draw() {} }, el = {};
    context.wrapVueWidgetDraw(widget);
    widget.draw({ canvas: el }, {}, 200, 0, 22);
    assert.equal(el._hadesMossWidget, widget);
    assert.equal(el._hadesWidget, undefined);
});
