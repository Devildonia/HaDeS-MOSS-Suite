import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { HADES_FONT, HADES_THEME, drawRoundedRect, drawRowSurface, hideBackingWidget, setWidgetValue } from "./moss_widgets.js";

// =============================================================================
// MOSS PROMPT LIBRARY: the line under the library's name, and the window that shows and edits the library
// =============================================================================
// The files are read and written by the Suite's own route on this ComfyUI (moss_prompt_server.py). An entry's `rest` (the fields the
// window does not edit) goes back as it came, and seeds travel as text: they can be larger than a JavaScript number holds.

const ROUTE = "/hades_moss/prompts";
const RECIPE_FIELDS = ["seed", "width", "height", "steps", "cfg", "sampler_name", "scheduler", "denoise", "flow_shift"];
const RECIPE_DEFAULTS = { seed: "0", width: 1024, height: 1024, steps: 25, cfg: 2.5, sampler_name: "er_sde", scheduler: "simple", denoise: 1, flow_shift: 0 };
const isLibrary = (name) => /\.(json|txt)$/i.test(String(name ?? ""));

// ---- plain functions (tests/test_moss_widgets.mjs) ----
// positions of the entries that hold every word typed, in their name, prompt or negative
export function searchEntries(entries, text) {
    const words = String(text ?? "").toLowerCase().split(/\s+/).filter(Boolean);
    const out = [];
    entries.forEach((e, i) => {
        const hay = `${e.name}\n${e.prompt}\n${e.negative ?? ""}`.toLowerCase();
        if (words.every((w) => hay.includes(w))) out.push(i);
    });
    return out;
}

// moves entries[from] to position `to` (kept inside the list); the new position
export function moveEntry(entries, from, to) {
    const at = Math.max(0, Math.min(entries.length - 1, Math.trunc(Number(to)) || 0));
    if (from !== at) entries.splice(at, 0, ...entries.splice(from, 1));
    return at;
}

// the position the node loads, as moss_prompt_nodes.pick does; null when only Python can tell (random, a number past 2^53)
export function pickedIndex(names, select, index, name) {
    if (!names.length) return null;
    if (select === "name") {
        const want = String(name ?? "").trim().toLowerCase();
        const at = want ? names.findIndex((n) => n.trim().toLowerCase() === want) : -1;
        return at < 0 ? null : at;
    }
    if (select !== "index") return null;
    const i = Number(index);
    return Number.isSafeInteger(i) && i >= 0 ? i % names.length : null;
}

export function statusLine(info, select, index, name, linked = false) {
    if (!info) return "reading the library…";
    if (info.error) return info.error;
    const { names, recipes } = info;
    const count = `${names.length} prompt${names.length === 1 ? "" : "s"}`;
    if (!names.length) return count;
    if (linked) return `${count} · entry from the linked input`;
    if (select === "random") return `${count} · random, drawn with index`;
    const at = pickedIndex(names, select, index, name);
    if (at === null) return select === "name" ? `${count} · ${String(name ?? "").trim() ? "no entry with that name" : "write a name"}` : count;
    return `${count} · #${at} ${names[at]}${recipes[at] ? " · recipe" : ""}`;
}

// whether a file name is written anywhere in the values of the open workflow (its loader, a Multi-LoRA row, a turbo node)
export function namedIn(workflowText, file) {
    const base = String(file ?? "").replace(/\\/g, "/").split("/").pop();
    return Boolean(base) && workflowText.includes(base);
}

// the name offered for the copy of a read-only library; a read-only .json is the Suite's sample, whose name a copy cannot take
export function newName(library) {
    const base = String(library).replace(/^.*[\\/]/, "");
    return (/\.json$/i.test(base) ? "my " : "") + base.replace(/\.(json|txt)$/i, "");
}

// ---- the server ----
async function request(path, options) {
    const res = await api.fetchApi(path, options);
    let data = null;
    try { data = await res.json(); } catch { /* not this route's answer */ }
    if (!res.ok || !data) {
        const err = new Error(data?.error ?? (res.status === 404 ? "restart ComfyUI: the Suite was updated while it ran" : `the server answered ${res.status}`));
        err.reason = data?.reason;
        throw err;
    }
    return data;
}

const libraries = new Map(); // library -> { info, stale, busy }: the names shown on the nodes
function libraryInfo(library, onReady) {
    let c = libraries.get(library);
    if (!c) libraries.set(library, c = { info: null, stale: true, busy: null });
    if (c.stale && !c.busy) {
        c.stale = false;
        c.busy = request(`${ROUTE}?names=1&library=${encodeURIComponent(library)}`)
            .then((d) => { c.info = { names: d.names, recipes: d.recipes }; }, (e) => { c.info = { error: e.message }; })
            .finally(() => { c.busy = null; for (const f of listeners) f(); });
    }
    return c.info;
}
const listeners = new Set(); // repaint of every Prompt Library node
export function libraryChanged() {
    for (const c of libraries.values()) c.stale = true;
    for (const f of listeners) f();
}

// ---- the node ----
const widget = (node, name) => node.widgets?.find((w) => w.name === name);

export function installPromptLibrary(node) {
    const lib = widget(node, "library");
    const linked = () => ["library", "select", "index", "name"].some((n) => node.inputs?.find((i) => i.widget?.name === n)?.link != null);
    const status = () => {
        if (!isLibrary(lib?.value)) return "no library yet: MOSS Prompt Save makes one";
        return statusLine(libraryInfo(lib.value), widget(node, "select")?.value, widget(node, "index")?.value, widget(node, "name")?.value, linked());
    };
    const open = () => { if (isLibrary(lib?.value)) openLibrary(node); };

    const row = {
        name: "hades_prompt_library_status",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        tooltip: "OPEN: read, choose, edit, add, move and delete the prompts of this library.",
        _button: null,
        _bounds: null,
        computeSize(width) { return [width, 28]; },
        draw(ctx, n, width, y) {
            const x = 12, w = width - 24, h = 24, bw = 52;
            ctx.save();
            drawRowSurface(ctx, x, y + 2, w, h);
            this._bounds = { x, y: y + 2, w, h };  // where the tooltip shows
            const b = this._button = { x: x + w - bw - 4, y: y + 6, w: bw, h: 16 };
            ctx.beginPath();
            ctx.rect(x + 9, y + 2, b.x - x - 15, h);
            ctx.save();
            ctx.clip();
            ctx.font = HADES_FONT.small;
            ctx.fillStyle = HADES_THEME.textSecondary;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(status(), x + 9, y + 2 + h / 2 + 0.5);
            ctx.restore();
            drawRoundedRect(ctx, b.x, b.y, b.w, b.h, 3);
            ctx.fillStyle = `${HADES_THEME.accent}26`;
            ctx.fill();
            ctx.strokeStyle = HADES_THEME.borderActive;
            ctx.stroke();
            ctx.font = HADES_FONT.label;
            ctx.fillStyle = HADES_THEME.textPrimary;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("OPEN", b.x + b.w / 2, b.y + b.h / 2 + 0.5);
            ctx.restore();
        },
        mouse(event, pos) {
            const b = this._button;
            if (!b || (event.type !== "pointerdown" && event.type !== "mousedown")) return false;
            if (pos[0] < b.x || pos[0] > b.x + b.w || pos[1] < b.y - 4 || pos[1] > b.y + b.h + 4) return false;
            open();
            return true;
        },
    };
    node.addCustomWidget(row);
    // under the library's row: only the drawn rows move, the inputs saved with the workflow keep their order
    const list = node.widgets, from = list.indexOf(row), at = list.findIndex((w) => w._hadesBackingWidget === lib);
    if (at >= 0 && from > at) list.splice(at + 1, 0, ...list.splice(from, 1));

    // the same line as a button, for the standard ComfyUI widgets: shown only there, never saved with the workflow
    const button = node.addWidget("button", "OPEN", null, open, { serialize: false });
    if (button) {
        button.serialize = false;
        hideBackingWidget(button);
    }
    const repaint = () => {
        if (button) button.label = `OPEN · ${status()}`;
        node.setDirtyCanvas?.(true, true);
    };
    for (const name of ["library", "select", "index", "name"]) {
        const w = widget(node, name);
        if (!w) continue;
        const orig = w.callback;
        w.callback = function () { const r = orig?.apply(this, arguments); repaint(); return r; };
    }
    const origConfigure = node.onConfigure;
    node.onConfigure = function () { const r = origConfigure?.apply(this, arguments); setTimeout(repaint, 0); return r; };
    const origConnections = node.onConnectionsChange;
    node.onConnectionsChange = function () { const r = origConnections?.apply(this, arguments); setTimeout(repaint, 0); return r; };
    listeners.add(repaint);
    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        listeners.delete(repaint);
        if (opening?.node === node) opening = null;  // its library is still being read: no window for a node that is gone
        if (dialog?.node === node) dialog.close(true);
        return origRemoved?.apply(this, arguments);
    };
    setTimeout(repaint, 0);
}

// a run may have added prompts (MOSS Prompt Save)
api.addEventListener?.("execution_success", libraryChanged);

// ---- the window ----
let dialog = null;
let opening = null; // the click on OPEN whose library is being read; an older or a removed node's answer opens nothing

function h(tag, style = {}, props = {}, ...children) {
    const el = document.createElement(tag);
    Object.assign(el.style, style);
    Object.assign(el, props);
    el.append(...children.filter((c) => c != null));
    return el;
}

const T = HADES_THEME;
const FIELD = { background: T.bgControl, color: T.textPrimary, border: `1px solid ${T.borderSubtle}`, borderRadius: "4px", padding: "6px 8px",
    outline: "none", font: "13px Inter, system-ui, 'Segoe UI', sans-serif", boxSizing: "border-box", width: "100%", minWidth: "0" };
const caption = (text) => h("div", { font: HADES_FONT.label, letterSpacing: "0.6px", color: T.textMuted, margin: "0 0 4px" }, { textContent: text.toUpperCase() });
const button = (text, onclick, title = "", strong = false) => h("button", {
    background: strong ? `${T.accent}26` : T.bgControl, color: T.textPrimary, border: `1px solid ${strong ? T.borderActive : T.borderSubtle}`,
    borderRadius: "4px", padding: "6px 12px", cursor: "pointer", font: "600 11px Inter, system-ui, 'Segoe UI', sans-serif", whiteSpace: "nowrap",
}, { textContent: text, onclick, title, type: "button" });
const enable = (b, on) => { b.disabled = !on; b.style.opacity = on ? "1" : "0.4"; b.style.cursor = on ? "pointer" : "default"; };

// every node of the workflow, those inside subgraphs too
function workflowNodes() {
    const out = [];
    const seen = new Set();
    const walk = (graph) => {
        if (!graph || seen.has(graph)) return;
        seen.add(graph);
        for (const n of graph._nodes ?? graph.nodes ?? []) {
            out.push(n);
            walk(n.subgraph);
        }
    };
    walk(app.graph?.rootGraph ?? app.graph);
    return out;
}

function workflowText() {
    return workflowNodes().flatMap((n) => n.widgets ?? []).map((w) => w.value).filter((v) => typeof v === "string").join("\n");
}

// While the window is open its keys are its own, wherever the focus is: a click on a prompt leaves it on the page, where ComfyUI's
// shortcuts (m: Model Library, Ctrl+S: save the workflow, paste) used to run behind the window (audit a3f2d25 A1). Listens on
// window in the capture phase, before ComfyUI's own listeners; typing in a field is not affected. Returns the function that stops it.
export function holdKeys(target, { onEscape, onSave }) {
    const onKey = (e) => {
        e.stopPropagation();
        if (e.type !== "keydown") return;
        if (e.key === "Escape") { e.preventDefault(); onEscape(); }
        else if ((e.ctrlKey || e.metaKey) && String(e.key).toLowerCase() === "s") { e.preventDefault(); onSave(); }
    };
    const events = ["keydown", "keyup", "keypress", "paste", "copy", "cut"];
    for (const ev of events) target.addEventListener(ev, onKey, { capture: true });
    return () => { for (const ev of events) target.removeEventListener(ev, onKey, { capture: true }); };
}

async function openLibrary(node) {
    if (dialog && !dialog.close()) return;
    const libWidget = widget(node, "library");
    let library = libWidget.value;
    let data;
    const mine = opening = { node };
    try {
        data = await request(`${ROUTE}?library=${encodeURIComponent(library)}`);
        if (opening !== mine) return;
    } catch (e) {
        if (opening !== mine) return;
        app.extensionManager?.toast?.add?.({ severity: "error", summary: "MOSS Prompt Library", detail: e.message, life: 8000 });
        return;
    }
    opening = null;
    let entries = data.entries;
    const linkedEntry = () => ["select", "index"].some((n) => node.inputs?.find((i) => i.widget?.name === n)?.link != null);
    const loaded = pickedIndex(entries.map((e) => e.name), widget(node, "select")?.value, widget(node, "index")?.value, widget(node, "name")?.value);
    // the entry the node loads by its number: when the list is saved in another order, the number follows it
    let followed = widget(node, "select")?.value === "index" && !linkedEntry() && loaded !== null && Number(widget(node, "index").value) < entries.length
        ? entries[loaded] : null;
    let current = entries[loaded ?? 0] ?? null;
    let dirty = false;
    let busy = false;
    let closed = false;

    const overlay = h("div", { position: "fixed", inset: "0", zIndex: 9999, background: "#000a", display: "flex", alignItems: "center", justifyContent: "center" });
    const box = h("div", { width: "min(1180px, 94vw)", height: "min(800px, 90vh)", display: "flex", flexDirection: "column", background: T.bgNode,
        border: `1px solid ${T.borderActive}`, borderRadius: "8px", boxShadow: "0 12px 40px #000c", color: T.textPrimary, font: FIELD.font, overflow: "hidden" });
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-label", "MOSS Prompt Library");
    box.setAttribute("aria-modal", "true");
    box.style.outline = "none";
    box.tabIndex = -1;  // a click on its empty parts keeps the focus inside
    overlay.append(box);

    const title = h("div", { font: "600 13px Inter, system-ui, 'Segoe UI', sans-serif", flex: "1", minWidth: "0", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" });
    const head = h("div", { display: "flex", alignItems: "center", gap: "10px", padding: "10px 14px", borderBottom: `1px solid ${T.borderSubtle}` },
        {}, title, button("CLOSE", () => close(), "Esc"));

    const search = h("input", { ...FIELD }, { type: "search", placeholder: "Search the names and prompts" });
    const list = h("div", { flex: "1", overflowY: "auto", minHeight: "0", marginTop: "8px" });
    list.setAttribute("role", "listbox");
    const add = button("+ ADD PROMPT", () => {
        const e = { name: freeName("new prompt"), prompt: "", negative: "", recipe: null, rest: "{}" };
        entries.splice(current ? entries.indexOf(current) + 1 : entries.length, 0, e);
        current = e;
        search.value = "";
        touch();
        show();
        fields.prompt.focus();
    }, "A new entry after the selected one");
    const left = h("div", { width: "38%", minWidth: "220px", display: "flex", flexDirection: "column", padding: "12px", borderRight: `1px solid ${T.borderSubtle}`, boxSizing: "border-box" },
        {}, search, list, h("div", { marginTop: "8px" }, {}, add));

    const fields = {
        name: h("input", { ...FIELD }, { type: "text" }),
        prompt: h("textarea", { ...FIELD, flex: "1", minHeight: "120px", resize: "none", lineHeight: "1.5" }),
        negative: h("textarea", { ...FIELD, height: "58px", resize: "vertical", lineHeight: "1.4" }),
    };
    for (const [key, el] of Object.entries(fields)) {
        el.setAttribute("aria-label", key);
        el.addEventListener("input", () => {
            if (!current) return;
            current[key] = el.value;
            touch();
            paintRow(current);
        });
    }
    const position = h("input", { ...FIELD, width: "74px" }, { type: "number", min: "0", title: "Its number in the list: write another to move it" });
    position.setAttribute("aria-label", "position");
    const move = (to) => {
        if (!current) return;
        const from = entries.indexOf(current);
        if (moveEntry(entries, from, to) !== from) touch();
        show();
    };
    position.addEventListener("change", () => move(position.value));
    const up = button("↑", () => move(entries.indexOf(current) - 1), "Move up");
    const down = button("↓", () => move(entries.indexOf(current) + 1), "Move down");
    const remove = button("DELETE", () => {
        if (!current) return;
        const at = entries.indexOf(current);
        entries.splice(at, 1);
        current = entries[Math.min(at, entries.length - 1)] ?? null;
        touch();
        show();
    }, "Taken out of the list; the file changes when you save");
    const recipeBox = h("div", {});
    const right = h("div", { flex: "1", minWidth: "0", display: "flex", flexDirection: "column", gap: "10px", padding: "12px 14px", overflowY: "auto" }, {},
        h("div", { display: "flex", gap: "8px", alignItems: "flex-end" }, {},
            h("div", {}, {}, caption("number"), position), h("div", { flex: "1", minWidth: "0" }, {}, caption("name"), fields.name), up, down, remove),
        h("div", { flex: "1", display: "flex", flexDirection: "column", minHeight: "150px" }, {}, caption("prompt"), fields.prompt),
        h("div", {}, {}, caption("negative"), fields.negative), recipeBox);

    const message = h("div", { flex: "1", minWidth: "0", font: "12px Inter, system-ui, 'Segoe UI', sans-serif", color: T.textSecondary });
    message.setAttribute("role", "status");
    const saveAs = h("input", { ...FIELD, width: "220px", display: "none" }, { type: "text", value: newName(library) });
    saveAs.setAttribute("aria-label", "name of the new library");
    const save = button("SAVE", () => store(), "Ctrl+S");
    const use = button("USE THIS PROMPT", () => choose(), "The node loads this entry", true);
    const extra = h("div", { display: "flex", gap: "8px" });
    const foot = h("div", { display: "flex", alignItems: "center", gap: "8px", padding: "10px 14px", borderTop: `1px solid ${T.borderSubtle}` }, {}, message, extra, saveAs, save, use);
    box.append(head, h("div", { flex: "1", display: "flex", minHeight: "0" }, {}, left, right), foot);

    // ---- what is on screen ----
    const rows = new Map(); // entry -> its row
    const freeName = (base) => {
        const taken = new Set(entries.map((e) => e.name.toLowerCase()));
        let name = base;
        for (let n = 2; taken.has(name.toLowerCase()); n++) name = `${base} (${n})`;
        return name;
    };
    const say = (text, color = T.textSecondary, ...buttons) => { message.textContent = text; message.style.color = color; extra.replaceChildren(...buttons); };
    const hint = () => say(data.editable ? (dirty ? "Changes not saved yet." : "")
        : "Read only: what you change is saved as a new library in models/moss_prompts, with the name on the right.");
    const paintHead = () => {
        title.textContent = `${library} · ${entries.length} prompt${entries.length === 1 ? "" : "s"}${dirty ? " · not saved" : ""}`;
        enable(save, dirty && !busy);
        enable(use, Boolean(current) && !busy && !linkedEntry());
        use.textContent = dirty ? "SAVE AND USE" : "USE THIS PROMPT";
        use.title = linkedEntry() ? "The entry comes from a linked input" : "The node loads this entry";
        saveAs.style.display = data.editable || !dirty ? "none" : "";
    };
    const touch = () => { dirty = true; hint(); paintHead(); };
    function paintRow(e) {
        const row = rows.get(e);
        if (!row) return;
        const on = e === current;
        row.setAttribute("aria-selected", String(on));
        row.style.background = on ? `${T.accent}26` : "transparent";
        row.style.borderColor = on ? T.borderActive : "transparent";
        const [first, second] = row.children;
        first.textContent = `#${entries.indexOf(e)}  ${e.name || "(no name)"}${e.recipe ? "  · recipe" : ""}`;
        second.textContent = e.prompt.slice(0, 160).replace(/\s+/g, " ") || "(no prompt yet)";
    }
    function paintList() {
        rows.clear();
        const found = searchEntries(entries, search.value);
        list.replaceChildren(...found.map((i) => {
            const e = entries[i];
            const clip = { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" };
            const row = h("div", { padding: "6px 8px", border: "1px solid transparent", borderRadius: "4px", cursor: "pointer" }, {
                onclick: () => { const old = current; current = e; paintRow(old); paintRow(e); paintEntry(); paintHead(); },
                ondblclick: () => { if (!dirty) choose(); },
            }, h("div", { ...clip, fontWeight: "600", fontSize: "12.5px" }), h("div", { ...clip, color: T.textMuted, fontSize: "11.5px" }));
            row.setAttribute("role", "option");
            row.tabIndex = -1;
            row.style.outline = "none";
            rows.set(e, row);
            paintRow(e);
            return row;
        }));
        if (!found.length) list.append(h("div", { color: T.textMuted, padding: "8px" }, { textContent: entries.length ? "Nothing found." : "No prompts yet." }));
    }
    function paintRecipe() {
        const r = current?.recipe;
        if (!current) return recipeBox.replaceChildren();
        if (!r) {
            return recipeBox.replaceChildren(caption("recipe"), h("div", { display: "flex", alignItems: "center", gap: "10px", color: T.textMuted, fontSize: "12px" }, {},
                h("span", {}, { textContent: "No seed or settings kept with this prompt." }),
                button("ADD SETTINGS", () => { current.recipe = { ...RECIPE_DEFAULTS }; touch(); paintRow(current); paintRecipe(); })));
        }
        const grid = h("div", { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(118px, 1fr))", gap: "8px" });
        for (const key of RECIPE_FIELDS) {
            const names = key === "sampler_name" ? data.samplers : key === "scheduler" ? data.schedulers : null;
            const value = String(r[key] ?? "");
            let el;
            if (names) {
                el = h("select", { ...FIELD }, {}, ...[...(names.includes(value) ? [] : [value]), ...names].map((n) => h("option", {}, { value: n, textContent: n || "(not set)" })));
                el.value = value;
            } else {
                el = h("input", { ...FIELD }, { type: "text", inputMode: "decimal", value, placeholder: "not set" });
            }
            el.setAttribute("aria-label", key);
            el.addEventListener(names ? "change" : "input", () => { r[key] = el.value.trim(); touch(); });
            grid.append(h("div", { minWidth: "0", ...(key === "seed" ? { gridColumn: "span 2" } : {}) }, {}, caption(key.replace(/_/g, " ").replace(" name", "")), el));
        }
        const parts = [caption("recipe"), grid];
        const files = (Array.isArray(r.files) ? r.files : []).filter((f) => f && typeof f === "object");
        const others = [["text encoder", r.text_encoder], ["vae", r.vae]].filter(([, f]) => typeof f === "string").map(([type, file]) => ({ type, file }));
        if (files.length || others.length) {
            const text = workflowText();
            parts.push(h("div", { margin: "10px 0 4px" }, {}, caption("made with (the node does not load these)")));
            for (const f of [...files, ...others]) {
                const here = f.type === "merge" ? null : namedIn(text, f.file);
                const strength = typeof f.strength === "number" ? ` × ${f.strength}` : "";
                parts.push(h("div", { display: "flex", gap: "8px", fontSize: "12px", lineHeight: "1.7" }, {},
                    h("span", { color: T.textMuted, width: "86px", flex: "none" }, { textContent: String(f.type ?? "file") }),
                    h("span", { flex: "1", minWidth: "0", overflowWrap: "anywhere" }, { textContent: `${f.file}${strength}${f.groups ? " · strengths per layer group" : ""}${f.hash ? ` · ${f.hash}` : ""}` }),
                    here === null ? null : h("span", { color: here ? T.ok : T.warn, flex: "none" }, { textContent: here ? "in this workflow" : "not in this workflow" })));
            }
        }
        for (const n of Array.isArray(r.notes) ? r.notes : []) parts.push(h("div", { color: T.warn, fontSize: "12px", marginTop: "6px" }, { textContent: `Note: ${n}` }));
        parts.push(h("div", { marginTop: "8px" }, {}, button("REMOVE RECIPE", () => { current.recipe = null; touch(); paintRow(current); paintRecipe(); })));
        recipeBox.replaceChildren(...parts);
    }
    function paintEntry() {
        for (const [key, el] of Object.entries(fields)) { el.value = current?.[key] ?? ""; el.disabled = !current; }
        const at = current ? entries.indexOf(current) : -1;
        position.value = current ? String(at) : "";
        position.disabled = !current;
        enable(up, at > 0);
        enable(down, current && at < entries.length - 1);
        enable(remove, Boolean(current));
        paintRecipe();
    }
    function show() {
        if (current && search.value && !searchEntries(entries, search.value).includes(entries.indexOf(current))) search.value = "";
        paintList();
        paintEntry();
        paintHead();
        rows.get(current)?.scrollIntoView?.({ block: "nearest" });
    }
    search.addEventListener("input", paintList);

    // ---- saving, using, closing ----
    async function store(force = false) {
        if (!dirty || busy) return !dirty;
        busy = true;
        paintHead();
        say("Saving…");
        const sent = JSON.stringify({ library, stamp: data.stamp, entries, force, save_as: saveAs.value });
        try {
            const done = await request(ROUTE, { method: "POST", headers: { "Content-Type": "application/json" }, body: sent });
            // typed while the file was being written: still to save
            dirty = JSON.stringify({ library, stamp: data.stamp, entries, force, save_as: saveAs.value }) !== sent;
            if (closed) return false;  // its node was removed meanwhile: the file is saved, there is nothing to point at it
            data = { ...data, stamp: done.stamp, editable: true };
            const at = followed ? entries.indexOf(followed) : -1;
            if (done.library !== library) {
                library = done.library;
                for (const n of new Set([node, ...workflowNodes()])) {
                    const values = n.type === node.type ? widget(n, "library")?.options?.values : null;
                    if (Array.isArray(values) && !values.includes(library)) values.push(library);
                }
                setWidgetValue(libWidget, library, node);
            }
            const index = widget(node, "index");
            if (at >= 0 && Number(index.value) !== at) setWidgetValue(index, at, node);
            say(`Saved ${done.count} prompts in ${library}.`, T.ok);
            libraryChanged();
            return !dirty;
        } catch (e) {
            if (closed) return false;
            if (e.reason === "changed") {
                say(`Not saved: ${e.message}.`, T.warn,
                    button("RELOAD", () => { dirty = false; close(true); openLibrary(node); }, "Your changes in this window are lost"),
                    button("SAVE MINE ANYWAY", () => store(true), "The file's newer version goes to <library>.json.bak"));
            } else {
                say(`Not saved: ${e.message}.`, T.danger);
                if (e.reason === "name") saveAs.focus();
            }
            return false;
        } finally {
            busy = false;
            if (closed) libraryChanged();
            else paintHead();
        }
    }
    async function choose() {
        if (!current || linkedEntry() || busy) return;
        const chosen = current;
        if (dirty && !(await store())) return;
        const at = entries.indexOf(chosen);
        if (at < 0) return;
        followed = chosen;
        setWidgetValue(widget(node, "select"), "index", node);
        setWidgetValue(widget(node, "index"), at, node);
        setWidgetValue(widget(node, "name"), chosen.name, node);
        close(true);
    }
    function close(force = false) {
        if (busy && !force) return false;  // the file is being written: a moment
        if (dirty && !force) {
            say("Close without saving your changes?", T.warn, button("DISCARD", () => close(true)), button("KEEP EDITING", hint));
            return false;
        }
        closed = true;
        releaseKeys();
        overlay.remove();
        dialog = null;
        return true;
    }
    // nor does the canvas see the pointer
    for (const ev of ["wheel", "pointerdown", "contextmenu"]) overlay.addEventListener(ev, (e) => e.stopPropagation());

    dialog?.close(true);  // two quick clicks on OPEN
    dialog = { node, close };
    const releaseKeys = holdKeys(window, { onEscape: () => close(), onSave: () => store() });
    document.body.append(overlay);
    show();
    hint();
    search.focus();
}
