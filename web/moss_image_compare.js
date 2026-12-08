import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";
import { HADES_FONT, HADES_THEME, drawRoundedRect } from "./moss_widgets.js";

// =============================================================================
// MOSS IMAGE COMPARE: A and B under one slider (or the heat map of what changed), and the figures as a read-only report
// =============================================================================

const ROW_H = 28;
const MAX_VIEW_H = 720;
// at rest (the pointer not over the node, or in Nodes 2.0 not over the viewer) A is shown whole, as rgthree's Image Comparer does
export const REST = 1;
const MODES = [["slider", "A | B SLIDER"], ["zoom", "ZOOM ON THE CHANGE"], ["diff", "WHAT CHANGED"]];

const viewUrl = (img) => (img ? api.apiURL(`/view?filename=${encodeURIComponent(img.filename)}&type=${img.type}&subfolder=${encodeURIComponent(img.subfolder || "")}`) : null);

// the image rectangle for a widget width and an image size: as wide as the node, no taller than MAX_VIEW_H
export function viewFrame(widgetWidth, y, iw, ih) {
    const maxW = Math.max(16, widgetWidth - 24);
    let w = maxW;
    let h = (w * ih) / iw;
    if (h > MAX_VIEW_H) { h = MAX_VIEW_H; w = (h * iw) / ih; }
    return { x: 12 + (maxW - w) / 2, y, w, h };
}

export function createImageCompareWidget(node) {
    // one entry per pair (audit 1.0.6 M3: only the first pair reached the viewer); split null: at rest
    const state = { pairs: [], pair: 0, split: null, mode: "slider" };
    const current = () => state.pairs[state.pair] || {};
    const rowsAbove = () => (state.pairs.length > 1 ? 2 : 1);  // the PAIR row only for a batch
    const images = new Map();
    const imageFor = (url) => {
        if (!url) return null;
        if (!images.has(url)) {
            const img = new Image();
            img.onload = () => { fit(); repaint(node); };
            img.src = url;
            images.set(url, img);
        }
        const img = images.get(url);
        return img.complete && img.naturalWidth ? img : null;
    };
    const imgA = () => imageFor(current().a);
    // the part of the images shown: the whole image, or in ZOOM the changed area the backend sent (whole image when nothing changed)
    const source = (a) => {
        const b = state.mode === "zoom" ? current().box : null;
        return b ? { sx: b[0], sy: b[1], sw: b[2] - b[0], sh: b[3] - b[1] } : { sx: 0, sy: 0, sw: a.naturalWidth, sh: a.naturalHeight };
    };
    const fit = () => {
        const h = node.computeSize()[1];
        if (node.size[1] < h) node.setSize([node.size[0], h]);
    };

    // Nodes 2.0 draws a legacy widget on its own canvas, repainted only when asked (triggerDraw, set by the frontend)
    const repaint = (n) => { n.setDirtyCanvas(true, true); widget.triggerDraw?.(); };
    // Nodes 2.0 draws this widget on a canvas of its own (WidgetLegacy), which passes the node only clicks and drags: the pointer
    // over that canvas is read here, in the widget's own coordinates (the same as its zones there)
    const hoverOwnCanvas = (el) => {
        if (!el || el === app?.canvas?.canvas || el._hadesCompareHover || !el.addEventListener) return;
        el._hadesCompareHover = true;
        el.addEventListener("pointermove", (e) => { if (!e.buttons) widget.follow(e.offsetX, e.offsetY, node); });
        el.addEventListener("pointerleave", () => widget.rest(node));
    };
    const widget = {
        name: "hades_image_compare",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        _zones: [],
        state,  // read by the tests

        setImages(message) {
            const a = message?.a_images ?? [];
            state.pairs = a.map((img, i) => ({ a: viewUrl(img), b: viewUrl(message?.b_images?.[i]), diff: viewUrl(message?.diff_images?.[i]),
                box: message?.box?.[i] ?? null }));
            if (state.pair >= state.pairs.length) state.pair = 0;
            images.clear();
            repaint(node);
        },

        computeSize(width) {
            width = Math.max(width || 0, node.size?.[0] || 0);
            const a = imgA();
            if (!a) return [width, ROW_H * 2 + 8];
            const s = source(a);
            return [width, ROW_H * rowsAbove() + viewFrame(width, 0, s.sw, s.sh).h + 12];
        },

        draw(ctx, n, widgetWidth, y) {
            hoverOwnCanvas(ctx.canvas);
            const zones = [];
            const x = 12, w = widgetWidth - 24;
            ctx.save();
            ctx.textBaseline = "middle";
            ctx.font = HADES_FONT.label;
            ctx.textAlign = "center";
            const bw = (w - 6 * (MODES.length - 1)) / MODES.length;
            MODES.forEach(([mode, text], i) => {
                const bx = x + i * (bw + 6);
                const on = state.mode === mode;
                drawRoundedRect(ctx, bx, y + 2, bw, 22, 4);
                ctx.fillStyle = on ? `${HADES_THEME.accent}30` : HADES_THEME.bgControl;
                ctx.fill();
                ctx.strokeStyle = on ? HADES_THEME.accent : HADES_THEME.borderSubtle;
                ctx.stroke();
                ctx.fillStyle = on ? HADES_THEME.textPrimary : HADES_THEME.textSecondary;
                ctx.fillText(text, bx + bw / 2, y + 13.5);
                zones.push({ kind: "mode", mode, x: bx, y: y + 2, w: bw, h: 22 });
            });
            if (state.pairs.length > 1) {
                // PAIR row: the pair the viewer shows, the same numbering as the figures ("image 0", ...)
                const py = y + ROW_H;
                const aw = 34;
                for (const [kind, text, bx] of [["prev", "◀", x], ["next", "▶", x + w - aw]]) {
                    drawRoundedRect(ctx, bx, py + 2, aw, 22, 4);
                    ctx.fillStyle = HADES_THEME.bgControl;
                    ctx.fill();
                    ctx.strokeStyle = HADES_THEME.borderSubtle;
                    ctx.stroke();
                    ctx.fillStyle = HADES_THEME.textPrimary;
                    ctx.fillText(text, bx + aw / 2, py + 13.5);
                    zones.push({ kind, x: bx, y: py + 2, w: aw, h: 22 });
                }
                ctx.fillStyle = HADES_THEME.textSecondary;
                ctx.fillText(`IMAGE ${state.pair}  ·  ${state.pair + 1} OF ${state.pairs.length}`, x + w / 2, py + 13.5);
            }
            const a = imgA();
            const top = y + ROW_H * rowsAbove();
            if (!a) {
                ctx.font = HADES_FONT.text;
                ctx.textAlign = "left";
                ctx.fillStyle = HADES_THEME.textSecondary;
                ctx.fillText("Run the workflow to compare A and B.", x + 4, top + 12);
                ctx.restore();
                this._zones = zones;
                return;
            }
            const s = source(a);
            const f = viewFrame(widgetWidth, top, s.sw, s.sh);
            const put = (img) => ctx.drawImage(img, s.sx, s.sy, s.sw, s.sh, f.x, f.y, f.w, f.h);
            if (state.mode === "diff") {
                const d = imageFor(current().diff);
                if (d) put(d);
            } else {
                put(a);
                const b = imageFor(current().b);
                const split = state.split ?? REST;
                const sx = f.x + f.w * split;
                if (b) {
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(sx, f.y, f.x + f.w - sx, f.h);
                    ctx.clip();
                    put(b);
                    ctx.restore();
                }
                if (split > 0 && split < 1) {
                    ctx.strokeStyle = "#ffffffcc";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(sx + 0.5, f.y);
                    ctx.lineTo(sx + 0.5, f.y + f.h);
                    ctx.stroke();
                }
                ctx.font = HADES_FONT.label;
                for (const [label, lx, align] of [["A", f.x + 6, "left"], ["B", f.x + f.w - 6, "right"]]) {
                    ctx.textAlign = align;
                    ctx.fillStyle = "#000000aa";
                    ctx.fillRect(align === "left" ? lx - 3 : lx - 11, f.y + 5, 14, 14);
                    ctx.fillStyle = "#ffffff";
                    ctx.fillText(label, lx, f.y + 12.5);
                }
            }
            zones.push({ kind: "view", f, x: f.x, y: f.y, w: f.w, h: f.h });
            ctx.restore();
            this._zones = zones;
        },

        // pos in node coordinates, as the zones. Over the image the slider is at the pointer's x; anywhere else (the rest of
        // the node, or out of it) it rests and A is shown whole, so every move event sets it afresh and a fast pass never
        // leaves it behind (user's reports, 2026-12-08: the bar stayed wherever the last event was; then it snapped to the
        // middle; then, clamped to the image, the node's margin left of the image showed B whole)
        follow(px, py, n) {
            const view = this._zones.find((z) => z.kind === "view");
            if (!view || state.mode === "diff") return;
            const f = view.f;
            if (px < f.x || px > f.x + f.w || py < f.y || py > f.y + f.h) return this.rest(n);
            const split = Math.max(0, Math.min(1, (px - f.x) / f.w));
            if (split === state.split) return;
            state.split = split;
            repaint(n);
        },

        rest(n) {
            if (state.split === null) return;
            state.split = null;
            repaint(n);
        },

        mouse(event, pos, n) {
            const [mx, my] = pos;
            const hit = this._zones.find((z) => mx >= z.x && mx <= z.x + z.w && my >= z.y && my <= z.y + z.h);
            const type = event.type;
            if (hit?.kind === "view" && state.mode !== "diff" && (type === "pointermove" || type === "mousemove" || type === "pointerdown" || type === "mousedown")) {
                state.split = Math.max(0, Math.min(1, (mx - hit.f.x) / hit.f.w));
                repaint(n);
                return true;
            }
            if ((hit?.kind === "prev" || hit?.kind === "next") && (type === "pointerdown" || type === "mousedown")) {
                const k = state.pairs.length;
                state.pair = (state.pair + (hit.kind === "next" ? 1 : k - 1)) % k;
                const h = n.computeSize()[1];  // another pair may have another zoomed area
                if (Math.abs(n.size[1] - h) > 1) n.setSize([n.size[0], h]);
                repaint(n);
                return true;
            }
            if (hit?.kind === "mode" && (type === "pointerdown" || type === "mousedown")) {
                state.mode = hit.mode;
                const h = n.computeSize()[1];  // a zoomed area has its own shape: the node follows it
                if (Math.abs(n.size[1] - h) > 1) n.setSize([n.size[0], h]);
                repaint(n);
                return true;
            }
            return false;
        },
    };
    // Nodes 2.0 (WidgetLegacy) sizes the widget from computedHeight first, a value LiteGraph stores when it lays the node out:
    // set before the images load, it kept the viewer two rows high after a page reload. Always the current computeSize.
    Object.defineProperty(widget, "computedHeight", {
        get() { return widget.computeSize(node.size?.[0])[1]; },
        set() {},
        configurable: true,
    });
    return widget;
}

// the figures: a read-only, scrolling text box (a native widget, so it stays in every view)
export function addCompareReport(node) {
    const report = ComfyWidgets.STRING(node, "compare_report", ["STRING", { multiline: true }], app).widget;
    report._isHadesCustom = false;
    if (node._hadesCustomWidgets) node._hadesCustomWidgets = node._hadesCustomWidgets.filter((w) => w !== report);
    if (report.inputEl) {
        report.inputEl.readOnly = true;
        Object.assign(report.inputEl.style, { minHeight: "0", boxSizing: "border-box", whiteSpace: "pre-wrap", overflowWrap: "anywhere", overflow: "auto", resize: "none" });
    }
    report.options.getMinHeight = () => 120;
    report.options.read_only = true; // Vue renders its own textarea rather than the legacy inputEl
    report.options.serialize = false;
    report.serialize = false;
    report.serializeValue = () => undefined;
    return report;
}

export function installImageCompare(node) {
    const view = createImageCompareWidget(node);
    node.addCustomWidget(view);
    // the viewer is the node's content, not a HaDeS replacement for a standard input: it stays with the standard widgets too
    view._isHadesCustom = false;
    if (node._hadesCustomWidgets) node._hadesCustomWidgets = node._hadesCustomWidgets.filter((w) => w !== view);
    const report = addCompareReport(node);
    // the slider follows the pointer over the image, no click needed (LiteGraph sends a widget only clicks and drags)
    const previousMove = node.onMouseMove;
    node.onMouseMove = function (event, pos) {
        previousMove?.apply(this, arguments);
        if (Array.isArray(pos) || pos?.length === 2) view.follow?.(pos[0], pos[1], this);
    };
    // out of the node altogether (no more move events reach it): A whole
    const previousLeave = node.onMouseLeave;
    node.onMouseLeave = function () {
        previousLeave?.apply(this, arguments);
        view.rest(this);
    };
    const previous = node.onExecuted;
    node.onExecuted = function (message) {
        previous?.apply(this, arguments);
        view.setImages(message);
        report.value = (message?.text ?? []).join("\n");
        this.setDirtyCanvas(true, true);
    };
}
