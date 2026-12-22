"""MOSS Storyboard Split: cut a storyboard sheet (one image with a grid of panels) into its panels, as a batch.

MOSS-Image draws every panel of a sheet in one pass, so the character, the clothes and the light carry over from panel to panel;
this node turns the sheet into separate frames. It finds the gutters (the plain lines between panels) near where the grid puts
them, cuts them away with any plain outer border, and falls back to an even cut where no gutter is found. Torch only.
"""
import torch

from .moss_common import format_info

MODES = ["find gutters", "even grid"]
SEARCH = 0.15        # look for a gutter within this share of a panel's size around its even position
PLAIN = 6.0 / 255.0  # a gutter line: its pixels vary less than this (standard deviation, 0-1 scale)
SAME = 12.0 / 255.0  # a gutter band: neighbouring plain lines of about the same brightness


def _bands(std, mean, a, b):
    """Runs of plain lines of about the same brightness in [a, b): [(start, end)], end exclusive."""
    out, i = [], a
    while i < b:
        if std[i] <= PLAIN:
            j = i + 1
            while j < b and std[j] <= PLAIN and abs(mean[j] - mean[i]) <= SAME:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def find_cuts(gray, axis, parts, mode="find gutters"):
    """Edges of `parts` panels along one axis. gray: (H, W). axis 1 = left to right (vertical gutters), 0 = top to bottom.
    Returns ([(start, end)] per panel, [found gutter (start, end) or None per inner line]).
    A gutter: the run of plain lines nearest the even position, no wider than a tenth of a panel (a plain
    stretch of picture, e.g. a black night sky down a whole column, is wider). The outer border is cut only when it is plain and
    as bright as the gutters found."""
    size = gray.shape[axis]
    lines = gray if axis == 1 else gray.t()          # columns of `lines` are the lines across this axis
    std, mean = lines.std(dim=0).tolist(), lines.mean(dim=0).tolist()
    cell = size / parts
    reach, widest = max(1, int(cell * SEARCH)), max(2, int(cell * 0.1))
    found, edges = [], [0]
    for k in range(1, parts):
        x = int(round(k * cell))
        band = None
        if mode == "find gutters":
            a, b = max(1, x - reach), min(size - 1, x + reach)
            # a run touching the window's edge may be a wider plain stretch of picture seen in part
            runs = [r for r in _bands(std, mean, a, b) if r[1] - r[0] <= widest and r[0] > a and r[1] < b]
            if runs:
                band = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - x))
        found.append(band)
        edges += list(band) if band else [x, x]
    edges.append(size)
    tone = [mean[g[0]] for g in found if g]
    if tone:                                           # plain outer border of the gutters' colour
        def border(r):
            # one that fills the whole window may be a wider plain stretch of picture seen in part, as for the gutters
            return r[1] - r[0] < reach and abs(mean[r[0]] - tone[0]) <= SAME
        first = _bands(std, mean, 0, reach)
        if first and first[0][0] == 0 and border(first[0]):
            edges[0] = first[0][1]
        last = _bands(std, mean, size - reach, size)
        if last and last[-1][1] == size and border(last[-1]):
            edges[-1] = last[-1][0]
    return [(edges[2 * i], edges[2 * i + 1]) for i in range(parts)], found


class HaDeSMossStoryboardSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The storyboard sheet: one image with a grid of panels (several sheets in a batch are "
                                               "split one after another)."}),
                "rows": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "Panels from top to bottom."}),
                "columns": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "Panels from left to right."}),
                "mode": (MODES, {"default": "find gutters", "tooltip":
                    "find gutters: looks for the plain lines between panels near where an even grid puts them and cuts them "
                    "away, with any plain outer border; where it finds none it cuts evenly (info says where). even grid: cuts "
                    "the image into equal parts."}),
                "trim": ("INT", {"default": 2, "min": 0, "max": 64, "tooltip":
                    "Pixels taken off each side of every panel, for the soft edge next to a gutter."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("panels", "count", "width", "height", "info")
    OUTPUT_TOOLTIPS = ("The panels as a batch, in reading order (left to right, then down), all the same size.",
                       "How many panels.", "Panel width.", "Panel height.",
                       "Where it cut, and whether each gutter was found.")
    FUNCTION = "split"
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Cuts a storyboard sheet (one image with a grid of panels, e.g. a 2 x 2 sheet asked for in the prompt) into its "
                   "panels, as a batch of the same size, removing the gutters between them.")

    def split(self, image, rows, columns, mode, trim):
        if not (isinstance(rows, int) and isinstance(columns, int) and 1 <= rows <= 8 and 1 <= columns <= 8):
            raise ValueError("MOSS Storyboard Split: rows and columns must be 1 to 8")
        if mode not in MODES:
            raise ValueError(f"MOSS Storyboard Split: mode must be one of {', '.join(MODES)}, not {mode!r}")
        _, h, w, _ = image.shape
        if h < rows * 16 or w < columns * 16:
            raise ValueError(f"MOSS Storyboard Split: a {w} x {h} image is too small for {rows} x {columns} panels")
        boxes, reports = [], []
        for sheet in image:
            gray = sheet[..., :3].float().mean(dim=-1)
            xs, xf = find_cuts(gray, 1, columns, mode)
            ys, yf = find_cuts(gray, 0, rows, mode)
            boxes.append([(x0, y0, x1, y1) for (y0, y1) in ys for (x0, x1) in xs])
            reports.append((xf, yf))
        pw = min(x1 - x0 for b in boxes for (x0, _, x1, _) in b) - 2 * trim
        ph = min(y1 - y0 for b in boxes for (_, y0, _, y1) in b) - 2 * trim
        if pw < 16 or ph < 16:
            raise ValueError(f"MOSS Storyboard Split: the panels would be {max(pw, 0)} x {max(ph, 0)} px: lower trim, or check "
                             f"rows / columns")
        panels = []
        for sheet, b in zip(image, boxes):
            for (x0, y0, x1, y1) in b:
                cx, cy = x0 + (x1 - x0 - pw) // 2, y0 + (y1 - y0 - ph) // 2  # centred: the panels' common size
                panels.append(sheet[cy:cy + ph, cx:cx + pw, :])
        out = torch.stack(panels)
        missed = sum(g is None for xf, yf in reports for g in xf + yf) if mode == "find gutters" else 0
        lines = []
        for i, ((xf, yf), b) in enumerate(zip(reports, boxes)):
            fmt = lambda f: ", ".join(f"{g[0]}-{g[1] - 1}" if g else "not found (even cut)" for g in f) or "none"  # noqa: E731
            lines.append(f"sheet {i + 1}: " + (f"gutters x {fmt(xf)} | y {fmt(yf)}" if mode == "find gutters" else "even grid"))
        head = (f"HaDeS MOSS Storyboard Split | {w} x {h} | {rows} x {columns} | {mode} | {len(panels)} panels of {pw} x {ph}"
                + (f" | {missed} gutter(s) not found, cut evenly there" if missed else ""))
        info = format_info(head + "\n" + "\n".join(lines), "storyboard_split", rows=rows, columns=columns, mode=mode, trim=trim,
                           count=len(panels), width=pw, height=ph, missed_gutters=missed,
                           boxes=[[list(x) for x in b] for b in boxes])
        return {"ui": {"text": [head]}, "result": (out, len(panels), pw, ph, info)}


NODE_CLASS_MAPPINGS = {"HaDeSMossStoryboardSplit": HaDeSMossStoryboardSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossStoryboardSplit": "MOSS Storyboard Split"}
