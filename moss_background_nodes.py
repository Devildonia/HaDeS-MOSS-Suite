"""MOSS Background Key: make the plain background of an image transparent, for game assets and stickers.

MOSS-Image has no alpha channel, but asked for items "on a plain pure white background" it draws a very flat one. This node
takes the background colour from the image's outer border and removes only the background that is connected to that border
(a flood from the edges), so white parts inside an object (a sword's highlight, a glass bottle) stay. The edge is soft: a
pixel between half the tolerance and the tolerance away from the background colour is partly transparent. Optionally each
image is cropped to its object. Torch only.
"""
import comfy.model_management
import torch

from .moss_common import format_info

BORDER = 4          # outer pixels that give the background colour
CHECK_EVERY = 16    # flood steps between convergence checks
NOT_PLAIN = 12.0    # border std (0-255) above which info warns that the background is not plain


def edge_connected(cand):
    """cand: (H, W) bool, pixels close to the background colour. Returns the ones connected to the image border
    (4-neighbour flood: a thin outline with a diagonal gap still holds)."""
    m = torch.zeros_like(cand)
    m[0], m[-1], m[:, 0], m[:, -1] = cand[0], cand[-1], cand[:, 0], cand[:, -1]
    steps = 0
    while True:
        prev = m
        for _ in range(CHECK_EVERY):
            g = m.clone()
            g[1:] |= m[:-1]
            g[:-1] |= m[1:]
            g[:, 1:] |= m[:, :-1]
            g[:, :-1] |= m[:, 1:]
            m = g & cand
        steps += CHECK_EVERY
        comfy.model_management.throw_exception_if_processing_interrupted()  # Cancel works on a large or maze-like background (audit ed91888 A5)
        if torch.equal(m, prev) or steps > cand.shape[0] * cand.shape[1]:
            return m


def key_one(img, tolerance):
    """img: (H, W, 3) 0-1. Returns alpha (H, W) 0-1, background colour (0-255 list), border std (0-255)."""
    img = torch.nan_to_num(img.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)  # (audit ed91888 M19)
    h, w, _ = img.shape
    b = min(BORDER, h // 2, w // 2)
    border = torch.cat([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3), img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
    bg = border.median(dim=0).values
    dist = (img - bg).abs().amax(dim=-1) * 255.0
    back = edge_connected(dist <= tolerance)
    ramp = ((dist - tolerance / 2.0) / (tolerance / 2.0)).clamp(0.0, 1.0)
    alpha = torch.where(back, ramp, torch.ones_like(ramp))
    return alpha, [round(float(v) * 255.0) for v in bg], float((border * 255.0).std(dim=0).max())


class HaDeSMossBackgroundKey:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Images with a plain background, e.g. the items of an asset sheet cut by MOSS "
                                               "Storyboard Split. Each image of a batch is keyed on its own."}),
                "tolerance": ("INT", {"default": 16, "min": 2, "max": 128, "tooltip":
                    "How far (0-255, on the channel that differs most) a pixel may be from the background colour and still be "
                    "background. Higher removes more of a soft halo, but can leak into light objects through a gap in their "
                    "outline."}),
                "crop": ("BOOLEAN", {"default": True, "tooltip":
                    "Crop each image to its object plus the margin. A batch keeps one size: the largest crop, each object "
                    "centred in it with transparent space around."}),
                "margin": ("INT", {"default": 8, "min": 0, "max": 256, "tooltip": "Transparent pixels kept around the object "
                                                                                   "when cropping."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("rgba", "image", "mask", "info")
    OUTPUT_TOOLTIPS = ("The images with transparency (4 channels): connect to Save Image to get PNG files with alpha.",
                       "The same images without transparency (3 channels), for nodes that need a normal image.",
                       "The background as a mask (1 = background), the same convention as Load Image's mask.",
                       "The background colour found and how much of each image became transparent.")
    FUNCTION = "key"
    CATEGORY = "HaDeS/MOSS/1 Generate"
    DESCRIPTION = ("Makes the plain background of an image transparent (only the background connected to the edges, so white "
                   "parts inside an object stay) and can crop each image to its object. For game assets and stickers drawn "
                   "on a plain white background.")

    def key(self, image, tolerance, crop, margin):
        if not (isinstance(tolerance, int) and 2 <= tolerance <= 128):
            raise ValueError("MOSS Background Key: tolerance must be 2 to 128")
        if not (isinstance(margin, int) and 0 <= margin <= 256):
            raise ValueError("MOSS Background Key: margin must be 0 to 256")
        _, h, w, _ = image.shape
        if h < 8 or w < 8:
            raise ValueError(f"MOSS Background Key: a {w} x {h} image is too small")
        rgb = torch.nan_to_num(image[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0)  # as key_one reads them (audit a3f2d25 M7)
        alphas, rows, boxes = [], [], []
        for i, img in enumerate(rgb):
            alpha, bg, bstd = key_one(img, tolerance)
            alphas.append(alpha)
            ys, xs = torch.nonzero(alpha > 0.5, as_tuple=True)
            if len(ys):
                box = [max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
                       min(w, int(xs.max()) + 1 + margin), min(h, int(ys.max()) + 1 + margin)]
            else:
                box = None
            boxes.append(box)
            rows.append((bg, bstd, float((alpha < 0.5).float().mean()), box))
        alpha = torch.stack(alphas)
        if crop and any(boxes):
            cw = max(b[2] - b[0] for b in boxes if b)
            ch = max(b[3] - b[1] for b in boxes if b)
            # the padding round a smaller crop takes that image's background colour, not white (audit ed91888 M20)
            out_rgb = torch.stack([torch.tensor(r[0], dtype=rgb.dtype) / 255.0 for r in rows]).to(rgb.device)[:, None, None, :].repeat(1, ch, cw, 1)
            out_a = torch.zeros(len(rgb), ch, cw, device=rgb.device)
            for i, b in enumerate(boxes):
                if not b:
                    continue
                bw, bh = b[2] - b[0], b[3] - b[1]
                ox, oy = (cw - bw) // 2, (ch - bh) // 2
                out_rgb[i, oy:oy + bh, ox:ox + bw] = rgb[i, b[1]:b[3], b[0]:b[2]]
                out_a[i, oy:oy + bh, ox:ox + bw] = alpha[i, b[1]:b[3], b[0]:b[2]]
            for i, b in enumerate(boxes):
                if not b:  # nothing kept: an empty transparent image of the common size
                    out_rgb[i] = rgb[i].mean(dim=(0, 1))
            rgb, alpha = out_rgb, out_a
        rgba = torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1)
        empty = sum(b is None for b in boxes)
        rough = sum(r[1] > NOT_PLAIN for r in rows)
        head = (f"HaDeS MOSS Background Key | {len(rows)} image(s) | tolerance {tolerance} | "
                + (f"cropped to {rgb.shape[2]} x {rgb.shape[1]}" if crop and any(boxes) else f"{w} x {h}, not cropped")
                + (f" | {empty} with nothing left (all background)" if empty else "")
                + (f" | {rough} where the edge is not plain background (an object may reach the edge)" if rough else ""))
        lines = [f"image {i + 1}: background rgb{tuple(bg)}, {100 * frac:.0f} % transparent"
                 + (f", object box {box}" if box else ", nothing left")
                 + (f", edge not plain (std {bstd:.0f}): an object may reach the edge" if bstd > NOT_PLAIN else "")
                 for i, (bg, bstd, frac, box) in enumerate(rows)]
        info = format_info(head + "\n" + "\n".join(lines), "background_key", tolerance=tolerance, crop=crop, margin=margin,
                           width=int(rgb.shape[2]), height=int(rgb.shape[1]), empty=empty, not_plain=rough,
                           images=[{"background": bg, "border_std": round(bstd, 2), "transparent": round(frac, 4), "box": box}
                                   for bg, bstd, frac, box in rows])
        return {"ui": {"text": [head]}, "result": (rgba, rgb, 1.0 - alpha, info)}


NODE_CLASS_MAPPINGS = {"HaDeSMossBackgroundKey": HaDeSMossBackgroundKey}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossBackgroundKey": "MOSS Background Key"}
