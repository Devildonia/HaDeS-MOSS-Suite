"""MOSS Image Compare: two images under one slider, plus what changed between them, in numbers: how much (mean and largest
difference, PSNR, SSIM), where (the share of pixels changed, the box around them, a heat map and a mask), sharpness and colour;
with an optional mask, each figure inside and outside it (e.g. the Face Detailer's mask: did anything change outside the faces?).
The figures say how much and where two images differ, not which one is better."""
import math

import torch
import torch.nn.functional as F

import comfy.utils
import nodes

from .moss_common import format_info

LUMA = (0.299, 0.587, 0.114)  # Rec. 601, as PIL's "L"
MASK_CUT = 0.5  # a mask pixel above this is inside: the definition the measurements in tools/RESULTS.md use
VIEW_PAIRS = 32  # pairs the viewer gets (each is three preview files); the figures cover every pair


def luminance(img):
    """(B, H, W, 3) -> (B, H, W)."""
    return img[..., 0] * LUMA[0] + img[..., 1] * LUMA[1] + img[..., 2] * LUMA[2]


def gaussian_window(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def ssim(a, b):
    """Mean SSIM of two (H, W) luminance images in 0-1 (Wang et al. 2004: Gaussian window 11, sigma 1.5, K1 0.01, K2 0.03)."""
    g = gaussian_window()
    k = g.numel()

    def filt(x):
        x = x[None, None]
        x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
        return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))[0, 0]
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = filt(a), filt(b)
    va, vb, cov = (filt(a * a) - mu_a ** 2).clamp(min=0.0), (filt(b * b) - mu_b ** 2).clamp(min=0.0), filt(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def laplacian(y):
    """(H, W) -> (H, W) 4-neighbour Laplacian, edges replicated."""
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return F.conv2d(F.pad(y[None, None], (1, 1, 1, 1), mode="replicate"), k.view(1, 1, 3, 3))[0, 0]


def region_stats(a, b, diff, region, threshold, lap=None):
    """Figures of one region ((H, W) bool; None = the whole image), differences in 0-255 levels. lap: the Laplacians of A and B,
    computed once per pair by compare()."""
    if region is not None and not bool(region.any()):
        return None
    sel = (lambda t: t[region]) if region is not None else (lambda t: t.reshape(-1, *t.shape[2:]))
    d = sel(diff)
    mse = float((sel(a) - sel(b)).pow(2).mean())
    la, lb = lap if lap is not None else (laplacian(luminance(a[None])[0]), laplacian(luminance(b[None])[0]))
    var_a, var_b = float(sel(la).var()) if d.numel() > 1 else 0.0, float(sel(lb).var()) if d.numel() > 1 else 0.0
    shift = (sel(b) - sel(a)).mean(dim=0) * 255.0 + 0.0
    return {
        "pixels": int(d.numel()),
        "mean_diff": round(float(d.mean()) * 255.0, 3),
        "max_diff": int(round(float(d.max()) * 255.0)),
        "changed_pct": round(float((d * 255.0 > threshold).float().mean()) * 100.0, 3),
        "psnr": None if mse == 0.0 else round(10.0 * math.log10(1.0 / mse), 2),
        # Laplacian variance of B over A: above 1, B has more fine detail (or noise) there; below 1, it is softer
        "sharpness_ratio": None if var_a == 0.0 else round(var_b / var_a, 3),
        "color_shift": [round(float(v), 2) + 0.0 for v in shift],  # + 0.0: no "-0.0"  # mean B - A per channel, R G B, in 0-255 levels
    }


def heat_map(a, diff, threshold, scale_to):
    """A dimmed grey copy of A with the changed pixels in colour, yellow (small) to red (the largest difference)."""
    grey = luminance(a)[..., None].expand(*a.shape[:-1], 3) * 0.35
    t = (diff / max(scale_to, 1e-6)).clamp(0.0, 1.0)
    color = torch.stack([torch.ones_like(t), 1.0 - t, torch.zeros_like(t)], dim=-1)
    changed = (diff * 255.0 > threshold)[..., None]
    alpha = (0.45 + 0.55 * t)[..., None]
    return torch.where(changed, grey * (1 - alpha) + color * alpha, grey)


def compare(a, b, threshold, mask=None):
    """(stats dict, heat map (H, W, 3), changed mask (H, W)) of one pair of (H, W, 3) images in 0-1."""
    a, b = a.float().clamp(0.0, 1.0), b.float().clamp(0.0, 1.0)  # both alike (audit ed91888 M21)
    diff = (a - b).abs().amax(dim=-1)
    changed = diff * 255.0 > threshold
    # the box from the rows and columns that changed: no list of every changed pixel on a large image changed all over
    rows, cols = torch.nonzero(changed.any(dim=1)).flatten(), torch.nonzero(changed.any(dim=0)).flatten()
    lum_a, lum_b = luminance(a[None])[0], luminance(b[None])[0]
    lap = (laplacian(lum_a), laplacian(lum_b))
    stats = {
        "identical": bool(torch.equal(a, b)),
        "ssim": round(ssim(lum_a, lum_b), 4),
        "box": None if rows.numel() == 0 else [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1],
        "all": region_stats(a, b, diff, None, threshold, lap),
    }
    if mask is not None:
        # inside: the mask above MASK_CUT; a soft edge (a Face Detailer's feather) between 0 and the cut is outside, so "where the
        # mask is 0" is given apart too: a change there is a leak, one on the soft edge is not (audit 1.0.6 B1)
        inside = mask > MASK_CUT
        stats["inside_mask"] = region_stats(a, b, diff, inside, threshold, lap)
        stats["outside_mask"] = region_stats(a, b, diff, ~inside, threshold, lap)
        zero = mask <= 0.0
        if not torch.equal(zero, ~inside):
            stats["mask_zero"] = region_stats(a, b, diff, zero, threshold, lap)
    return stats, heat_map(a, diff, threshold, float(diff.max())), changed.float()


def zoom_box(box, width, height, grow=1.6, least=0.25):
    """The changed area grown `grow` times around its centre, at least `least` of the image's sides, clamped to the image; None
    when nothing changed."""
    if box is None:
        return None
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    hw = max((box[2] - box[0]) * grow, width * least) / 2.0
    hh = max((box[3] - box[1]) * grow, height * least) / 2.0
    x1, y1 = max(0, int(cx - hw)), max(0, int(cy - hh))
    return [x1, y1, min(width, int(cx + hw)), min(height, int(cy + hh))]


def fit_to(img, h, w):
    """(1, H, W, C) to h x w, lanczos, when the sizes differ."""
    if img.shape[1] == h and img.shape[2] == w:
        return img
    return comfy.utils.common_upscale(img.movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1).clamp(0.0, 1.0)


def fmt_region(name, r):
    if r is None:
        return f"{name}: no pixels"
    psnr = "identical" if r["psnr"] is None else f"PSNR {r['psnr']:.2f} dB"
    sharp = "" if r["sharpness_ratio"] is None else f" | sharpness B/A x{r['sharpness_ratio']:.2f}"
    shift = ", ".join(f"{c} {(round(v, 1) + 0.0):+.1f}" for c, v in zip("RGB", r["color_shift"]))
    return (f"{name}: mean diff {r['mean_diff']:.2f} | max {r['max_diff']} | changed {r['changed_pct']:.2f} % | {psnr}{sharp} | "
            f"colour B - A {shift}")


class HaDeSMossImageCompare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE", {"tooltip": "The reference (e.g. the image before the Face Detailer). Drawn on the left of the slider. "
                                                     "The figures compare the colour channels (RGB); a transparency channel is "
                                                     "compared apart, in a note."}),
                "image_b": ("IMAGE", {"tooltip": "The image compared with it, scaled to A's size if it differs. Drawn on the right of the slider."}),
                "threshold": ("INT", {"default": 8, "min": 0, "max": 255,
                                      "tooltip": "A pixel counts as changed when one of its channels differs by more than this, in 0-255 levels. "
                                                 "Measured at 8: the same workflow run again marked 0.01-0.02 % of the pixels, a VAE encode + "
                                                 "decode 0.05-0.4 %, a Face Detailer pass 25-58 % of its mask (tools/RESULTS.md)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional: every figure is also given inside this mask (its pixels above 0.5) and outside it "
                                             "(e.g. the Face Detailer's mask). A soft mask's edge below 0.5 counts as outside; where the "
                                             "edge exists, the figures where the mask is 0 are given too."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("diff", "changed", "info")
    OUTPUT_NODE = True
    FUNCTION = "compare"
    CATEGORY = "HaDeS/MOSS/5 Compare and Check"
    DESCRIPTION = ("Two images under one slider, and what changed between them in numbers: how much (mean and largest difference, PSNR, "
                   "SSIM), where (share of pixels, box, heat map, mask), sharpness and colour; with a mask, inside and outside it. "
                   "The figures say how much and where the images differ, not which is better.")

    def compare(self, image_a, image_b, threshold, mask=None):
        # a NaN or an infinity from a node upstream: said with the input and the image, not as a conversion error (audit 1.0.6 B2)
        for name, t in (("image_a", image_a), ("image_b", image_b), ("mask", mask)):
            if t is not None and not bool(torch.isfinite(t).all()):
                bad = [i for i in range(t.shape[0]) if not bool(torch.isfinite(t[i]).all())] if t.ndim > 2 else [0]
                raise ValueError(f"HaDeS MOSS Image Compare: {name} has values that are not numbers (NaN or infinity) in image(s) "
                                 f"{bad[:8]} of its batch: the node before it produced them.")
        na, nb = int(image_a.shape[0]), int(image_b.shape[0])
        masks = None if mask is None else mask.reshape(-1, *mask.shape[-2:])
        n = max(na, nb)
        H, W = int(image_a.shape[1]), int(image_a.shape[2])
        notes = []
        scaled = (int(image_b.shape[1]), int(image_b.shape[2])) != (H, W)
        if scaled:
            notes.append(f"B was {int(image_b.shape[2])}x{int(image_b.shape[1])}, scaled to A's {W}x{H} (lanczos) to be compared: "
                         "the figures, IDENTICAL included, are of B as scaled")
        if mask is not None and tuple(mask.shape[-2:]) != (H, W):
            notes.append(f"the mask was {int(mask.shape[-1])}x{int(mask.shape[-2])}, scaled to {W}x{H}")
        # a shorter batch repeats its last image: said, as it is the pair the figures and the viewer show (audit 1.0.6 M3)
        for name, k in (("A", na), ("B", nb)):
            if k < n:
                notes.append(f"{name} has {k} image{'s' if k != 1 else ''} for {n} pairs: pair{'s' if n - k != 1 else ''} "
                             f"{', '.join(str(i) for i in range(k, n))} use{'s' if n - k == 1 else ''} its last image")
        if masks is not None and masks.shape[0] > 1 and masks.shape[0] != n:
            notes.append(f"the mask has {masks.shape[0]} images for {n} pairs: "
                         + (f"only the first {n} are used" if masks.shape[0] > n else "the last one is used for the remaining pairs"))
        rgba = image_a.shape[-1] > 3 or image_b.shape[-1] > 3
        heats, changed, pairs, bs = [], [], [], []
        for i in range(n):
            a_full = image_a[min(i, na - 1)].float().cpu()
            b_full = fit_to(image_b[min(i, nb - 1)][None].float().cpu(), H, W)[0]
            a, b = a_full[..., :3], b_full[..., :3]
            m = None
            if masks is not None:
                mm = masks[min(i, masks.shape[0] - 1)].float().cpu()
                if tuple(mm.shape) != (H, W):
                    mm = F.interpolate(mm[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                m = mm
            stats, heat, ch = compare(a, b, threshold, m)
            stats["image"] = i
            if rgba:
                # the alpha channel is not in the figures: compared here, an absent one counts as opaque (audit 1.0.6 M4)
                alpha = lambda t: t[..., 3].clamp(0.0, 1.0) if t.shape[-1] > 3 else torch.ones(t.shape[:-1])
                ad = (alpha(a_full) - alpha(b_full)).abs()
                stats["alpha"] = {"identical": bool(torch.equal(alpha(a_full), alpha(b_full))),
                                  "max_diff": int(round(float(ad.max()) * 255.0)),
                                  "changed_pct": round(float((ad * 255.0 > threshold).float().mean()) * 100.0, 3)}
            pairs.append(stats)
            heats.append(heat[None])
            changed.append(ch[None])
            bs.append(b[None])

        lines = [f"HaDeS MOSS Image Compare | {n} pair{'s' if n != 1 else ''} | {W}x{H} | threshold {threshold}"
                 + (" | RGB compared, alpha apart" if rgba else "")]
        for s in pairs:
            same = "IDENTICAL in RGB, pixel for pixel" if rgba else "IDENTICAL, pixel for pixel"
            head = f"  image {s['image']}: " + (same if s["identical"] else
                                               f"SSIM {s['ssim']:.4f}" + ("" if s["box"] is None else f" | changed area {s['box']}"))
            lines.append(head)
            lines.append("    " + fmt_region("whole image", s["all"]))
            for key, name in (("inside_mask", "inside the mask (> 0.5)"), ("outside_mask", "outside the mask (<= 0.5)"),
                              ("mask_zero", "where the mask is 0")):
                if key in s:
                    lines.append("    " + fmt_region(name, s[key]))
            if "alpha" in s:
                al = s["alpha"]
                lines.append("    alpha: " + ("identical" if al["identical"] else
                                                f"DIFFERS | max {al['max_diff']} | changed {al['changed_pct']:.2f} %"))
        if n > VIEW_PAIRS:
            notes.append(f"the viewer shows the first {VIEW_PAIRS} pairs; the figures cover all {n}")
        lines += [f"  note: {t}" for t in notes]
        info = format_info("\n".join(lines), "image_compare", width=W, height=H, threshold=int(threshold), pairs=pairs, notes=notes)

        heat_out, changed_out = torch.cat(heats, dim=0), torch.cat(changed, dim=0)
        # every pair reaches the viewer (up to VIEW_PAIRS), A and B as compared: a pair chosen there is the pair its figures describe
        v = min(n, VIEW_PAIRS)
        a_view = torch.cat([image_a[min(i, na - 1)][None, :, :, :3].float().cpu() for i in range(v)], dim=0)
        preview = nodes.PreviewImage()
        ui = {
            "a_images": preview.save_images(a_view, filename_prefix="hades_moss_compare_a")["ui"]["images"],
            "b_images": preview.save_images(torch.cat(bs[:v], dim=0), filename_prefix="hades_moss_compare_b")["ui"]["images"],
            "diff_images": preview.save_images(heat_out[:v], filename_prefix="hades_moss_compare_diff")["ui"]["images"],
            "text": ["\n".join(lines[1:])],
            "box": [zoom_box(p["box"], W, H) for p in pairs[:v]],  # the slider's ZOOM view: the changed area with room around it
        }
        return {"ui": ui, "result": (heat_out, changed_out, info)}


NODE_CLASS_MAPPINGS = {"HaDeSMossImageCompare": HaDeSMossImageCompare}
NODE_DISPLAY_NAME_MAPPINGS = {"HaDeSMossImageCompare": "MOSS Image Compare"}
