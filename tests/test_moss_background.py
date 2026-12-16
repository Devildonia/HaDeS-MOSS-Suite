"""MOSS Background Key tests (CPU, no model): drawn items on a plain background.

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_background.py
"""
import importlib
import os
import sys
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PACK_DIR))
TEST_ARGV, sys.argv = sys.argv, [sys.argv[0], "--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402

PACK = os.path.basename(PACK_DIR)
bk = importlib.import_module(f"{PACK}.moss_background_nodes")
common = importlib.import_module(f"{PACK}.moss_common")


def bottle(size=128, bg=(253, 254, 254), gap=False):
    """A white background with a dark ring (outline) holding a white inside, like a glass bottle with its highlight.
    gap=True opens the ring on one side, so the white inside is connected to the background."""
    img = torch.tensor(bg, dtype=torch.float32).div(255).expand(size, size, 3).clone()
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    r = ((yy - size / 2) ** 2 + (xx - size / 2) ** 2).sqrt()
    ring = (r >= 30) & (r < 34)
    if gap:
        ring &= ~((xx > size / 2) & ((yy - size / 2).abs() < 3))
    img[ring] = torch.tensor([0.4, 0.1, 0.1])
    img[r < 30] = 1.0  # white inside the object
    return img


def key(img, tolerance=16, crop=False, margin=8):
    out = bk.HaDeSMossBackgroundKey().key(img, tolerance, crop, margin)
    return out["result"], common.parse_info_meta(out["result"][3])


class BackgroundKeyTests(unittest.TestCase):
    def test_white_inside_an_object_stays(self):
        (rgba, rgb, mask, info), meta = key(bottle()[None])
        self.assertEqual(tuple(rgba.shape), (1, 128, 128, 4))
        self.assertEqual(float(rgba[0, 64, 64, 3]), 1.0)   # the white inside the ring is kept
        self.assertEqual(float(rgba[0, 64, 96, 3]), 1.0)   # the ring itself
        self.assertEqual(float(rgba[0, 2, 2, 3]), 0.0)     # the background corner
        self.assertTrue(torch.allclose(mask, 1.0 - rgba[..., 3]))
        self.assertEqual(meta["images"][0]["background"], [253, 254, 254])
        self.assertEqual(meta["node"], "background_key")

    def test_a_gap_lets_the_background_in(self):
        (rgba, *_), _ = key(bottle(gap=True)[None])
        self.assertEqual(float(rgba[0, 64, 64, 3]), 0.0)   # connected to the border through the gap: keyed out

    def test_soft_edge_ramp(self):
        img = torch.full((1, 32, 32, 3), 1.0)
        img[0, 10:22, 10:22] = 1.0 - 12 / 255           # 12 away from white: between T/2 = 8 and T = 16
        img[0, 14:18, 14:18] = 0.0
        (rgba, *_), _ = key(img)
        self.assertAlmostEqual(float(rgba[0, 11, 11, 3]), (12 - 8) / 8, places=3)
        self.assertEqual(float(rgba[0, 15, 15, 3]), 1.0)
        self.assertEqual(float(rgba[0, 0, 0, 3]), 0.0)

    def test_any_plain_colour(self):
        img = torch.zeros(1, 64, 64, 3)
        img[..., 1] = 0.8                                # flat green
        img[0, 20:40, 20:40] = torch.tensor([0.9, 0.2, 0.2])
        (rgba, *_), meta = key(img)
        self.assertEqual(meta["images"][0]["background"], [0, 204, 0])
        self.assertEqual(float(rgba[0, 30, 30, 3]), 1.0)
        self.assertEqual(float(rgba[0, 5, 5, 3]), 0.0)

    def test_crop_centres_each_object_on_one_size(self):
        a = torch.ones(64, 64, 3)
        a[10:20, 10:30] = 0.0                            # 20 x 10 object
        b = torch.ones(64, 64, 3)
        b[30:60, 40:50] = 0.0                            # 10 x 30 object
        (rgba, rgb, mask, info), meta = key(torch.stack([a, b]), crop=True, margin=2)
        self.assertEqual(tuple(rgba.shape), (2, 34, 24, 4))  # widest 20 + 4, tallest 30 + 4
        self.assertEqual(meta["images"][0]["box"], [8, 8, 32, 22])
        self.assertEqual(meta["images"][1]["box"], [38, 28, 52, 62])
        self.assertEqual(float(rgba[0, 0, 0, 3]), 0.0)
        self.assertEqual(float(rgba[0, 17, 12, 3]), 1.0)  # first object, centred
        self.assertEqual(tuple(rgb.shape), (2, 34, 24, 3))
        self.assertEqual(tuple(mask.shape), (2, 34, 24))

    def test_all_background(self):
        (rgba, *_), meta = key(torch.ones(1, 32, 32, 3), crop=True)
        self.assertEqual(meta["empty"], 1)
        self.assertEqual(float(rgba[..., 3].max()), 0.0)
        self.assertEqual(tuple(rgba.shape), (1, 32, 32, 4))

    def test_not_plain_border_is_reported(self):
        g = torch.Generator().manual_seed(0)
        (_, _, _, info), meta = key(torch.rand(1, 64, 64, 3, generator=g))
        self.assertEqual(meta["not_plain"], 1)
        self.assertIn("not plain", info)

    def test_rejects_bad_values(self):
        n = bk.HaDeSMossBackgroundKey()
        with self.assertRaises(ValueError):
            n.key(torch.ones(1, 32, 32, 3), 1, False, 8)
        with self.assertRaises(ValueError):
            n.key(torch.ones(1, 32, 32, 3), 16, False, -1)
        with self.assertRaises(ValueError):
            n.key(torch.ones(1, 4, 4, 3), 16, False, 8)

    def test_registered(self):
        pack = importlib.import_module(PACK)
        self.assertIn("HaDeSMossBackgroundKey", pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(pack.NODE_DISPLAY_NAME_MAPPINGS["HaDeSMossBackgroundKey"], "MOSS Background Key")


if __name__ == "__main__":
    unittest.main(argv=TEST_ARGV)
