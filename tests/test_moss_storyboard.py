"""MOSS Storyboard Split tests (CPU, no model): synthetic sheets with known gutters.

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_storyboard.py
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
sb = importlib.import_module(f"{PACK}.moss_storyboard_nodes")
common = importlib.import_module(f"{PACK}.moss_common")


def sheet(w, h, xs, ys, border=0, gutter=1.0, seed=0):
    """Noise panels, gutters given as [(start, end)] on each axis, a plain border of `border` px, all in the gutter colour."""
    g = torch.Generator().manual_seed(seed)
    img = torch.rand(1, h, w, 3, generator=g)
    for a, b in xs:
        img[:, :, a:b, :] = gutter
    for a, b in ys:
        img[:, a:b, :, :] = gutter
    if border:
        img[:, :border, :, :] = gutter
        img[:, -border:, :, :] = gutter
        img[:, :, :border, :] = gutter
        img[:, :, -border:, :] = gutter
    return img


def split(img, rows=2, columns=2, mode="find gutters", trim=0):
    out = sb.HaDeSMossStoryboardSplit().split(img, rows, columns, mode, trim)
    return out["result"], common.parse_info_meta(out["result"][4])


class StoryboardSplitTests(unittest.TestCase):
    def test_finds_off_centre_gutters(self):
        img = sheet(2048, 1152, [(1019, 1031)], [(569, 580)])  # where MOSS put them in the pilot, not at 1024 / 576
        (panels, count, w, h, info), meta = split(img)
        self.assertEqual(count, 4)
        self.assertEqual(meta["boxes"][0], [[0, 0, 1019, 569], [1031, 0, 2048, 569], [0, 580, 1019, 1152], [1031, 580, 2048, 1152]])
        self.assertEqual((w, h), (1017, 569))   # the smallest panel's size, the others centred in theirs
        self.assertEqual(tuple(panels.shape), (4, 569, 1017, 3))
        self.assertEqual(meta["missed_gutters"], 0)
        # no gutter pixel left in any panel: every column / row of a panel is noise
        for p in panels:
            self.assertGreater(float(p.mean(dim=-1).std(dim=0).min()), 0.05)
            self.assertGreater(float(p.mean(dim=-1).std(dim=1).min()), 0.05)

    def test_reading_order(self):
        img = torch.zeros(1, 400, 600, 3)
        for i, (x, y) in enumerate([(0, 0), (300, 0), (0, 200), (300, 200)]):
            img[:, y:y + 200, x:x + 300, :] = (i + 1) / 10
        (panels, *_), _ = split(img, mode="even grid")
        self.assertEqual([round(float(p.mean()), 2) for p in panels], [0.1, 0.2, 0.3, 0.4])

    def test_outer_border_of_the_gutter_colour_is_cut(self):
        img = sheet(1200, 800, [(595, 605)], [(395, 405)], border=12)
        _, meta = split(img)
        self.assertEqual(meta["boxes"][0][0], [12, 12, 595, 395])
        self.assertEqual(meta["boxes"][0][3], [605, 405, 1188, 788])

    def test_dark_picture_edge_is_kept(self):
        """A plain black stretch at the sheet's edge is picture, not a border: the gutters are white."""
        img = sheet(1200, 800, [(595, 605)], [(395, 405)])
        img[:, :, :20, :] = 0.0
        _, meta = split(img)
        self.assertEqual(meta["boxes"][0][0][0], 0)

    def test_wide_plain_stretch_is_not_a_gutter(self):
        """A plain band much wider than a gutter near the middle (e.g. a night sky down both rows) falls back to an even cut."""
        img = sheet(1200, 800, [(520, 680)], [(395, 405)], gutter=0.0)
        (panels, count, *_), meta = split(img)
        self.assertEqual(meta["missed_gutters"], 1)
        self.assertEqual(meta["boxes"][0][0][2], 600)
        self.assertEqual(count, 4)

    def test_no_gutters_falls_back_to_even_grid(self):
        img = sheet(1000, 600, [], [])
        (panels, count, w, h, info), meta = split(img)
        self.assertEqual(meta["missed_gutters"], 2)
        self.assertEqual((w, h), (500, 300))
        self.assertIn("not found (even cut)", info)

    def test_even_grid_ignores_gutters(self):
        img = sheet(2048, 1152, [(1019, 1031)], [(569, 580)])
        (_, _, w, h, _), meta = split(img, mode="even grid")
        self.assertEqual((w, h), (1024, 576))
        self.assertEqual(meta["missed_gutters"], 0)

    def test_one_row_of_three_and_trim(self):
        img = sheet(1536, 512, [(505, 515), (1020, 1030)], [])
        (panels, count, w, h, _), meta = split(img, rows=1, columns=3, trim=4)
        self.assertEqual(count, 3)
        self.assertEqual(meta["boxes"][0], [[0, 0, 505, 512], [515, 0, 1020, 512], [1030, 0, 1536, 512]])
        self.assertEqual((w, h), (497, 504))

    def test_batch_of_sheets(self):
        img = torch.cat([sheet(800, 600, [(395, 405)], [(295, 305)], seed=s) for s in (1, 2)])
        (panels, count, *_), meta = split(img)
        self.assertEqual(count, 8)
        self.assertEqual(len(meta["boxes"]), 2)

    def test_errors(self):
        with self.assertRaises(ValueError):
            split(torch.rand(1, 64, 64, 3), rows=8, columns=8)
        with self.assertRaises(ValueError):
            split(torch.rand(1, 200, 200, 3), mode="magic")
        with self.assertRaises(ValueError):
            split(torch.rand(1, 100, 100, 3), trim=40)

    def test_info_trailer(self):
        img = sheet(800, 600, [(395, 405)], [(295, 305)])
        (_, _, _, _, info), meta = split(img)
        self.assertEqual(meta["node"], "storyboard_split")
        self.assertTrue(info.startswith("HaDeS MOSS Storyboard Split | 800 x 600 | 2 x 2 | find gutters | 4 panels"))


if __name__ == "__main__":
    sys.argv = TEST_ARGV
    unittest.main()
