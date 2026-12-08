"""MOSS Image Compare tests: the figures on images whose differences are known (CPU, no model).

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_imagecompare.py
"""
import importlib
import os
import sys
import tempfile
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PACK_DIR))
TEST_ARGV, sys.argv = sys.argv, [sys.argv[0], "--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402
import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="hades_moss_compare_tests_")
folder_paths.set_temp_directory(TMP)  # previews go here, never to the host ComfyUI's temp folder

PACK = os.path.basename(PACK_DIR)
ic = importlib.import_module(f"{PACK}.moss_imagecompare_nodes")
common = importlib.import_module(f"{PACK}.moss_common")


def picture(h=64, w=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, h // 8, w // 8, 3, generator=g)
    return torch.nn.functional.interpolate(base.movedim(-1, 1), size=(h, w), mode="bilinear", align_corners=False).movedim(1, -1)


def run(a, b, threshold=8, mask=None):
    out = ic.HaDeSMossImageCompare().compare(a, b, threshold, mask)
    diff, changed, info = out["result"]
    return out["ui"], diff, changed, common.parse_info_meta(info), info


class TestFigures(unittest.TestCase):
    def test_identical(self):
        a = picture()
        ui, diff, changed, meta, info = run(a, a.clone())
        p = meta["pairs"][0]
        self.assertTrue(p["identical"])
        self.assertEqual((p["all"]["max_diff"], p["all"]["changed_pct"], p["all"]["psnr"], p["box"]), (0, 0.0, None, None))
        self.assertAlmostEqual(p["ssim"], 1.0, places=4)
        self.assertEqual(float(changed.max()), 0.0)
        self.assertIn("IDENTICAL", info)

    def test_changed_patch_box_share_and_mask(self):
        a = picture()
        b = a.clone()
        b[0, 10:20, 5:15, :] = (b[0, 10:20, 5:15, :] + 0.5).clamp(0, 1) * 0 + 1.0  # a white 10 x 10 patch
        changed_px = int(((a - b).abs().amax(-1) * 255 > 8).sum())
        mask = torch.zeros(1, 64, 48)
        mask[0, 8:24, 2:20] = 1.0
        ui, diff, changed, meta, info = run(a, b, mask=mask)
        p = meta["pairs"][0]
        self.assertFalse(p["identical"])
        self.assertEqual(p["box"], [5, 10, 15, 20])
        self.assertAlmostEqual(p["all"]["changed_pct"], round(changed_px / (64 * 48) * 100, 3), places=3)
        self.assertEqual(p["outside_mask"]["max_diff"], 0)  # nothing changed outside the mask
        self.assertIsNone(p["outside_mask"]["psnr"])
        self.assertGreater(p["inside_mask"]["mean_diff"], p["all"]["mean_diff"])
        self.assertEqual(p["inside_mask"]["pixels"] + p["outside_mask"]["pixels"], 64 * 48)
        self.assertEqual(tuple(diff.shape), (1, 64, 48, 3))
        self.assertEqual(int(changed.sum()), changed_px)
        self.assertIn("outside the mask", info)
        for key in ("a_images", "b_images", "diff_images", "text"):
            self.assertIn(key, ui)

    def test_threshold(self):
        a = picture()
        b = (a + 4 / 255).clamp(0, 1)
        self.assertEqual(run(a, b, threshold=8)[3]["pairs"][0]["all"]["changed_pct"], 0.0)
        self.assertGreater(run(a, b, threshold=2)[3]["pairs"][0]["all"]["changed_pct"], 90.0)

    def test_psnr_and_colour_shift(self):
        a = torch.full((1, 32, 32, 3), 0.5)
        b = a.clone()
        b[..., 0] += 10 / 255
        p = run(a, b)[3]["pairs"][0]["all"]
        self.assertEqual(p["color_shift"], [10.0, 0.0, 0.0])
        mse = (10 / 255) ** 2 / 3
        self.assertAlmostEqual(p["psnr"], 10 * torch.log10(torch.tensor(1 / mse)).item(), places=1)

    def test_sharpness_and_ssim_of_a_blur(self):
        g = torch.Generator().manual_seed(3)
        a = torch.rand(1, 64, 64, 3, generator=g)
        b = torch.nn.functional.avg_pool2d(a.movedim(-1, 1), 3, stride=1, padding=1, count_include_pad=False).movedim(1, -1)
        p = run(a, b)[3]["pairs"][0]
        self.assertLess(p["all"]["sharpness_ratio"], 0.5)
        self.assertLess(p["ssim"], 0.9)
        self.assertGreater(run(b, a)[3]["pairs"][0]["all"]["sharpness_ratio"], 2.0)

    def test_sizes_batches_and_alpha(self):
        a = torch.cat([picture(seed=1), picture(seed=2)])
        b = torch.cat([picture(h=32, w=24, seed=1), picture(h=32, w=24, seed=2)])
        b = torch.cat([b, torch.ones(2, 32, 24, 1)], dim=-1)
        ui, diff, changed, meta, info = run(a, b)
        self.assertEqual(len(meta["pairs"]), 2)
        self.assertEqual(tuple(diff.shape), (2, 64, 48, 3))
        self.assertIn("scaled to A's 48x64", info)
        one = run(a[:1], a)[3]  # one reference against a batch: the same A for each
        self.assertEqual([p["identical"] for p in one["pairs"]], [True, False])

    def test_empty_mask_region(self):
        a = picture()
        ui, diff, changed, meta, info = run(a, a, mask=torch.zeros(1, 64, 48))
        self.assertIsNone(meta["pairs"][0]["inside_mask"])
        self.assertIn("inside the mask: no pixels", info)


    def test_zoom_box(self):
        self.assertIsNone(ic.zoom_box(None, 100, 100))
        self.assertEqual(ic.zoom_box([40, 40, 60, 60], 100, 100), [34, 34, 66, 66])  # grown x1.6
        self.assertEqual(ic.zoom_box([49, 49, 51, 51], 100, 200), [37, 25, 62, 75])  # at least a quarter of each side
        self.assertEqual(ic.zoom_box([0, 0, 50, 50], 100, 100), [0, 0, 65, 65])  # clamped to the image
        ui = run(picture(), picture(seed=4))[0]
        self.assertEqual(len(ui["box"]), 1)


if __name__ == "__main__":
    sys.argv = TEST_ARGV
    unittest.main(verbosity=2)
