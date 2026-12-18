"""Regression tests for the outside audit of ed91888 (CPU, no model, no files).

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_audit_fixes.py
"""
import importlib
import json
import os
import sys
import types
import unittest
from unittest.mock import patch

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PACK_DIR))
TEST_ARGV, sys.argv = sys.argv, [sys.argv[0], "--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402

PACK = os.path.basename(PACK_DIR)
common = importlib.import_module(f"{PACK}.moss_common")
sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")
lora = importlib.import_module(f"{PACK}.moss_lora_nodes")
saver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
textcheck = importlib.import_module(f"{PACK}.moss_textcheck_nodes")
enhancer = importlib.import_module(f"{PACK}.moss_enhancer_nodes")
background = importlib.import_module(f"{PACK}.moss_background_nodes")
imgcmp = importlib.import_module(f"{PACK}.moss_imagecompare_nodes")
compare = importlib.import_module(f"{PACK}.moss_compare_nodes")


def prompt_for(n):
    return {"1": {"class_type": "HaDeSMossLoader", "inputs": {"n": n}}}


class Registry(unittest.TestCase):
    def test_read_info_is_not_evicted_first(self):
        """M1: an info read by a later node (a cached Loader) stays while newer infos come in."""
        common._INFO_REGISTRY.clear()
        info = common.format_info("x", "loader", model_file="a.safetensors")
        common.record_info(prompt_for(-1), "1", info)
        for i in range(common._INFO_REGISTRY_MAX - 1):
            common.record_info(prompt_for(i), "1", info)
        self.assertIsNotNone(common.recorded_info(prompt_for(-1), "1"))  # read: moved to the newest end
        common.record_info(prompt_for(10 ** 6), "1", info)  # one over the limit evicts the oldest unread one
        self.assertIsNotNone(common.recorded_info(prompt_for(-1), "1"))
        self.assertIsNone(common.recorded_info(prompt_for(0), "1"))
        common._INFO_REGISTRY.clear()

    def test_full_path_value_error_is_none(self):
        """M27: a metadata path that cannot be joined (another drive) is not found, not a crash."""
        with patch("folder_paths.get_full_path", side_effect=ValueError("path is on mount 'D:'")):
            self.assertIsNone(common.full_path("loras", "D:/x.safetensors"))


class Embedder(unittest.TestCase):
    def test_width_from_module_not_cached_weight(self):
        """A2: a weight left widened by an earlier control run does not count as this model's width."""
        emb = torch.nn.Linear(128, 16, bias=False)
        emb.weight = torch.nn.Parameter(torch.zeros(16, 384))  # stale widened weight
        model = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(video_embedder=emb)), patches={})
        self.assertEqual(sampler.embedder_width(model), 128)


class ApplyLora(unittest.TestCase):
    def test_strength_zero_returns_the_model(self):
        sentinel = object()
        self.assertIs(lora.apply_lora(sentinel, "x.safetensors", 0), sentinel)

    def test_one_read_metadata_and_embedder_fit(self):
        """A3: one read, the metadata attached, and the widened-embedder fit run (as Multi-LoRA)."""
        calls = []

        class FakeModel:
            def clone(self):
                return self

            def add_patches(self, p, s):
                calls.append(("patches", p, s))

            def set_attachments(self, k, v):
                calls.append(("attach", k, v))

        m = FakeModel()
        with patch("folder_paths.get_full_path_or_raise", return_value="x"), \
                patch("comfy.utils.load_torch_file", return_value=({"k": 1}, {"ss": "1"})) as load, \
                patch.object(lora, "load_lora_patches", return_value={"p": 1}), \
                patch.object(lora, "fit_widened_embedder", side_effect=lambda mm: calls.append(("fit",))):
            out = lora.apply_lora(m, "x.safetensors", 0.8)
        self.assertIs(out, m)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(calls, [("patches", {"p": 1}, 0.8), ("attach", "lora_metadata", {"ss": "1"}), ("fit",)])


class SaverTokens(unittest.TestCase):
    def test_unknown_size_left_for_comfyui(self):
        """M3: with no size in the metadata, %width% / %height% stay for get_save_image_path to fill."""
        out = saver.expand_tokens("img_%width%x%height%", [])
        self.assertEqual(out, "img_%width%x%height%")


class TextCheckLayout(unittest.TestCase):
    def test_bad_boxes_raise_clear_errors(self):
        """M32: booleans, NaN and non-list items are refused with the node's message, not a crash later."""
        good = {"width": 100, "height": 100, "items": [{"text": "A", "bbox": [0, 0, 10, 10]}]}
        self.assertEqual(textcheck.layout_items(json.dumps(good))[2][0][0], "A")
        for items in ([{"text": "A", "bbox": [True, 0, 10, 10]}], "abc"):
            with self.assertRaises(ValueError):
                textcheck.layout_items(json.dumps({**good, "items": items}))
        with self.assertRaises(ValueError):
            textcheck.layout_items('{"width": 100, "height": 100, "items": [{"text": "A", "bbox": [NaN, 0, 10, 10]}]}')
        with self.assertRaises(ValueError):
            textcheck.layout_items(json.dumps({**good, "width": True}))


class EnhancerDraft(unittest.TestCase):
    def test_null_caption_is_not_none_text(self):
        """M24 / M31: a null caption is not the word None; items that are not a list are no items."""
        draft, _ = enhancer.fit_draft({"summary": {"caption": "a cat"}, "items": [
            {"label": "object", "caption": None, "bbox": [0, 0, 10, 10]}, {"label": "object", "caption": None}]}, 64, 64)
        self.assertNotIn("None", json.dumps(draft))
        with self.assertRaises(ValueError):  # no usable item, said by the node, not a crash on a string's characters
            enhancer.fit_draft({"summary": {"caption": "a cat"}, "items": "oops"}, 64, 64)


class BackgroundCrop(unittest.TestCase):
    def test_crop_padding_takes_the_background_colour(self):
        """M20: the padding round a smaller crop is the image's background, not white."""
        img = torch.zeros(2, 64, 64, 3)
        img[:] = torch.tensor([0.0, 0.5, 0.0])
        img[0, 20:44, 20:44] = torch.tensor([1.0, 0.0, 0.0])  # 24 px item
        img[1, 10:54, 10:54] = torch.tensor([1.0, 0.0, 0.0])  # 44 px item: image 0's crop gets padding
        rgba = background.HaDeSMossBackgroundKey().key(img, 24, True, 0)["result"][0]
        corner = rgba[0, 0, 0, :3]
        self.assertTrue(torch.allclose(corner, torch.tensor([0.0, 0.5, 0.0]), atol=0.01), corner)

    def test_nan_pixels(self):
        """M19: NaN pixels do not break the key."""
        img = torch.ones(1, 32, 32, 3)
        img[0, 5, 5] = float("nan")
        alpha, _, _ = background.key_one(img[0], 24)
        self.assertFalse(bool(torch.isnan(alpha).any()))


class ImageCompare(unittest.TestCase):
    def test_out_of_range_inputs_clamped(self):
        """M21: values outside 0-1 on one side compare as the clamped image."""
        a = torch.full((16, 16, 3), 1.5)
        b = torch.ones(16, 16, 3)
        stats = imgcmp.compare(a, b, 1)[0]
        self.assertEqual(json.dumps(stats).count("nan"), 0)
        self.assertTrue(all(v == 0 or not isinstance(v, (int, float)) or k not in ("changed", "changed_pct")
                            for k, v in stats.items()), stats)


class CompareSheet(unittest.TestCase):
    def test_bfloat16_converts(self):
        """M14: a bfloat16 image converts for the sheet."""
        self.assertEqual(compare.to_pil(torch.zeros(4, 4, 3, dtype=torch.bfloat16)).size, (4, 4))


if __name__ == "__main__":
    sys.argv = TEST_ARGV
    unittest.main(verbosity=2)
