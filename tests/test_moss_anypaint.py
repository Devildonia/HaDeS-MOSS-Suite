"""MOSS AnyPaint tests (CPU, no model): the canvas, the reference, the latent mask, the reference placement and the model patch.
The same images as the moss-anypaint nodes on the twelve showcase cases were checked with the model (tools/RESULTS.md).

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_anypaint.py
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

import comfy.ldm.flux.math  # noqa: E402
import comfy.model_patcher  # noqa: E402

PACK = os.path.basename(PACK_DIR)
ap = importlib.import_module(f"{PACK}.moss_anypaint_nodes")


def picture(h=100, w=140):
    """A left half red and right half blue picture, so medians and placement are easy to read."""
    img = torch.zeros(1, h, w, 3)
    img[..., : w // 2, 0] = 0.8
    img[..., w // 2:, 2] = 0.6
    return img


class CanvasTests(unittest.TestCase):
    def test_outpaint_canvas_size_and_masks(self):
        img = picture()
        ref, canvas, gen, keep = ap.prepare_canvas(img, None, 32, 0, 48, 16, 384, 32)
        # 140 + 32 + 48 = 220 -> 224; 100 + 16 = 116 -> 128 (rounded up on the right / bottom)
        self.assertEqual(tuple(canvas.shape), (1, 128, 224, 3))
        self.assertEqual(tuple(gen.shape), (1, 128, 224))
        self.assertTrue(bool((gen[0, :, :32] == 1).all()))          # the left padding is drawn
        self.assertTrue(bool((gen[0, :100, 32:172] == 0).all()))     # the source is not
        self.assertTrue(bool((gen[0, 100:] == 1).all()))             # bottom padding and alignment rows
        # the seam: 32 px of the source along the padding are redrawn, the middle is kept
        self.assertEqual(float(keep[0, 50, 32 + 10]), 0.0)
        self.assertEqual(float(keep[0, 50, 32 + 70]), 1.0)
        self.assertTrue(torch.allclose(canvas[0, :100, 32:172], img[0], atol=1 / 255))

    def test_inpaint_mask_has_no_seam_and_median_fill(self):
        img = picture()
        mask = torch.zeros(1, 100, 140)
        mask[:, 40:60, 80:120] = 1.0
        ref, canvas, gen, keep = ap.prepare_canvas(img, mask, 0, 0, 0, 0, 384, 32)
        self.assertEqual(tuple(canvas.shape), (1, 112, 144, 3))      # aligned up, no resize of the source
        self.assertEqual(float(keep[0, 50, 70]), 1.0)                 # beside the mask: kept, no seam band inside
        self.assertEqual(float(keep[0, 50, 100]), 0.0)
        # the reference is small enough here to stay at full size; the masked area is the median colour of what is kept
        self.assertEqual(tuple(ref.shape), (1, 112, 144, 3))
        fill = ref[0, 50, 100]
        self.assertFalse(torch.allclose(fill, img[0, 50, 100], atol=0.05))

    def test_reference_long_side_and_multiples_of_16(self):
        img = picture(600, 1000)
        ref, canvas, gen, keep = ap.prepare_canvas(img, None, 0, 0, 200, 0, 384, 32)
        self.assertEqual(max(ref.shape[1], ref.shape[2]), 384)
        self.assertEqual(ref.shape[1] % 16, 0)
        self.assertEqual(ref.shape[2] % 16, 0)

    def test_errors(self):
        img = picture(96, 144)   # a multiple of 16: no alignment strip to draw either
        with self.assertRaises(ValueError):
            ap.prepare_canvas(img, torch.zeros(1, 96, 144), 0, 0, 0, 0, 384, 32)   # nothing to draw
        with self.assertRaises(ValueError):
            ap.prepare_canvas(img.repeat(3, 1, 1, 1), torch.ones(2, 96, 144), 0, 0, 0, 0, 384, 32)

    def test_latent_mask_redraws_a_latent_pixel_touched_at_all(self):
        keep = torch.ones(1, 32, 32)
        keep[0, 0, 0] = 0.0   # one image pixel to redraw
        nm = ap.latent_noise_mask(keep, 2, 2)
        self.assertEqual(tuple(nm.shape), (1, 1, 2, 2))
        self.assertEqual(float(nm[0, 0, 0, 0]), 1.0)
        self.assertEqual(float(nm.sum()), 1.0)


class FakeDit(torch.nn.Module):
    rope_axes_dim = (16, 16, 48, 48)

    def rope(self, h, w, text_len, device, transformer_options={}, ref_shapes=(), f_offset=0):
        return "core rope"


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = FakeDit()

    def extra_conds(self, **kwargs):
        return {"seen": sorted(kwargs)}


class PlacementTests(unittest.TestCase):
    def test_reference_on_the_image_grid(self):
        # a reference as large as the image sits on the core's centred grid; a half-size one is spread over the same area
        dit = FakeDit()
        pe = ap.reference_pe(dit, [(4, 6)], (8, 12), 7, "cpu")
        ids = torch.zeros(1, 24, 4)
        y, x = torch.meshgrid(torch.arange(4.), torch.arange(6.), indexing="ij")
        ids[..., 0] = 1
        ids[..., 1] = 7
        ids[..., 2] = (y.flatten() + .5) * 2 - .5 - 3.5
        ids[..., 3] = (x.flatten() + .5) * 2 - .5 - 5.5
        want = torch.cat([comfy.ldm.flux.math.rope(ids[..., a], d, 10000) for a, d in enumerate(dit.rope_axes_dim)], dim=-3)
        self.assertTrue(torch.equal(pe, want.unsqueeze(1).transpose(1, 2).contiguous()))
        # the first token covers rows 0-1 and columns 0-1 of the image: its centre is at -3 / -5 on the image's centred grid
        self.assertAlmostEqual(float(ids[0, 0, 2]), -3.0)
        self.assertAlmostEqual(float(ids[0, 0, 3]), -5.0)

    def test_patch_only_on_the_copy(self):
        model = comfy.model_patcher.ModelPatcher(FakeModel(), torch.device("cpu"), torch.device("cpu"))
        patched = ap.anypaint_model(model)
        self.assertIn("extra_conds", patched.object_patches)
        self.assertIn("diffusion_model.rope", patched.object_patches)
        self.assertEqual(model.object_patches, {})
        # without an AnyPaint reference the conditioning goes through unchanged
        self.assertEqual(patched.object_patches["extra_conds"](a=1)["seen"], ["a"])
        # the rope answers as the core's for everything but the reference-only call made while the keys are computed
        self.assertEqual(patched.object_patches["diffusion_model.rope"](4, 4, 3, "cpu"), "core rope")


class RegistrationTests(unittest.TestCase):
    def test_registered(self):
        pack = importlib.import_module(PACK)
        self.assertIn("HaDeSMossAnyPaint", pack.NODE_CLASS_MAPPINGS)
        self.assertEqual(pack.NODE_DISPLAY_NAME_MAPPINGS["HaDeSMossAnyPaint"], "MOSS AnyPaint")
        self.assertEqual(ap.HaDeSMossAnyPaint.CATEGORY, "HaDeS/MOSS/2 Fix and Guide")


class SaverTests(unittest.TestCase):
    """MOSS AnyPaint samples by itself: with no MOSS KSampler the Image Saver takes the settings, the size and %seed% from its info,
    and lists the AnyPaint LoRA and the turbo (found on the example: an empty %seed% and a missing-settings note)."""

    def test_saver_reads_anypaint_info(self):
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        meta = {"node": "anypaint", "canvas": [1536, 1024], "steps": 8, "cfg": 1.0, "flow_shift": 5.0, "sampler": "euler", "scheduler": "simple", "seed": 7,
                "lora": "moss_anypaint_rank32.safetensors", "lora_strength": 1.0, "lora_sig": [1, 2],
                "turbo": "turbo.safetensors", "turbo_strength": 1.0, "turbo_sig": [3, 4]}
        params, notes = isaver.a1111_parameters([meta], "A beach.", "", with_hashes=False)
        self.assertIn("Steps: 8, Sampler: euler, Schedule type: simple, CFG scale: 1, Seed: 7, Size: 1536x1024", params)
        self.assertIn("Shift: 5", params)
        self.assertFalse(any("sampling settings" in n for n in notes))
        self.assertEqual(isaver.expand_tokens("MOSS/x_%seed%_%width%", [meta]), "MOSS/x_7_1536")
        self.assertEqual(isaver.resources([meta]), [("lora", "loras", "moss_anypaint_rank32.safetensors", 1.0),
                                                    ("lora", "loras", "turbo.safetensors", 1.0)])
        self.assertEqual(isaver.recorded_sigs([meta]), {("loras", "moss_anypaint_rank32.safetensors"): [1, 2],
                                                        ("loras", "turbo.safetensors"): [3, 4]})
        # a KSampler before it still gives the settings
        ks = {"node": "ksampler", "steps": 25, "sampler": "er_sde", "scheduler": "simple", "cfg": 2.5, "seed": 3, "width": 64, "height": 64}
        self.assertEqual(isaver.sampler_meta([ks, meta]), ks)


if __name__ == "__main__":
    unittest.main(argv=TEST_ARGV)
