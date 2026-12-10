"""MOSS Face Detailer tests: box parsing, crops, masks and the whole node with a fake text encoder, VAE and sampler (CPU, no model).

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_detailer.py
"""
import importlib
import os
import sys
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
det = importlib.import_module(f"{PACK}.moss_detailer_nodes")
common = importlib.import_module(f"{PACK}.moss_common")


class FakeClip:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def tokenize(self, text, **kw):
        self.calls.append((text, kw))
        return {"t": text}

    def generate(self, tokens, **kw):
        return [1]

    def decode(self, ids):
        return self.answer


class SeqClip(FakeClip):
    """Answers in turn (the face list, then the eyes in each face's crop)."""

    def __init__(self, answers):
        super().__init__(None)
        self.answers = list(answers)

    def decode(self, ids):
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


class FakeVae:
    """Encode: 1/16 size, 4 channels. Decode: a flat 0.9 image of the latent's size x 16."""

    def encode(self, pixels):
        return torch.zeros(pixels.shape[0], 4, pixels.shape[1] // 16, pixels.shape[2] // 16)

    def decode(self, samples):
        return torch.full((samples.shape[0], samples.shape[2] * 16, samples.shape[3] * 16, 3), 0.9)


def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
    fake_ksampler.calls.append({"seed": seed, "steps": steps, "cfg": cfg, "denoise": denoise, "shape": tuple(latent["samples"].shape),
                                "mask": latent.get("noise_mask")})
    return (dict(latent),)


class TestParts(unittest.TestCase):
    def test_parse_bbox_2d_and_bare_lists(self):
        text = '```json\n[{"bbox_2d": [461, 157, 541, 245], "label": "human face"}]\n```'
        b = det.parse_boxes(text, 1152, 1536)
        self.assertEqual(len(b), 1)
        self.assertAlmostEqual(b[0][0], 461 * 1.152)
        self.assertAlmostEqual(b[0][3], 245 * 1.536)
        self.assertEqual(len(det.parse_boxes("[[0, 0, 500, 500], [600, 600, 700, 700]]", 100, 100)), 2)

    def test_parse_drops_empty_and_clamps(self):
        self.assertEqual(det.parse_boxes("[]", 100, 100), [])
        self.assertEqual(det.parse_boxes("[10, 10, 10, 50]", 100, 100), [])  # no width
        b = det.parse_boxes("[900, -20, 1200, 100]", 100, 100)[0]
        self.assertEqual((b[0], b[1], b[2], b[3]), (90.0, 0.0, 100.0, 10.0))
        b = det.parse_boxes("[500, 500, 100, 100]", 100, 100)[0]  # swapped corners
        self.assertEqual(b, (10.0, 10.0, 50.0, 50.0))

    def test_crop_region_grows_and_clamps(self):
        self.assertEqual(det.crop_region((40, 40, 60, 60), 100, 100, 2.0), (30, 30, 70, 70))
        self.assertEqual(det.crop_region((0, 0, 20, 20), 100, 100, 2.0), (0, 0, 30, 30))

    def test_sample_size_multiple_of_16(self):
        self.assertEqual(det.sample_size(408, 408, 1024), (1024, 1024))
        w, h = det.sample_size(300, 200, 1024)
        self.assertEqual((w % 16, h % 16, w), (0, 0, 1024))

    def test_mask_covers_face_and_fades_at_crop_edge(self):
        box, region = (40.0, 40.0, 60.0, 60.0), (20, 20, 80, 80)
        m = det.face_mask(box, region, 0)
        self.assertEqual(tuple(m.shape), (60, 60))
        self.assertEqual(float(m[30, 30]), 1.0)  # face centre
        self.assertEqual(float(m[20, 20]), 0.0)  # box corner (40, 40): the ellipse sits inside the box
        self.assertEqual(float(m[30, 21]), 1.0)  # middle of the box's left side
        self.assertEqual(float(m[0, 0]), 0.0)
        soft = det.face_mask(box, region, 8)
        self.assertEqual(float(soft[0, :].max()), 0.0)  # nothing left at the crop's border
        self.assertEqual(float(soft[:, -1].max()), 0.0)
        self.assertGreater(float(soft[30, 30]), 0.99)

    def test_plain_conditioning_refuses_control_and_reference(self):
        det.plain_conditioning([[torch.zeros(1), {}]], [[torch.zeros(1), {}]])
        with self.assertRaises(ValueError):
            det.plain_conditioning([[torch.zeros(1), {"concat_latent_image": torch.zeros(1)}]], [])
        with self.assertRaises(ValueError):
            det.plain_conditioning([], [[torch.zeros(1), {"reference_latents": [torch.zeros(1)]}]])


class TestNode(unittest.TestCase):
    def run_node(self, answer, image=None, **kw):
        fake_ksampler.calls = []
        image = torch.full((1, 320, 240, 3), 0.2) if image is None else image
        args = dict(image=image, model=object(), clip=FakeClip(answer) if answer is not None else None, vae=FakeVae(), positive=[[torch.zeros(1), {}]],
                    negative=[[torch.zeros(1), {}]], seed=5, denoise=0.5, steps=8, cfg=1.0, crop_factor=1.6, crop_size=1024,
                    feather=4, max_faces=8)
        args.update(kw)
        with patch.object(det.nodes, "common_ksampler", fake_ksampler):
            return det.HaDeSMossFaceDetailer().detail(**args)

    def test_redraws_face_only(self):
        img, mask, boxes, info = self.run_node('[{"bbox_2d": [400, 200, 600, 400]}]')
        self.assertEqual(len(fake_ksampler.calls), 1)
        call = fake_ksampler.calls[0]
        self.assertEqual((call["seed"], call["steps"], call["denoise"]), (5, 8, 0.5))
        self.assertEqual(call["shape"][2] * 16 % 16, 0)
        self.assertEqual(max(call["shape"][2:]) * 16, 1024)  # crop sampled at crop_size
        self.assertIsNotNone(call["mask"])
        self.assertGreater(float(img[0, 96, 120, 0]), 0.85)  # face centre (y 0.3 x 320, x 0.5 x 240) redrawn
        self.assertAlmostEqual(float(img[0, 5, 5, 0]), 0.2)  # far from the face untouched
        self.assertEqual(tuple(mask.shape), (1, 320, 240))
        self.assertEqual(tuple(boxes.shape), (1, 320, 240, 3))
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["node"], meta["found"], meta["redrawn"]), ("face_detailer", 1, 1))

    def test_no_face_returns_image_unchanged(self):
        image = torch.rand(1, 64, 64, 3)
        img, mask, boxes, info = self.run_node("[]", image=image)
        self.assertTrue(torch.equal(img, image))
        self.assertEqual(float(mask.max()), 0.0)
        self.assertEqual(fake_ksampler.calls, [])
        self.assertIn("0 faces found", info)

    def test_max_faces_keeps_the_largest_and_seeds_count_up(self):
        answer = "[[100, 100, 200, 200], [500, 500, 800, 800], [700, 50, 760, 110]]"
        img, mask, boxes, info = self.run_node(answer, max_faces=2)
        self.assertEqual([c["seed"] for c in fake_ksampler.calls], [5, 6])
        meta = common.parse_info_meta(info)
        faces = meta["images"][0]["faces"]
        self.assertEqual(faces[0]["box"], [120, 160, 192, 256])  # largest first
        self.assertEqual(faces[2]["skipped"], "max_faces")

    def test_face_crop_larger_than_crop_size_is_left(self):
        img, mask, boxes, info = self.run_node("[[100, 100, 900, 900]]", crop_size=512, image=torch.full((1, 1024, 1024, 3), 0.2))
        self.assertEqual(fake_ksampler.calls, [])
        self.assertIn("already larger than crop_size", info)

    def test_turbo_settings_used(self):
        turbo = {"lora_name": "t.safetensors", "strength": 1.0, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                 "enabled": True}
        with patch.object(det, "load_lora_patches"), patch.object(det.nodes.LoraLoaderModelOnly, "load_lora_model_only",
                                                                    return_value=("patched",)):
            img, mask, boxes, info = self.run_node("[[400, 200, 600, 400]]", turbo=turbo, steps=25, cfg=3.0)
        self.assertEqual((fake_ksampler.calls[0]["steps"], fake_ksampler.calls[0]["cfg"]), (4, 1.0))
        self.assertIn("turbo t.safetensors", info)

    def test_batch_and_alpha(self):
        image = torch.full((2, 128, 128, 4), 0.2)
        img, mask, boxes, info = self.run_node("[[400, 400, 600, 600]]", image=image)
        self.assertEqual(tuple(img.shape), (2, 128, 128, 4))
        self.assertEqual(tuple(mask.shape), (2, 128, 128))
        self.assertEqual([c["seed"] for c in fake_ksampler.calls], [5, 6])

    def test_refuses_a_clip_that_cannot_generate(self):
        with self.assertRaises(ValueError):
            self.run_node("[]", clip=object())


    # audit 1.0.5 (2026-12-08) #4, #5, #6, #13
    def test_denoise_zero_returns_the_image_untouched(self):
        image = torch.rand(1, 320, 240, 3)
        img, mask, boxes, info = self.run_node("[[400, 200, 600, 400]]", image=image, denoise=0.0)
        self.assertTrue(torch.equal(img, image))
        self.assertEqual(fake_ksampler.calls, [])
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["found"], meta["redrawn"]), (1, 0))
        self.assertEqual(meta["images"][0]["faces"][0]["skipped"], "denoise 0")

    def test_max_faces_counts_only_faces_redrawn(self):
        # 640 x 640, crop_size 512: the large face's crop is too big and skipped, the small one still fits max_faces 1
        img, mask, boxes, info = self.run_node("[[100, 100, 900, 900], [10, 10, 110, 110]]", image=torch.full((1, 640, 640, 3), 0.2),
                                               crop_size=512, max_faces=1)
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["found"], meta["redrawn"]), (2, 1))
        self.assertIn("already larger", meta["images"][0]["faces"][0]["skipped"])
        self.assertEqual(len(fake_ksampler.calls), 1)

    def test_repeated_box_is_one_face(self):
        img, mask, boxes, info = self.run_node("[[400, 200, 600, 400], [400, 200, 600, 400], [402, 201, 601, 402]]")
        self.assertEqual(len(fake_ksampler.calls), 1)
        self.assertEqual(common.parse_info_meta(info)["found"], 1)

    def test_unreadable_answer_is_reported(self):
        image = torch.rand(1, 64, 64, 3)
        img, mask, boxes, info = self.run_node("invalid output", image=image)
        self.assertTrue(torch.equal(img, image))
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["unreadable"], meta["images"][0]["read"]), (1, "unreadable"))
        self.assertIn("answer not understood", info)
        meta = common.parse_info_meta(self.run_node("[]", image=image)[3])
        self.assertEqual((meta["unreadable"], meta["images"][0]["read"]), (0, "none"))

    def test_seed_wraps_inside_the_widget_range(self):
        self.run_node("[[100, 100, 300, 300], [600, 600, 800, 800]]", seed=0xFFFFFFFFFFFFFFFF)
        self.assertEqual([c["seed"] for c in fake_ksampler.calls], [0xFFFFFFFFFFFFFFFF, 0])

    # 1.0.7: target face / eyes / hands (tools/RESULTS.md, 2026-12-10)
    def test_target_hands_asks_for_hands_with_a_wider_crop(self):
        clip = FakeClip("[[400, 200, 600, 400]]")
        img, mask, boxes, info = self.run_node(None, clip=clip, target="hands")
        self.assertIn("human hand", clip.calls[0][0])
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["target"], meta["found"], meta["redrawn"]), ("hands", 1, 1))
        # box 48 x 64 px (240 x 320 image); crop x1.7 -> 82 x 108 (x1.6 would be 77 x 102)
        x1, y1, x2, y2 = meta["images"][0]["faces"][0]["crop"]
        self.assertEqual((x2 - x1, y2 - y1), (82, 108))
        self.assertIn("1 hand found", info)
        # the hand's ellipse reaches the box's corner (1.41 x), the face's does not
        hand_corner = float(mask[0, 64 + 3, 96 + 3])
        face_mask = self.run_node("[[400, 200, 600, 400]]")[1]
        self.assertGreater(hand_corner, float(face_mask[0, 64 + 3, 96 + 3]))

    def test_target_eyes_redraws_only_the_eyes_found_in_the_face_crop(self):
        clip = SeqClip(["[[400, 200, 600, 400]]", "[[300, 300, 450, 400], [550, 300, 700, 400]]"])
        img, mask, boxes, info = self.run_node(None, clip=clip, target="eyes")
        self.assertIn("human face", clip.calls[0][0])
        self.assertIn("human eye", clip.calls[1][0])
        self.assertEqual(tuple(clip.calls[1][1]["image"].shape[1:3]), tuple(c * 16 for c in fake_ksampler.calls[0]["shape"][2:]))
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["target"], meta["found"], meta["redrawn"]), ("eyes", 1, 1))
        self.assertEqual(meta["images"][0]["faces"][0]["eyes"], 2)
        self.assertIn("eyes redrawn in 1", info)
        # the face's centre (between the eyes, below them) is left; the face box's mask under target face covers it
        self.assertAlmostEqual(float(img[0, 112, 120, 0]), 0.2, places=3)
        self.assertGreater(float(mask.sum()), 0.0)
        self.assertLess(float(mask.sum()), float(self.run_node("[[400, 200, 600, 400]]")[1].sum()))

    def test_target_eyes_without_eyes_leaves_the_face(self):
        image = torch.rand(1, 320, 240, 3)
        img, mask, boxes, info = self.run_node(None, image=image, clip=SeqClip(["[[400, 200, 600, 400]]", "[]"]), target="eyes")
        self.assertTrue(torch.equal(img, image))
        self.assertEqual(fake_ksampler.calls, [])
        self.assertIn("no eyes found", info)

    def test_target_eyes_unreadable_answer_is_not_no_eyes(self):
        # audit 38b8f4f M2: an eye answer that could not be read is reported apart from an empty list
        img, mask, boxes, info = self.run_node(None, clip=SeqClip(["[[400, 200, 600, 400]]", "unparseable answer"]), target="eyes")
        meta = common.parse_info_meta(info)
        self.assertEqual(meta["images"][0]["faces"][0]["eye_read"], "unreadable")
        self.assertEqual(meta["eye_unreadable"], 1)
        self.assertIn("eye answer not understood", info)
        self.assertNotIn("no eyes found", info)
        meta = common.parse_info_meta(self.run_node(None, clip=SeqClip(["[[400, 200, 600, 400]]", "[]"]), target="eyes")[3])
        self.assertEqual(meta["images"][0]["faces"][0]["eye_read"], "none")
        self.assertNotIn("eye_unreadable", meta)

    def test_turbo_shift_used_and_recorded(self):
        # audit 38b8f4f M3: the shift the turbo asks for (Faithful 9) reaches the faces as it reaches the KSampler
        turbo = {"lora_name": "t.safetensors", "strength": 1.0, "steps": 4, "cfg": 3.5, "sampler_name": "euler", "scheduler": "simple",
                 "enabled": True, "shift": 9.0}
        shifted = []
        with patch.object(det, "load_lora_patches"), patch.object(det.nodes.LoraLoaderModelOnly, "load_lora_model_only",
                                                                    return_value=("patched",)), \
                patch.object(det, "with_shift", side_effect=lambda m, s: shifted.append((m, s)) or "shifted"), \
                patch.object(det, "report_shift", side_effect=lambda m: 9.0 if m == "shifted" else 5.0):
            info = self.run_node("[[400, 200, 600, 400]]", turbo=turbo)[3]
            self.assertEqual(shifted, [("patched", 9.0)])
            self.assertEqual(common.parse_info_meta(info)["flow_shift"], 9.0)
            self.assertIn("shift 9", info)
            shifted.clear()
            info = self.run_node("[[400, 200, 600, 400]]", turbo=dict(turbo, shift=None))[3]
            self.assertEqual(shifted, [])
            self.assertEqual(common.parse_info_meta(info)["flow_shift"], 5.0)

    def test_target_default_is_face_and_unknown_is_refused(self):
        meta = common.parse_info_meta(self.run_node("[[400, 200, 600, 400]]")[3])
        self.assertEqual(meta["target"], "face")
        with self.assertRaises(ValueError):
            self.run_node("[]", target="feet")
        self.assertEqual(det.HaDeSMossFaceDetailer.INPUT_TYPES()["required"]["target"][1]["default"], "face")
        self.assertEqual(list(det.HaDeSMossFaceDetailer.INPUT_TYPES()["required"])[-1], "target")  # last: saved workflows keep their values


if __name__ == "__main__":
    sys.argv = TEST_ARGV
    unittest.main(verbosity=2)
