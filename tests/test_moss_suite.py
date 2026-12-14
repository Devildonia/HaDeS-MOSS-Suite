"""HaDeS MOSS Suite tests against the real ComfyUI core, on a tiny synthetic MOSS-Image model (CPU, a few MB).

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_suite.py
"""
import glob
import importlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PACK_DIR))
TEST_ARGV, sys.argv = sys.argv, [sys.argv[0], "--cpu"]  # ComfyUI parses sys.argv on import; unittest gets the real arguments

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402
import safetensors.torch  # noqa: E402
import comfy.lora  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import folder_paths  # noqa: E402
from comfy.ldm.moss_image.model import MOSSImage  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402

PACK = os.path.basename(PACK_DIR)
common = importlib.import_module(f"{PACK}.moss_common")
mergers = importlib.import_module(f"{PACK}.moss_merger_nodes")
loras = importlib.import_module(f"{PACK}.moss_lora_nodes")
pipeline = importlib.import_module(f"{PACK}.moss_pipeline_nodes")
telemetry = importlib.import_module(f"{PACK}.moss_telemetry_nodes")
saver = importlib.import_module(f"{PACK}.moss_saver_nodes")
enhancer = importlib.import_module(f"{PACK}.moss_enhancer_nodes")
metadata = importlib.import_module(f"{PACK}.moss_metadata_nodes")
control = importlib.import_module(f"{PACK}.moss_control_nodes")

DIM, LAYERS = 256, 6  # 2 heads of 128; 256 keeps every linear a multiple of the ConvRot group size
TMP = tempfile.mkdtemp(prefix="hades_moss_tests_")
folder_paths.folder_names_and_paths["loras"] = ([TMP], {".safetensors"})
folder_paths.set_output_directory(TMP)
folder_paths.folder_names_and_paths["diffusion_models"] = ([TMP], {".safetensors"})  # the Model Saver writes here
os.makedirs(os.path.join(TMP, "temp"), exist_ok=True)
folder_paths.set_temp_directory(os.path.join(TMP, "temp"))  # previews too: never the host ComfyUI's temp folder (audit 0.9.6 F15)
sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")


def tiny_state_dict(seed):
    """A MOSS-Image state dict (fused q/k/v) with random weights: dim 256, 6 layers, the real 4096-wide text projection and 128 latent channels."""
    g = torch.Generator().manual_seed(seed)
    model = MOSSImage(dim=DIM, ffn_dim=2 * DIM, num_heads=DIM // 128, num_layers=LAYERS, fused_qkv=True, operations=comfy.ops.disable_weight_init)
    return {k: (torch.ones(v.shape) if "norm" in k else torch.randn(v.shape, generator=g) * 0.02).to(torch.bfloat16)
            for k, v in model.state_dict().items()}


def load(sd, dtype=None):
    """dtype=torch.bfloat16 keeps the weights in bfloat16 in memory, as on a GPU (on the CPU ComfyUI holds them in float32)."""
    return comfy.sd.load_diffusion_model_state_dict({k: v.clone() for k, v in sd.items()}, model_options={"dtype": dtype} if dtype else {})


def load_int8(sd, name="q"):
    """The state dict saved and loaded back in Comfy-Org's int8 ConvRot layout (layer linears int8, int8 attention), as TMP/<name>.safetensors
    (a name of its own when the test reads the file back: Windows keeps a loaded file locked)."""
    path = os.path.join(TMP, f"{name}.safetensors")
    out = {}
    for k, v in sd.items():
        if saver._INT8_LAYER_LINEAR_RE.match(k):
            qt = QuantizedTensor.from_float(v, "TensorWiseINT8Layout", is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256)
            out.update(qt.state_dict(k))
            out[f"{k[:-len('.weight')]}.comfy_quant"] = saver._json_tensor(saver._INT8_QUANT_CONF)
        else:
            out[k] = v
    for i in range(LAYERS):
        out[f"layers.{i}.comfy_attention.config"] = saver._json_tensor(saver._INT8_ATTENTION_CONF)
    safetensors.torch.save_file(out, path)
    return comfy.sd.load_diffusion_model(path)


def stored(model, key, value):
    """`value` rounded to the dtype the loaded model stores `key` in (float32 on CPU, so no rounding there), back in float32."""
    return value.to(comfy.utils.get_attr(model.model.diffusion_model, key).dtype).float()


def rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def patched_weight(model, key):
    """The weight `key` (no prefix) as the core computes it from the model's patches, in float32."""
    pk = f"diffusion_model.{key}"
    return common.key_patches_weight(common.key_patches(model, pk), "cpu", pk) if pk in model.patches else \
        comfy.utils.get_attr(model.model.diffusion_model, key).float()


class TestLayoutCompiler(unittest.TestCase):
    # Expected strings: this compiler's output, checked byte for byte against OpenMOSS' scripts/compile_prompt.py on 2026-11-03
    # (layout.md example, fractional boxes on 1360x768, caption drafts); the box below is the one layout.md documents.
    DOC_EXAMPLE = {
        "width": 1536, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
        "summary": {"meta": ["product campaign"], "canvas": "single", "caption": "A ceramic cup campaign."},
        "items": [{"label": "object", "caption": "An ivory ceramic cup.", "bbox": [176, 224, 800, 864]},
                  {"label": "text", "caption": "Supporting copy on two lines.", "text": "一杯温暖\n一刻从容", "bbox": [928, 512, 1376, 656]}],
    }

    def test_layout_md_box(self):
        prompt, w, h, texts = pipeline.compile_layout(json.loads(json.dumps(self.DOC_EXAMPLE)))
        out = json.loads(prompt)
        self.assertEqual(out["items"][0]["bbox"], [-288, -592, 352, 32])  # layout.md: "conversion yields [-288,-592,352,32]"
        self.assertEqual((out["bbox_coord_space"], out["bbox_format"], w, h), ("abs_centralized", "yxyx", 1536, 1024))
        self.assertNotIn("width", out)
        self.assertIn("一杯温暖\\n一刻从容", prompt)  # line break kept as the JSON escape, characters unescaped
        self.assertEqual(texts[0][1:], (448, 144))

    def test_fractional_boxes_round_outward(self):
        d = {"width": 1360, "height": 768, "bbox_coord_space": "abs", "bbox_format": "xyxy", "summary": {"caption": "c"},
             "items": [{"label": "object", "caption": "o", "bbox": [160.4, 63.7, 863.2, 544.9]}]}
        self.assertEqual(json.loads(pipeline.compile_layout(d)[0])["items"][0]["bbox"], [63 - 384, 160 - 680, 545 - 384, 864 - 680])

    def test_caption_draft_passes_through(self):
        self.assertEqual(pipeline.compile_layout({"caption": "A plain caption."})[0], "A plain caption.")

    def test_caption_draft_keeps_the_enhancer_size(self):
        """YouTube report 2026-11-22: a width / height linked into the Prompt Enhancer in caption mode reached the draft's latent
        as 1024x1024. A caption draft now carries the size; one without it (older Suites, hand-written) keeps 1024x1024."""
        node = pipeline.HaDeSMossLayoutCompiler()
        prompt, latent, w, h, _ = node.compile(json.dumps({"caption": "A lighthouse.", "width": 1360, "height": 768}), 1)
        self.assertEqual((prompt, w, h, tuple(latent["samples"].shape[2:])), ("A lighthouse.", 1360, 768, (48, 85)))
        _, latent, w, h, _ = node.compile('{"caption": "A lighthouse."}', 1)
        self.assertEqual((w, h, tuple(latent["samples"].shape[2:])), (1024, 1024, (64, 64)))
        for bad in ({"caption": "a", "width": 1360}, {"caption": "a", "width": 1000, "height": 768}):
            with self.assertRaises(ValueError):
                node.compile(json.dumps(bad), 1)

    def test_rejections(self):
        cases = {
            "outside": lambda d: d["items"][0].__setitem__("bbox", [0, 0, 2000, 100]),
            "not multiple of 16": lambda d: d.__setitem__("width", 1000),
            "unknown field": lambda d: d["items"][0].__setitem__("id", 3),
            "text without text": lambda d: d["items"][1].pop("text"),
            "centered space": lambda d: d.__setitem__("bbox_coord_space", "abs_centralized"),
            "bad label": lambda d: d["items"][0].__setitem__("label", "logo"),
            "dropped not a list": lambda d: d.__setitem__("dropped", "an item"),
        }
        for name, mutate in cases.items():
            d = json.loads(json.dumps(self.DOC_EXAMPLE))
            mutate(d)
            with self.subTest(name), self.assertRaises(ValueError):
                pipeline.compile_layout(d)

    def test_node_latent_and_duplicate_keys(self):
        node = pipeline.HaDeSMossLayoutCompiler()
        prompt, latent, w, h, info = node.compile(json.dumps(self.DOC_EXAMPLE), 2)
        self.assertEqual(tuple(latent["samples"].shape), (2, 128, 64, 96))
        self.assertEqual(common.parse_info_meta(info)["multiline"], [[2, 448, 144]])
        with self.assertRaises(ValueError):
            node.compile('{"caption": "a", "caption": "b"}', 1)


class TestLatent(unittest.TestCase):
    def test_sizes(self):
        node = pipeline.HaDeSMossLatent()
        for aspect, mp, size in (("1:1", 1.0, (1024, 1024)), ("16:9", 1.0, (1360, 768)), ("1:1", 4.0, (2048, 2048))):
            latent, w, h, _, _ = node.generate(aspect, mp, 1024, 1024, 1)
            self.assertEqual((w, h), size)
            self.assertEqual(tuple(latent["samples"].shape), (1, 128, h // 16, w // 16))
        self.assertEqual(node.generate("custom", 1.0, 1010, 600, 1)[1:3], (1008, 608))
        # width / height linked from another node: used even with an aspect ratio picked, as the user expects
        prompt = {"5": {"inputs": {"custom_width": ["3", 0], "custom_height": 768}}}
        self.assertEqual(node.generate("1:1", 1.0, 1536, 768, 1, prompt=prompt, unique_id="5")[1:3], (1536, 768))
        self.assertEqual(node.generate("1:1", 1.0, 1536, 768, 1, prompt={"5": {"inputs": {}}}, unique_id="5")[1:3], (1024, 1024))

    def test_seed_passes_through(self):
        out = pipeline.HaDeSMossLatent().generate("1:1", 1.0, 1024, 1024, 1, seed=123456789012)
        self.assertEqual(out[4], 123456789012)
        self.assertEqual(common.parse_info_meta(out[3])["seed"], 123456789012)


class TestMergers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd_a, cls.sd_b = tiny_state_dict(1), tiny_state_dict(2)
        cls.a, cls.b = load(cls.sd_a), load(cls.sd_b)

    def test_ratio_zero_adds_no_patch(self):
        m, merged, n, quantized, scale = common.apply_block_merge(self.a, self.b, [0.0] * LAYERS, dict.fromkeys(common.PARTS, 0.0))
        self.assertEqual((merged, len(m.patches), n, quantized, scale), (0, 0, LAYERS, [], None))

    def test_ratio_one_and_half(self):
        for ratio in (1.0, 0.5):
            m = common.apply_block_merge(self.a, self.b, [ratio] * LAYERS, dict.fromkeys(common.PARTS, ratio))[0]
            for key in ("layers.3.proj.qkv.weight", "text_embedder.proj.weight", "shared_block_modulation.bias"):
                expected = stored(self.a, key, self.sd_a[key].float() + (self.sd_b[key].float() - self.sd_a[key].float()) * ratio)
                with self.subTest(ratio=ratio, key=key):
                    torch.testing.assert_close(patched_weight(m, key), expected, rtol=0, atol=1e-6)

    def test_group_ratios_follow_layers(self):
        ratios = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        m = common.apply_block_merge(self.a, self.b, ratios, dict.fromkeys(common.PARTS, 0.0))[0]
        torch.testing.assert_close(patched_weight(m, "layers.2.proj.o.weight"), self.sd_b["layers.2.proj.o.weight"].float())
        torch.testing.assert_close(patched_weight(m, "layers.1.proj.o.weight"), self.sd_a["layers.1.proj.o.weight"].float())

    def test_fp16_fixed_rescale(self):
        """model2 = model1 with every residual write x 1/16 (as miaomiaoHaremMOSS_baseV11_fp16): detected, merged back to model1."""
        sd = {k: v.clone() for k, v in self.sd_a.items()}
        for k in sd:
            if common._RESIDUAL_WRITER_RE.match(k):
                sd[k] = (sd[k].float() / 16).to(torch.bfloat16)
            elif k.startswith("shared_block_modulation."):
                rows = sd[k].float().clone()
                for c in common._MODULATION_GATES:
                    rows.view(6, -1, *rows.shape[1:])[c] /= 16
                sd[k] = rows.to(torch.bfloat16)
        fixed = load(sd)
        m, _, _, _, scale = common.apply_block_merge(self.a, fixed, [1.0] * LAYERS, dict.fromkeys(common.PARTS, 1.0))
        self.assertAlmostEqual(scale, 16.0, places=3)
        for key in ("video_embedder.weight", "text_embedder.blocks.1.ffn_down.bias", "shared_block_modulation.weight"):
            with self.subTest(key=key):
                torch.testing.assert_close(patched_weight(m, key), self.sd_a[key].float(), rtol=0, atol=2e-3)

    def test_quantized_input_is_dequantized(self):
        q = load_int8(self.sd_b)
        key = "layers.4.proj.ffn_down.weight"
        self.assertIsInstance(comfy.utils.get_attr(q.model.diffusion_model, key), QuantizedTensor)
        m, _, _, quantized, _ = common.apply_block_merge(self.a, q, [1.0] * LAYERS, dict.fromkeys(common.PARTS, 1.0))
        self.assertEqual(quantized, ["model2"])
        deq = stored(self.a, key, comfy.utils.get_attr(q.model.diffusion_model, key).dequantize().float().to(torch.bfloat16).float())
        torch.testing.assert_close(patched_weight(m, key), deq, rtol=0, atol=1e-6)

    def test_multi_merge_task_arithmetic(self):
        node = mergers.HaDeSMossMultiModelMerger()
        m, info = node.merge(self.b, load(tiny_state_dict(3)), "Task Arithmetic", 0.5, 1.0, 0, 1.0, 1.0, base_model=self.a)
        key = "layers.0.proj.ffn_up_gate.weight"
        sd_c = tiny_state_dict(3)
        base = self.sd_a[key].float()
        expected = stored(self.b, key, base + ((self.sd_b[key].float() - base) + (sd_c[key].float() - base)) / 2)
        torch.testing.assert_close(patched_weight(m, key), expected, rtol=0, atol=1e-6)
        self.assertEqual(common.parse_info_meta(info)["method"], "Task Arithmetic")

    def test_zero_weight_does_not_amplify_ties(self):
        base = torch.zeros(4)
        for method in ("TIES", "DARE-TIES"):
            gs = [torch.Generator().manual_seed(i) for i in range(2)]
            actual = mergers.multi_merge_tensor(method, base, [torch.ones(4), torch.full((4,), 3.0)], [1.0, 0.0], 1.0, 1.0, gs)
            torch.testing.assert_close(actual, torch.ones(4))

    def test_slerp_degenerate_and_regular_inputs(self):
        a = torch.tensor([1.0, 0.0])
        for b in (-a, torch.zeros_like(a), a):
            for t in (0.0, 0.25, 1.0):
                torch.testing.assert_close(mergers.slerp(a, b, t), a + (b - a) * t)
        b = torch.tensor([0.0, 1.0])
        torch.testing.assert_close(mergers.slerp(a, b, 0.5), torch.full((2,), 2 ** -0.5))

    def test_recipe_rejects_nonfinite_ratios(self):
        for value in ("nan", "inf", "-inf", "1e999"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                mergers.parse_recipe(",".join([value] + ["0"] * (LAYERS + 2)), LAYERS)

    def test_merger_info_keeps_settings_and_sources(self):
        a, b = self.a.clone(), self.b.clone()
        a.set_attachments("hades_moss_recipe", {"node": "loader", "model_file": "source_a.safetensors"})
        b.set_attachments("hades_moss_recipe", {"node": "loader", "model_file": "source_b.safetensors"})
        ratios = [0.123456] * LAYERS
        m, info = mergers.HaDeSMossModelBlockMerger().merge(a, b, 0.2, 0.3, 0.4,
                                                          recipe_override=",".join(map(str, ratios + [0.2, 0.3, 0.4])))
        meta = common.parse_info_meta(info)
        self.assertEqual(meta["layer_ratios"], ratios)
        self.assertEqual(meta["part_ratios"], {"text_embedder": 0.2, "time_modulation": 0.3, "io": 0.4})
        self.assertEqual(meta["sources"]["model2"]["model_file"], "source_b.safetensors")
        self.assertEqual(m.get_attachment("hades_moss_recipe"), meta)
        _, info = mergers.HaDeSMossMultiModelMerger().merge(m, b, "DARE", 0.5, 0.75, 123, 0.25, 1.0, base_model=a)
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["seed"], meta["weights"]), (123, [0.25, 1.0]))
        self.assertEqual(meta["sources"]["model_1"]["layer_ratios"], ratios)
        self.assertEqual(meta["sources"]["base_model"]["model_file"], "source_a.safetensors")

    def test_compare_labels_name_models_from_core_loaders(self):
        """A model from Load Diffusion Model was labelled 'unknown model' on the Compare Sampler's sheet; its file is found in the
        workflow (through LoRA nodes and mergers), and a Compare Sheet branch with only a KSampler info uses its model files."""
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        self.assertEqual(cmp.files_label([{"file": "x\\base.safetensors", "folder": "diffusion_models"}]), "base")
        self.assertEqual(cmp.files_label(["a.safetensors", "b.safetensors"]), "merge: a + b")
        self.assertEqual(cmp.files_label([]), "")
        self.assertEqual(cmp.model_of([{"node": "ksampler", "model_files": [{"file": "base.safetensors", "folder": "diffusion_models"}]}]), "base")
        self.assertEqual(cmp.model_of([{"node": "loader", "model_file": "sft.safetensors"},
                                       {"node": "ksampler", "model_files": [{"file": "base.safetensors"}]}]), "sft")
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "base.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "HaDeSMossMultiLora", "inputs": {"model": ["1", 0], "enabled": True, "loras": "[]"}},
                 "3": {"class_type": "HaDeSMossCompareSampler", "inputs": {"model_A": ["1", 0], "model_B": ["2", 0]}}}
        self.assertEqual(cmp.files_label(cmp.model_files(graph, "3", "model_B")), "base")

    def test_merger_names_models_from_core_loaders(self):
        """A model from a core loader carries no recipe: the merger walks the workflow to its file, so the saved recipe names it
        (Base through UNETLoader was missing from a saved SFT x Base merge); what a model carries still comes first."""
        a, b = self.a.clone(), self.b.clone()
        a.set_attachments("hades_moss_recipe", {"node": "loader", "model_file": "moss_loader_sft.safetensors"})
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "sft.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "base.safetensors", "weight_dtype": "default"}},
                 "3": {"class_type": "HaDeSMossModelBlockMerger", "inputs": {"model1": ["1", 0], "model2": ["2", 0]}},
                 "4": {"class_type": "HaDeSMossMultiModelMerger", "inputs": {"model_1": ["1", 0], "model_2": ["2", 0]}},
                 "5": {"class_type": "ModelMergeSimple", "inputs": {"model1": ["1", 0], "model2": ["2", 0], "ratio": 0.5}},
                 "6": {"class_type": "HaDeSMossModelBlockMerger", "inputs": {"model1": ["5", 0], "model2": ["2", 0]}}}
        _, info = mergers.HaDeSMossModelBlockMerger().merge(a, b, 0.0, 0.0, 0.0, prompt=graph, unique_id="3", **dict.fromkeys(mergers.GROUPS, 0.5))
        sources = common.parse_info_meta(info)["sources"]
        self.assertEqual(sources["model1"]["model_file"], "moss_loader_sft.safetensors")
        self.assertEqual(sources["model2"], {"node": "loader", "model_file": "base.safetensors", "from": "workflow"})
        _, info = mergers.HaDeSMossMultiModelMerger().merge(self.a.clone(), b, "SLERP", 0.5, 1.0, 0, 1.0, 1.0, prompt=graph, unique_id="4")
        sources = common.parse_info_meta(info)["sources"]
        self.assertEqual([sources[k]["model_file"] for k in ("model_1", "model_2")], ["sft.safetensors", "base.safetensors"])
        _, info = mergers.HaDeSMossModelBlockMerger().merge(self.a.clone(), b, 0.0, 0.0, 0.0, prompt=graph, unique_id="6",
                                                            **dict.fromkeys(mergers.GROUPS, 0.5))
        self.assertEqual(common.parse_info_meta(info)["sources"]["model1"], {"node": "files", "model_files": ["sft.safetensors", "base.safetensors"]})
        _, info = mergers.HaDeSMossModelBlockMerger().merge(self.a.clone(), b, 0.0, 0.0, 0.0, **dict.fromkeys(mergers.GROUPS, 0.5))
        self.assertEqual(common.parse_info_meta(info)["sources"], {"model1": None, "model2": None})  # no workflow (a script): unknown


class TestLoras(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = tiny_state_dict(4)
        cls.model = load(cls.sd)
        g = torch.Generator().manual_seed(5)
        r = 4
        cls.split, cls.fused = {}, {}
        for i in range(LAYERS):
            for p in ("q", "k", "v"):  # kohya, split q/k/v
                cls.split[f"lora_unet_layers_{i}_proj_{p}.lora_down.weight"] = torch.randn(r, DIM, generator=g) * 0.1
                cls.split[f"lora_unet_layers_{i}_proj_{p}.lora_up.weight"] = torch.randn(DIM, r, generator=g) * 0.1
                cls.split[f"lora_unet_layers_{i}_proj_{p}.alpha"] = torch.tensor(2.0)
            cls.fused[f"diffusion_model.layers.{i}.proj.qkv.lora_A.weight"] = torch.randn(r, DIM, generator=g) * 0.1  # PEFT, fused
            cls.fused[f"diffusion_model.layers.{i}.proj.qkv.lora_B.weight"] = torch.randn(3 * DIM, r, generator=g) * 0.1
            cls.fused[f"diffusion_model.layers.{i}.proj.o.lora_A.weight"] = torch.randn(r, DIM, generator=g) * 0.1
            cls.fused[f"diffusion_model.layers.{i}.proj.o.lora_B.weight"] = torch.randn(DIM, r, generator=g) * 0.1
        safetensors.torch.save_file(cls.split, os.path.join(TMP, "split.safetensors"))
        safetensors.torch.save_file(cls.fused, os.path.join(TMP, "fused.safetensors"))

    def core_delta(self, name, key, strength=1.0):
        patches = loras.load_lora_patches(name, self.model)
        ps = [(strength, p, 1.0, k[1] if isinstance(k, tuple) else None, None) for k, p in patches.items() if (k[0] if isinstance(k, tuple) else k) == key]
        return comfy.lora.calculate_weight(ps, torch.zeros(comfy.utils.get_attr(self.model.model, key).shape), key)

    def test_factors_match_core(self):
        key = "diffusion_model.layers.2.proj.qkv.weight"
        for name in ("split.safetensors", "fused.safetensors"):
            factors, diffs = loras.lora_factors(name, self.model, 0.7, "cpu")
            up, down = factors[key]
            with self.subTest(name):
                torch.testing.assert_close(up @ down, self.core_delta(name, key, 0.7), rtol=1e-5, atol=1e-6)
                self.assertEqual(up.shape[1], 12 if name == "split.safetensors" else 4)  # split q/k/v stack to 3 x rank

    def test_compress_is_exact_at_full_rank(self):
        up, down = loras.lora_factors("split.safetensors", self.model, 1.0, "cpu")[0]["diffusion_model.layers.0.proj.qkv.weight"]
        cu, cd, kept = loras.compress(up, down, 1000, 0.0)
        torch.testing.assert_close(cu @ cd, up @ down, rtol=1e-4, atol=1e-6)
        self.assertAlmostEqual(kept, 1.0, places=5)

    def test_block_weight_scales_groups(self):
        node = loras.HaDeSMossLoraBlockWeight()
        full = dict.fromkeys(mergers.GROUPS, 1.0)
        m, info = node.apply(self.model, "fused.safetensors", 1.0, 1.0, **{**full, mergers.GROUPS[2]: 0.0})
        counts = common.parse_info_meta(info)["counts"]
        self.assertEqual(sum(counts.values()), 2 * LAYERS - 2)  # applied weights only: layer 2's two patches are at 0 (audit 0.9.6 F12)
        # layer 2 sits in group 2 on a 6-layer model (proportional split onto 7 groups): no patch there, layer 3 patched
        self.assertNotIn("diffusion_model.layers.2.proj.o.weight", m.patches)
        self.assertIn("diffusion_model.layers.3.proj.o.weight", m.patches)

    def test_multi_lora_matches_block_weight(self):
        groups = {**dict.fromkeys(mergers.GROUPS, 1.0), mergers.GROUPS[2]: 0.0, mergers.GROUPS[4]: 0.5}
        single = loras.HaDeSMossLoraBlockWeight().apply(self.model, "fused.safetensors", 0.7, 1.0, **groups)[0]
        rows = [{"name": "fused.safetensors", "on": True, "strength": 0.7, "groups": groups},
                {"name": "split.safetensors", "on": False, "strength": 1.0}, {"name": ""}]
        m, info = loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps(rows))
        self.assertEqual(set(m.patches), set(single.patches))
        for k in single.patches:
            self.assertEqual([p[0] for p in m.patches[k]], [p[0] for p in single.patches[k]])
        meta = common.parse_info_meta(info)
        self.assertEqual([r["name"] for r in meta["loras"]], ["fused.safetensors"])
        self.assertEqual(meta["loras"][0]["groups"], {mergers.GROUPS[2]: 0.0, mergers.GROUPS[4]: 0.5})
        self.assertIs(loras.HaDeSMossMultiLora().apply(self.model, False, json.dumps(rows))[0], self.model)
        with self.assertRaises(ValueError):
            loras.HaDeSMossMultiLora().apply(self.model, True, "[{")

    def test_lora_for_another_model_is_an_error(self):
        """A LoRA none of whose keys match MOSS-Image (here SD-style keys) used to load as nothing, reported as applied."""
        foreign = {"lora_unet_input_blocks_1_1_proj_in.lora_down.weight": torch.randn(4, 320), "lora_unet_input_blocks_1_1_proj_in.lora_up.weight": torch.randn(320, 4)}
        safetensors.torch.save_file(foreign, os.path.join(TMP, "foreign.safetensors"))
        with self.assertRaisesRegex(ValueError, "changes no weight"):
            loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps([{"name": "foreign.safetensors"}]))
        with self.assertRaisesRegex(ValueError, "changes no weight"):
            loras.HaDeSMossLoraBlockWeight().apply(self.model, "foreign.safetensors", 1.0, 1.0, **dict.fromkeys(mergers.GROUPS, 1.0))
        info = loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps([{"name": "fused.safetensors"}]))[1]
        self.assertEqual(common.parse_info_meta(info)["loras"][0]["weights"], 2 * LAYERS)

    def test_multi_lora_names_few_step_files(self):
        meta = {"settings": "4 steps, CFG 1, euler / simple, strength 1.0, shift 5"}
        safetensors.torch.save_file(self.fused, os.path.join(TMP, "turbo.safetensors"), metadata=meta)
        self.assertEqual(loras.few_step_settings(meta)[0], 4)
        self.assertIsNone(loras.few_step_settings({"settings": "30 steps, CFG 4"}))
        self.assertEqual(loras.few_step_settings({"settings": "6 steps, CFG 1.5, euler"})[::2], (6, 1.5))
        # audit 1.0.4 B4: a few-step LoRA made for CFG above 1 (Turbo Faithful's metadata) is detected with its CFG
        self.assertEqual(loras.few_step_settings({"settings": "8 steps, euler / simple, CFG 2, shift 9, strength 1.0"})[::2], (8, 2.0))
        self.assertEqual(loras.few_step_settings({"settings": "8 steps (or 4-8), CFG 1 (or 1.5), euler / simple"})[::2], (8, 1.0))
        self.assertEqual(loras.few_step_settings({"settings": "8 steps, CFG 1.0, euler"})[0], 8)
        rows = [{"name": "turbo.safetensors", "strength": 1.0}, {"name": "fused.safetensors", "strength": 0.5}]
        info = loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps(rows))[1]
        self.assertEqual(common.parse_info_meta(info)["turbo"], [{"name": "turbo.safetensors", "steps": 4, "cfg": 1.0, "strength": 1.0}])
        sampler_info = common.format_info("x", "ksampler", width=1024, height=1024, steps=30, cfg=4.0, flow_shift=5.0, slg="off")
        findings = json.loads(telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=info, info_2=sampler_info)["result"][1])["findings"]
        self.assertTrue(any("trained for 4 steps" in f["message"] for f in findings))

    def test_a_lora_with_every_group_at_zero_is_not_a_resource(self):
        """Audit 0.9.6 F12: every group at 0 adds no patch, so the LoRA is neither listed, counted, nor taken for a turbo."""
        meta = {"settings": "4 steps, CFG 1, euler / simple, strength 1.0, shift 5"}
        safetensors.torch.save_file(self.fused, os.path.join(TMP, "turbo_zero.safetensors"), metadata=meta)
        zero = {**dict.fromkeys(mergers.GROUPS, 0.0), "other_layers": 0.0}
        m, info = loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps([{"name": "turbo_zero.safetensors", "groups": zero}]))
        meta_out = common.parse_info_meta(info)
        self.assertEqual((meta_out["loras"], meta_out["turbo"]), ([], []))
        self.assertIn("0 weights applied", info)
        one = {**zero, mergers.GROUPS[0]: 1.0}
        info = loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps([{"name": "turbo_zero.safetensors", "groups": one}]))[1]
        self.assertGreater(common.parse_info_meta(info)["loras"][0]["weights"], 0)
        bw = loras.HaDeSMossLoraBlockWeight().apply(self.model, "fused.safetensors", 1.0, 0.0, **dict.fromkeys(mergers.GROUPS, 0.0))[1]
        bw_meta = common.parse_info_meta(bw)
        self.assertEqual(bw_meta["applied_weights"], 0)
        self.assertEqual(importlib.import_module(f"{PACK}.moss_image_saver_nodes").resources([bw_meta]), [])

    def test_face_detailer_turbo_is_a_resource_and_its_pass_is_in_the_a1111_line(self):
        """Audit 1.0.5 #7: a turbo used only on the faces is listed with the LoRAs, and the A1111 line says the faces were redrawn."""
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        fd = {"node": "face_detailer", "found": 2, "redrawn": 1, "denoise": 0.5, "steps": 8, "cfg": 1.0,
              "turbo": "turbo_fd.safetensors", "turbo_strength": 0.8, "turbo_sig": [10, 20]}
        self.assertEqual(isaver.resources([fd]), [("lora", "loras", "turbo_fd.safetensors", 0.8)])
        self.assertEqual(isaver.recorded_sigs([fd]), {("loras", "turbo_fd.safetensors"): [10, 20]})
        ks = {"node": "ksampler", "steps": 8, "sampler": "euler", "scheduler": "simple", "cfg": 1.0, "seed": 7, "width": 64,
              "height": 64, "flow_shift": 5.0}
        params = isaver.a1111_parameters([ks, fd], "A face.", "", with_hashes=False)[0]
        self.assertIn('Face detailer: "denoise 0.5, 8 steps, CFG 1, 1 of 2 faces, turbo turbo_fd x 0.8"', params)

    def test_layout_editor_outputs_a_compilable_draft(self):
        # an output node: the editor's DRAFT LAYOUT button runs the graph only up to it (partial execution)
        self.assertTrue(pipeline.HaDeSMossLayoutEditor.OUTPUT_NODE)
        node = pipeline.HaDeSMossLayoutEditor()
        out = node.edit(pipeline.EXAMPLE_DRAFT, draft_in='{"caption": "x"}')
        draft, width, height, info, prompt_text, latent = out["result"]
        self.assertEqual((width, height), (1024, 1024))
        # 1.0.7: the editor's own prompt and latent are the Layout Compiler's (no Compiler needed)
        compiled = pipeline.HaDeSMossLayoutCompiler().compile(draft, 1)
        self.assertEqual(prompt_text, compiled[0])
        self.assertEqual(latent["samples"].shape, compiled[1]["samples"].shape)
        self.assertEqual(out["ui"]["draft_in"], ['{"caption": "x"}'])
        self.assertEqual(pipeline.compile_layout(json.loads(draft))[0], pipeline.compile_layout(json.loads(pipeline.EXAMPLE_DRAFT))[0])
        self.assertEqual(common.parse_info_meta(info)["items"], 2)
        empty_caption = json.loads(pipeline.EXAMPLE_DRAFT)
        empty_caption["items"].append({"label": "object", "caption": "", "bbox": [0, 0, 64, 64]})
        # an unfinished box no longer stops the editor (DRAFT LAYOUT must be able to replace it): info says what is missing and
        # draft_in still goes to the UI; the Layout Compiler refuses it, naming the box (user report 2026-11-19)
        out = node.edit(json.dumps(empty_caption), draft_in='{"caption": "new"}')
        self.assertEqual(out["ui"]["draft_in"], ['{"caption": "new"}'])
        meta = common.parse_info_meta(out["result"][3])
        self.assertIn("items[2].caption", meta["problem"])
        self.assertIn("not ready to generate", out["result"][3])
        with self.assertRaisesRegex(ValueError, r"items\[2\]\.caption must be nonempty text \(box 3 in the Layout Editor"):
            pipeline.HaDeSMossLayoutCompiler().compile(out["result"][0], 1)
        # the prompt output wired on: an unfinished draft stops the editor with the Compiler's message
        graph = {"7": {"class_type": "HaDeSMossLayoutEditor", "inputs": {}}, "8": {"class_type": "X", "inputs": {"idea": ["7", 4]}}}
        with self.assertRaisesRegex(ValueError, r"not ready to generate: .*items\[2\]\.caption"):
            node.edit(json.dumps(empty_caption), prompt=graph, unique_id="7")
        graph["8"]["inputs"] = {"draft": ["7", 0]}  # only the draft wired on: it still runs
        self.assertEqual(node.edit(json.dumps(empty_caption), prompt=graph, unique_id="7")["result"][4], "")
        # audit 38b8f4f A1: an invalid draft asking for 65536 x 65536 sizes nothing; the Compiler keeps to the Latent's 4096 px
        huge = json.loads(pipeline.EXAMPLE_DRAFT)
        huge.update(width=65536, height=65536)
        huge["items"].append({"label": "object", "caption": "", "bbox": [0, 0, 64, 64]})
        out = node.edit(json.dumps(huge), prompt={"8": {"class_type": "X", "inputs": {"t": ["7", 0]}}}, unique_id="7")
        self.assertEqual(out["result"][5]["samples"].numel(), 128)
        self.assertEqual(out["result"][1:3], (1024, 1024))
        huge["items"].pop()
        with self.assertRaisesRegex(ValueError, "up to 4096"):
            pipeline.HaDeSMossLayoutCompiler().compile(json.dumps(huge), 1)
        with self.assertRaisesRegex(ValueError, "batch_size must be 1 to 64"):
            pipeline.HaDeSMossLayoutCompiler().compile(pipeline.EXAMPLE_DRAFT, 65)
        # M4: null and duplicate keys are problems the editor reports, not errors, while nothing uses prompt / latent
        for odd in ("null", pipeline.EXAMPLE_DRAFT.replace('{\n', '{\n  "width": 512,\n', 1)):
            out = node.edit(odd, prompt={"8": {"class_type": "X", "inputs": {"t": ["7", 0]}}}, unique_id="7")
            self.assertIn("problem", common.parse_info_meta(out["result"][3]), odd[:40])
        for broken in ('{"caption": "a cat"}', "{not json"):
            out = node.edit(broken, draft_in="x")
            self.assertEqual(out["ui"]["draft_in"], ["x"])
            self.assertIn("problem", common.parse_info_meta(out["result"][3]))

    def test_merger_and_resize_files_load_in_core(self):
        merged_path = loras.HaDeSMossLoraMerger().merge(self.model, "split.safetensors", 1.0, "fused.safetensors", 1.0, 64, "merged", overwrite_existing=True)["result"][0]
        key = "diffusion_model.layers.1.proj.qkv.weight"
        expected = self.core_delta("split.safetensors", key) + self.core_delta("fused.safetensors", key)
        # rank 64 >= 12 + 4 keeps the merge exact; what is left is the bfloat16 storage of the factors
        self.assertLess(rel_err(self.core_delta(os.path.basename(merged_path), key), expected), 1e-2)
        resized = loras.HaDeSMossLoraResize().resize(self.model, "split.safetensors", 2, "resized", overwrite_existing=True)["result"][1]
        self.assertLess(common.parse_info_meta(resized)["energy_kept"], 1.0)

    def test_factors_and_full_diff_on_same_weight_are_added(self):
        key = "diffusion_model.layers.0.proj.o.weight"
        prefix = key[:-len(".weight")]
        diff = torch.full((DIM, DIM), 0.125)
        safetensors.torch.save_file({f"{prefix}.diff": diff}, os.path.join(TMP, "full_diff.safetensors"))
        path, info = loras.HaDeSMossLoraMerger().merge(self.model, "fused.safetensors", 1.0, "full_diff.safetensors", 0.5,
                                                     64, "mixed_diff", overwrite_existing=True)["result"]
        expected = self.core_delta("fused.safetensors", key) + diff * 0.5
        torch.testing.assert_close(self.core_delta(os.path.basename(path), key), expected.to(torch.bfloat16).float())
        with safetensors.safe_open(path, "pt") as f:
            self.assertNotIn(f"{prefix}.lora_up.weight", f.keys())
            self.assertIn(f"{prefix}.diff", f.keys())

    def test_resize_of_a_diff_only_lora_says_why(self):
        """Audit 0.8.1: a LoRA of full diffs only was rejected as 'no LoRA layer applies to this model'."""
        prefix = "diffusion_model.layers.0.proj.o"
        safetensors.torch.save_file({f"{prefix}.diff": torch.full((DIM, DIM), 0.125)}, os.path.join(TMP, "only_diff.safetensors"))
        with self.assertRaisesRegex(ValueError, "only full weight differences"):
            loras.HaDeSMossLoraResize().resize(self.model, "only_diff.safetensors", 4, "only_diff_resized", overwrite_existing=True)

    def test_diff_only_merge_loads_and_reports_no_compression(self):
        key = "diffusion_model.layers.0.proj.o.weight"
        prefix = key[:-len(".weight")]
        for name, value in (("diff_a", 0.125), ("diff_b", 0.25)):
            safetensors.torch.save_file({f"{prefix}.diff": torch.full((DIM, DIM), value)}, os.path.join(TMP, name + ".safetensors"))
        path, info = loras.HaDeSMossLoraMerger().merge(self.model, "diff_a.safetensors", 1.0, "diff_b.safetensors", 1.0,
                                                     4, "diff_only", overwrite_existing=True)["result"]
        torch.testing.assert_close(self.core_delta(os.path.basename(path), key), torch.full((DIM, DIM), 0.375))
        self.assertIsNone(common.parse_info_meta(info)["energy_kept"])
        self.assertEqual(telemetry.diagnose([common.parse_info_meta(info)]), [])

    def test_source_alias_cannot_be_overwritten(self):
        source = os.path.join(TMP, "alias_source.safetensors")
        shutil.copyfile(os.path.join(TMP, "fused.safetensors"), source)
        alias = os.path.join(TMP, "source_alias.safetensors")
        if not os.path.exists(alias):
            os.link(source, alias)
        with open(source, "rb") as f:
            before = f.read()
        with self.assertRaisesRegex(ValueError, "overwrite.*source"):
            loras.HaDeSMossLoraResize().resize(self.model, "alias_source.safetensors", 4, "source_alias", overwrite_existing=True)
        with self.assertRaisesRegex(ValueError, "overwrite.*source"):
            loras.HaDeSMossLoraMerger().merge(self.model, "alias_source.safetensors", 1.0, "split.safetensors", 1.0,
                                             8, "source_alias", overwrite_existing=True)
        with open(source, "rb") as f:
            self.assertEqual(f.read(), before)

    @unittest.skipUnless(os.name == "nt", "Windows case-insensitive file identity")
    def test_source_different_case_cannot_be_overwritten(self):
        shutil.copyfile(os.path.join(TMP, "fused.safetensors"), os.path.join(TMP, "case_source.safetensors"))
        with self.assertRaisesRegex(ValueError, "overwrite.*source"):
            loras.HaDeSMossLoraResize().resize(self.model, "case_source.safetensors", 4, "CASE_SOURCE", overwrite_existing=True)
        with self.assertRaisesRegex(ValueError, "overwrite.*source"):
            loras.HaDeSMossLoraMerger().merge(self.model, "case_source.safetensors", 1.0, "split.safetensors", 1.0,
                                             8, "CASE_SOURCE", overwrite_existing=True)

    def test_multi_lora_rejects_nonfinite_strengths(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for fields in ({"strength": value}, {"groups": {mergers.GROUPS[0]: value}}, {"groups": {"other_layers": value}}):
                with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "finite"):
                    loras.parse_lora_rows(json.dumps([{"name": "fused.safetensors", **fields}]))

    def test_extractor_recovers_low_rank_change(self):
        sd = {k: v.clone() for k, v in self.sd.items()}
        g = torch.Generator().manual_seed(6)
        delta = (torch.randn(DIM, 3, generator=g) @ torch.randn(3, DIM, generator=g)) * 0.01
        sd["layers.5.proj.o.weight"] = (sd["layers.5.proj.o.weight"].float() + delta).to(torch.bfloat16)
        tuned = load(sd)
        path, info = loras.HaDeSMossLoraExtractor().extract(tuned, self.model, 8, "extracted", overwrite_existing=True)["result"]
        meta = common.parse_info_meta(info)
        self.assertEqual(meta["layers"], 1)
        self.assertAlmostEqual(meta["energy_kept"], 1.0, places=3)
        key = "diffusion_model.layers.5.proj.o.weight"
        # the stored delta also holds the bfloat16 rounding of the tuned weight, which rank 8 leaves out
        self.assertLess(rel_err(self.core_delta(os.path.basename(path), key), delta), 5e-2)


class TestSaverAndSampler(unittest.TestCase):
    def test_fp8_to_int8_export_loads_with_requested_layout(self):
        sd = tiny_state_dict(21)
        key = "layers.0.proj.qkv.weight"
        qt = QuantizedTensor.from_float(sd.pop(key), "TensorCoreFP8E4M3Layout", scale="recalculate")
        sd.update(qt.state_dict(key))
        sd[key[:-len(".weight")] + ".comfy_quant"] = saver._json_tensor({"format": "float8_e4m3fn"})
        model = comfy.sd.load_diffusion_model_state_dict(sd)
        self.assertIsInstance(comfy.utils.get_attr(model.model.diffusion_model, key), QuantizedTensor)
        model.add_patches({"diffusion_model." + key: ("diff", (torch.full(qt.shape, 0.01),))})
        expected = patched_weight(model, key)
        path = saver.HaDeSMossModelSaver().save(model, "tests/fp8_to_int8", saver.PRECISIONS[1], True)["result"][1]
        with safetensors.safe_open(path, "pt") as f:
            self.assertEqual(f.get_slice(key).get_dtype(), "I8")
            config = json.loads(bytes(f.get_tensor(key[:-len(".weight")] + ".comfy_quant").tolist()))
            self.assertEqual(config, saver._INT8_QUANT_CONF)
        reloaded = comfy.sd.load_diffusion_model(path)
        actual = comfy.utils.get_attr(reloaded.model.diffusion_model, key).dequantize().float()
        self.assertLess(rel_err(actual.cpu(), expected.cpu()), 0.03)

    def test_hms_needs_clip_and_keeps_its_recipe(self):
        """HMS v1 calibrates on the model itself: without the text encoder it stops with a clear error before any work; the recipe
        (formats per layer, the seven calibration prompts) is fixed, so every HMS v1 file is made the same way."""
        hms = importlib.import_module(f"{PACK}.moss_hms")
        model = comfy.sd.load_diffusion_model_state_dict(tiny_state_dict(31))
        with self.assertRaisesRegex(ValueError, "clip"):
            saver.HaDeSMossModelSaver().save(model, "tests/hms", saver.HMS, True)
        self.assertIn(saver.HMS, saver.PRECISIONS)
        self.assertEqual([i for i, _ in hms.PROMPTS], [3, 16, 23, 29, 37, 1, 21])
        self.assertEqual(sum('"' in p for _, p in hms.PROMPTS), 3)  # three of the seven carry quoted text
        self.assertEqual(hms.target_format(0, "qkv"), "w6a8_int8")
        self.assertEqual(hms.target_format(29, "ffn_down"), "asym_w4a8_int8")
        self.assertEqual(hms.target_format(30, "ffn_up_gate"), "w6a8_int8")
        meta = json.loads(hms.recipe_metadata(8, 1.0, "euler", "simple"))
        self.assertEqual((meta["method"], meta["version"], meta["protected_ffn_blocks"]), ("HMS", 1, list(range(30, 42))))
        hms._kitchen()  # the comfy-kitchen helpers HMS needs are present

    def test_hms_checks_what_it_needs_before_calibrating(self):
        """Audit 0.9.6 F11: only the number of projections was checked; the encoder, the device, every layer's four projections
        and their widths are now checked before any sampling."""
        model = comfy.sd.load_diffusion_model_state_dict(tiny_state_dict(31))
        names = [f"layers.{i}.proj.{f}" for i in range(LAYERS) for f in ("qkv", "o", "ffn_up_gate", "ffn_down")]
        check = saver.HaDeSMossModelSaver.hms_precheck
        with self.assertRaisesRegex(ValueError, "text encoder"):
            check(model, object(), torch.device("cuda"), names)

        class TE:
            pass
        clip = type("Clip", (), {"cond_stage_model": TE()})()
        with patch("comfy.text_encoders.moss_image.MOSSImageTEModel", TE):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                check(model, clip, torch.device("cpu"), names)
            with self.assertRaisesRegex(ValueError, "missing 1, first layers.0.proj.qkv"):
                check(model, clip, torch.device("cuda"), names[1:])

    @unittest.skipUnless(os.environ.get("HADES_MOSS_TEST_CUDA") == "1", "opt-in CUDA export checks")
    def test_hms_projection_matches_the_native_layout_on_cuda(self):
        """One projection through C1 + GPTQ: the stock layout's tensors, a dequant close to the weight, and rows that cut the
        output error against the stock quantizer's nearest rounding."""
        hms = importlib.import_module(f"{PACK}.moss_hms")
        g = torch.Generator().manual_seed(3)
        w = (torch.randn(256, 512, generator=g) * 0.02).to(torch.bfloat16)
        rows = torch.randn(384, 512, generator=g).to(torch.bfloat16)
        energy = rows.float().square().mean(0)
        for name in ("layers.0.proj.o", "layers.5.proj.ffn_down"):
            out = hms.quantize_projection(name, w, [{name: energy}], [{name: 384}], rows, torch.device("cuda"))
            native = QuantizedTensor.from_float(w.cuda(), "AsymW4A8Int8Layout", **({"bits": 6, "codebook": False} if "proj.o" in name else {}))
            ref = native.state_dict(name + ".weight")
            self.assertEqual({k: (tuple(v.shape), v.dtype) for k, v in out.items() if not k.endswith("comfy_quant")},
                             {k: (tuple(v.shape), v.dtype) for k, v in ref.items()})
            core, rotate, _ = hms._kitchen()
            lut = out.get(name + ".weight_codebook")
            deq = core.dequantize_w4a8_int8_weight(out[name + ".weight"].cuda(), out[name + ".weight_s_rel"].cuda(),
                                                   out[name + ".weight_s_channel"].cuda(), lut.cuda() if lut is not None else None)
            # the stock dequant gives the weight back in its own basis (the ConvRot rotation is undone inside)
            self.assertLess(rel_err(deq.float().cpu(), w.float()), 0.15)
            x = rows.float()
            mine_err = rel_err(x @ deq.float().cpu().T, x @ w.float().T)
            stock_err = rel_err(x @ native.dequantize().float().cpu().T, x @ w.float().T)
            self.assertLessEqual(mine_err, stock_err * 1.02)

    @unittest.skipUnless(os.environ.get("HADES_MOSS_TEST_CUDA") == "1", "opt-in CUDA export checks")
    def test_quantized_exports_on_cuda(self):
        self.assertTrue(torch.cuda.is_available(), "HADES_MOSS_TEST_CUDA=1 needs CUDA")
        with patch.object(comfy.model_management, "get_torch_device", return_value=torch.device("cuda")):
            self.test_fp8_to_int8_export_loads_with_requested_layout()
            self.test_int8_to_int8_keeps_existing_quantized_weights()

    def test_fp8_lazy_pieces_are_converted_to_int8(self):
        state_dict = comfy.model_patcher.ModelPatcher.model_state_dict_for_saving
        pieces = []

        def lazy_state(model, dm, prefix):
            sd = state_dict(model, dm, prefix)
            for k, w in common.model_weights(model).items():
                if not isinstance(w, QuantizedTensor):
                    continue
                caster = comfy.model_patcher.LazyCastingQuantizedParam(model, prefix + k)
                for group_key in w.state_dict(k):
                    if group_key in sd:
                        sd[group_key] = comfy.model_patcher.LazyCastingParamPiece(caster, prefix + group_key, sd[group_key])
                        pieces.append(group_key)
            return sd

        with patch.object(comfy.model_patcher.ModelPatcher, "model_state_dict_for_saving", lazy_state):
            self.test_fp8_to_int8_export_loads_with_requested_layout()
        self.assertTrue(pieces)

    def test_int8_to_int8_keeps_existing_quantized_weights(self):
        model = load_int8(tiny_state_dict(22))
        before = model.model.diffusion_model.state_dict()
        path = saver.HaDeSMossModelSaver().save(model, "tests/int8_copy", saver.PRECISIONS[1], False)["result"][1]
        after = safetensors.torch.load_file(path)
        for k in before:
            if k.endswith(("proj.qkv.weight", "proj.o.weight", "proj.ffn_up_gate.weight", "proj.ffn_down.weight", "weight_scale", "comfy_quant")):
                torch.testing.assert_close(before[k], after[k], rtol=0, atol=0)

    def test_int8_saves_where_the_core_lazy_pieces_fail(self):
        """GitHub issue #1: when ComfyUI has not baked an int8 model's weights, the core wraps each int8 piece in an nn.Parameter and
        torch refuses it, so every int8 ConvRot model (merged or not) failed to save. The Saver then walks the model itself."""
        model = load_int8(tiny_state_dict(22))
        before = model.model.diffusion_model.state_dict()
        dm = model.model.diffusion_model
        ops = [comfy.utils.get_attr(dm, k[:-len(".weight")]) for k, w in common.model_weights(model).items()
               if isinstance(w, QuantizedTensor)]
        self.assertTrue(ops)
        made = []
        piece = saver._LazyQuantPiece.__init__

        def track(self_, caster, key):
            made.append(key)
            piece(self_, caster, key)

        def core(*args, **kwargs):
            raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")

        for precision in saver.PRECISIONS[:2]:
            made.clear()
            with patch.object(comfy.model_patcher.ModelPatcher, "model_state_dict_for_saving", core), \
                 patch.object(saver._LazyQuantPiece, "__init__", track), \
                 patch.object(comfy.model_management, "load_models_gpu", lambda *a, **k: None):
                for op in ops:  # as under dynamic VRAM: weights cast on use, not baked
                    op.comfy_cast_weights, op.comfy_patched_weights = True, False
                path = saver.HaDeSMossModelSaver().save(model, "tests/int8_issue1", precision, False)["result"][1]
            self.assertTrue(any(k.endswith("proj.o.weight") for k in made))
            after = safetensors.torch.load_file(path)
            for k in before:
                if k.endswith(("proj.qkv.weight", "proj.o.weight", "proj.ffn_up_gate.weight", "proj.ffn_down.weight")):
                    if precision == saver.PRECISIONS[1]:
                        torch.testing.assert_close(before[k], after[k], rtol=0, atol=0)
                    else:
                        self.assertEqual(after[k].dtype, torch.bfloat16)
                        expected = comfy.utils.get_attr(dm, k).dequantize().float()
                        self.assertLess(rel_err(after[k].float(), expected.cpu()), 0.01)
        with patch.object(comfy.model_patcher.ModelPatcher, "model_state_dict_for_saving",
                          lambda *a, **k: (_ for _ in ()).throw(RuntimeError("other"))):
            with self.assertRaisesRegex(RuntimeError, "other"):
                saver.lazy_state_dict(model)  # only that error is caught

    def test_int8_with_lora_saved_as_int8_requantizes_only_patched_layers(self):
        key = "layers.2.proj.o"
        g = torch.Generator().manual_seed(1)
        lora = {f"diffusion_model.{key}.lora_up.weight": torch.randn(DIM, 4, generator=g) * 0.05,
                f"diffusion_model.{key}.lora_down.weight": torch.randn(4, DIM, generator=g) * 0.05, f"diffusion_model.{key}.alpha": torch.tensor(4.0)}
        q = load_int8(tiny_state_dict(31), "q_lora")
        m = comfy.sd.load_lora_for_models(q, None, lora, 1.0, 0)[0]
        path = saver.HaDeSMossModelSaver().save(m, "tests/int8_lora", saver.PRECISIONS[1], False)["result"][1]
        raw_in = safetensors.torch.load_file(os.path.join(TMP, "q_lora.safetensors"))
        out = safetensors.torch.load_file(path)
        self.assertFalse(torch.equal(raw_in[f"{key}.weight"], out[f"{key}.weight"]))  # the LoRA is in the saved int8 weight
        self.assertFalse(torch.equal(raw_in[f"{key}.weight_scale"], out[f"{key}.weight_scale"]))
        self.assertEqual(out[f"{key}.weight"].dtype, torch.int8)
        for k in ("layers.3.proj.o.weight", "layers.3.proj.o.weight_scale", "layers.2.proj.qkv.weight"):  # untouched: byte for byte
            torch.testing.assert_close(raw_in[k], out[k], rtol=0, atol=0)

    def test_int8_model_saved_as_bf16_holds_no_int8(self):
        q = load_int8(tiny_state_dict(7))
        for precision, dtype in (("bfloat16", "BF16"), ("float32", "F32")):
            path = saver.HaDeSMossModelSaver().save(q, "tests/save", precision, False)["result"][1]
            with safetensors.safe_open(path, "pt") as f:
                keys = list(f.keys())
                with self.subTest(precision):
                    self.assertEqual({f.get_slice(k).get_dtype() for k in keys if k.endswith("proj.qkv.weight")}, {dtype})
                    self.assertFalse([k for k in keys if k.endswith(("comfy_quant", "weight_scale", "comfy_attention.config"))])
                    deq = comfy.utils.get_attr(q.model.diffusion_model, "layers.2.proj.qkv.weight").dequantize().float().to(torch.bfloat16).float()
                    torch.testing.assert_close(f.get_tensor("layers.2.proj.qkv.weight").float(), deq, rtol=0, atol=0)

    def test_int8_output_matches_comfy_org_layout(self):
        path = saver.HaDeSMossModelSaver().save(load(tiny_state_dict(8)), "tests/save", "int8 ConvRot (Comfy-Org layout)", False)["result"][1]
        with safetensors.safe_open(path, "pt") as f:
            keys = set(f.keys())
            self.assertEqual(f.get_slice("layers.0.proj.qkv.weight").get_dtype(), "I8")
            self.assertEqual(f.get_slice("text_embedder.proj.weight").get_dtype(), "BF16")
            self.assertTrue({"layers.0.proj.qkv.weight_scale", "layers.0.proj.qkv.comfy_quant", "layers.5.comfy_attention.config"} <= keys)

    def test_stochastic_round_is_unbiased_and_seeded(self):
        x = torch.full((200000,), 1.0 + 0.3 * 2 ** -7)  # 30% of the way from 1.0 to the next bfloat16 value
        r = common.stochastic_round_bf16(x, 1).float()
        self.assertEqual(set(r.unique().tolist()), {1.0, 1.0 + 2 ** -7})
        self.assertAlmostEqual(r.mean().item(), x[0].item(), delta=2 ** -7 * 0.01)
        torch.testing.assert_close(common.stochastic_round_bf16(x, 1), common.stochastic_round_bf16(x, 1), rtol=0, atol=0)
        y = torch.tensor([-0.75 * 2 ** -7 - 1.0, 3.0e38, float("inf"), float("nan")])
        out = common.stochastic_round_bf16(y, 2).float()
        self.assertTrue(out[0].item() in (-1.0, -1.0 - 2 ** -7))
        self.assertTrue(torch.isfinite(out[1]) and out[2].item() == float("inf") and torch.isnan(out[3]))

    def test_saver_stochastic_keeps_a_sub_step_lora(self):
        """A LoRA change of a quarter bfloat16 step: rounded to nearest it vanishes, stochastic rounding keeps it on average,
        float32 output keeps it exactly. Weights without patches are written unchanged."""
        sd = tiny_state_dict(9)
        key = "layers.1.proj.ffn_up_gate.weight"
        signs = torch.randint(0, 2, sd[key].shape, generator=torch.Generator().manual_seed(3)) * 2 - 1
        sd[key] = (signs * 0.02).to(torch.bfloat16)  # one magnitude, so one bfloat16 step for every weight
        w = sd[key].float()
        step = 2.0 ** (torch.floor(torch.log2(w.abs()[0, 0])).item() - 7)
        up = torch.rand(w.shape[0], 1, generator=torch.Generator().manual_seed(1)) * 2 - 1
        down = torch.rand(1, w.shape[1], generator=torch.Generator().manual_seed(2)) * 2 - 1
        scale = 0.25 * step  # |change| at most a quarter step
        lora = {f"diffusion_model.{key[:-len('.weight')]}.lora_up.weight": up * scale,
                f"diffusion_model.{key[:-len('.weight')]}.lora_down.weight": down,
                f"diffusion_model.{key[:-len('.weight')]}.alpha": torch.tensor(1.0)}
        delta = (up @ down) * scale
        coef = {}
        for rounding, precision in (("nearest", "bfloat16"), ("stochastic", "bfloat16"), ("float32", "float32")):
            m, _ = comfy.sd.load_lora_for_models(load(sd, torch.bfloat16), None, lora, 1.0, 0)
            path = saver.HaDeSMossModelSaver().save(m, "tests/round", precision, False, rounding="nearest" if rounding == "float32" else rounding)["result"][1]
            with safetensors.safe_open(path, "pt") as f:
                got = f.get_tensor(key).float() - w
                coef[rounding] = (got.flatten() @ delta.flatten() / (delta.flatten() @ delta.flatten())).item()
                if precision == "bfloat16":
                    torch.testing.assert_close(f.get_tensor("layers.2.proj.qkv.weight"), sd["layers.2.proj.qkv.weight"], rtol=0, atol=0)
                else:  # float32: the patched weight exactly, not rounded to bfloat16 first
                    torch.testing.assert_close(got, delta, rtol=1e-4, atol=1e-7)
        self.assertLess(coef["nearest"], 0.5)
        self.assertAlmostEqual(coef["stochastic"], 1.0, delta=0.1)

    def test_saver_nearest_matches_live_lora_weights(self):
        """Two stacked LoRAs baked with rounding nearest: the file holds the weights ComfyUI computes when it loads the model
        with the LoRAs (ModelPatcher.patch_weight_to_device), element for element. float16 LoRA compute, as on most GPUs."""
        dev = comfy.model_management.get_torch_device()
        with patch.dict(comfy.model_management.LORA_COMPUTE_DTYPES, {dev: torch.float16}):
            self._saver_nearest_matches_live(dev)

    def test_saver_nearest_matches_dynamic_vram_lora_weights(self):
        """With ComfyUI's Dynamic VRAM loading the LoRAs are applied at each forward pass (LowVramPatch) on the weight cast to the
        compute dtype, in that dtype. The Saver's nearest file then holds those weights element for element (2026-12-05: a
        MossYume bake with two LoRAs rendered the live images pixel for pixel only with this path)."""
        dev = comfy.model_management.get_torch_device()
        with patch.object(saver, "dynamic_compute_dtype", lambda model: torch.bfloat16):
            self._saver_nearest_matches_live(dev, dynamic=True)

    def test_dynamic_compute_dtype_is_none_for_classic_loading(self):
        self.assertIsNone(common.dynamic_compute_dtype(types.SimpleNamespace(model=None)))
        self.assertIsNone(common.dynamic_compute_dtype(types.SimpleNamespace(is_dynamic=lambda: False, model=None)))
        m = types.SimpleNamespace(is_dynamic=lambda: True, model=types.SimpleNamespace(manual_cast_dtype=None, get_dtype=lambda: torch.bfloat16))
        self.assertEqual(common.dynamic_compute_dtype(m), torch.bfloat16)

    def _saver_nearest_matches_live(self, dev, dynamic=False):
        sd = tiny_state_dict(10)
        g = torch.Generator().manual_seed(4)
        keys = ("layers.1.proj.ffn_up_gate.weight", "layers.2.proj.qkv.weight")
        m = load(sd, torch.bfloat16)
        for strength in (0.5, 0.8):
            lora = {}
            for key in keys:
                base = f"diffusion_model.{key[:-len('.weight')]}"
                lora[f"{base}.lora_up.weight"] = torch.randn(sd[key].shape[0], 4, generator=g) * 0.01
                lora[f"{base}.lora_down.weight"] = torch.randn(4, sd[key].shape[1], generator=g)
                lora[f"{base}.alpha"] = torch.tensor(4.0)
            m, _ = comfy.sd.load_lora_for_models(m, None, lora, strength, 0)
        # the weights loading would give, taken before the Saver loads (and so patches) the model
        if dynamic:  # LowVramPatch.__call__ at sampling time: the weight cast to the compute dtype, the patches in that dtype
            live = {key: comfy.lora.calculate_weight(m.patches[f"diffusion_model.{key}"], common.key_patches(m, f"diffusion_model.{key}")[0][0].to(dev, torch.bfloat16, copy=True),
                                                     f"diffusion_model.{key}", intermediate_dtype=torch.bfloat16).to("cpu", torch.bfloat16) for key in keys}
        else:
            live = {key: m.patch_weight_to_device(f"diffusion_model.{key}", device_to=dev, return_weight=True).to("cpu", torch.bfloat16) for key in keys}
        path = saver.HaDeSMossModelSaver().save(m, "tests/live_nearest", "bfloat16", False, rounding="nearest")["result"][1]
        with safetensors.safe_open(path, "pt") as f:
            for key in keys:
                torch.testing.assert_close(f.get_tensor(key), live[key], rtol=0, atol=0)
            torch.testing.assert_close(f.get_tensor("layers.3.proj.qkv.weight"), sd["layers.3.proj.qkv.weight"], rtol=0, atol=0)

    def test_image_output_without_vae_is_reported(self):
        prompt = {"9": {"class_type": "HaDeSMossKSampler", "inputs": {}}, "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 1]}}}
        with self.assertRaisesRegex(ValueError, "no VAE"):
            sampler.HaDeSMossKSampler().sample(None, None, None, None, 0, 1, 1.0, "euler", "simple", 1.0, 0.0, "off", prompt=prompt, unique_id="9")

    def test_turbo_applies_lora_and_its_settings(self):
        g = torch.Generator().manual_seed(9)
        name = "layers.3.proj.o"
        lora = {f"diffusion_model.{name}.lora_up.weight": torch.randn(DIM, 2, generator=g), f"diffusion_model.{name}.lora_down.weight": torch.randn(2, DIM, generator=g),
                f"diffusion_model.{name}.alpha": torch.tensor(2.0)}
        safetensors.torch.save_file(lora, os.path.join(TMP, "turbo_test.safetensors"))
        turbo = sampler.HaDeSMossTurbo().pick("turbo_test.safetensors", 1.0, 4, 1.0)[0]
        seen = {}

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen.update(steps=steps, cfg=cfg, sampler=sampler_name, scheduler=scheduler, patched=sorted(model.patches))
            return ({"samples": torch.zeros(1, 128, 4, 4)},)

        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "beta", 1.0, 0.0,
                                                      "block 22, all steps", turbo=turbo)[2]
        finally:
            sampler.nodes.common_ksampler = original
        self.assertEqual({k: seen[k] for k in ("steps", "cfg", "sampler", "scheduler")}, {"steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"})
        self.assertEqual(seen["patched"], [f"diffusion_model.{name}.weight"])
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["turbo"], meta["slg"], meta["steps"]), ("turbo_test.safetensors", "off", 4))
        values = sampler.HaDeSMossSamplerMetadata().read(info)["result"]
        self.assertEqual((values[1], values[2], values[7]), (4, 1.0, "turbo_test.safetensors:1"))
        self.assertEqual(common.parse_info_meta(values[8])["node"], "sampler_metadata")
        # the turbo node's steps widget replaces 4; the KSampler's own steps (25) stay ignored
        sampler.nodes.common_ksampler = fake_ksampler
        try:
            info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "beta", 1.0, 0.0,
                                                      "off", turbo=sampler.HaDeSMossTurbo().pick("turbo_test.safetensors", 1.0, 6, 1.0)[0])[2]
        finally:
            sampler.nodes.common_ksampler = original
        self.assertEqual((seen["steps"], common.parse_info_meta(info)["steps"]), (6, 6))
        # the turbo node's CFG, sampler and scheduler replace CFG 1, euler / simple
        sampler.nodes.common_ksampler = fake_ksampler
        try:
            info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "euler", "beta", 1.0, 0.0, "off",
                                                      turbo=sampler.HaDeSMossTurbo().pick("turbo_test.safetensors", 1.0, 12, 1.5, "er_sde", "simple")[0])[2]
        finally:
            sampler.nodes.common_ksampler = original
        self.assertEqual({k: seen[k] for k in ("steps", "cfg", "sampler", "scheduler")}, {"steps": 12, "cfg": 1.5, "sampler": "er_sde", "scheduler": "simple"})
        self.assertEqual((common.parse_info_meta(info)["cfg"], common.parse_info_meta(info)["sampler"]), (1.5, "er_sde"))


    def test_turbo_auto_reads_the_file(self):
        """Polish 2026-12-10: steps / cfg 0 (the new defaults) take the LoRA file's own settings (metadata first, then 'N steps' in
        the name at CFG 1), and its shift when the KSampler's flow_shift is 0; a file that names nothing is an error only when the
        turbo is on."""
        g = torch.Generator().manual_seed(21)
        name = "layers.3.proj.o"
        lora = {f"diffusion_model.{name}.lora_up.weight": torch.randn(DIM, 2, generator=g), f"diffusion_model.{name}.lora_down.weight": torch.randn(2, DIM, generator=g)}
        safetensors.torch.save_file(lora, os.path.join(TMP, "turbo_meta.safetensors"), metadata={"settings": "8 steps, euler / simple, CFG 2, shift 9, strength 1.0"})
        safetensors.torch.save_file(lora, os.path.join(TMP, "community-8steps-lora.safetensors"))
        safetensors.torch.save_file(lora, os.path.join(TMP, "turbo_plain.safetensors"))
        node = sampler.HaDeSMossTurbo()
        self.assertEqual(node.INPUT_TYPES()["required"]["steps"][1]["default"], 0)
        turbo, tinfo = node.pick("turbo_meta.safetensors", 1.0)
        self.assertEqual((turbo["steps"], turbo["cfg"], turbo["shift"]), (8, 2.0, 9.0))
        self.assertIn("auto from the file metadata", tinfo)
        self.assertEqual(node.pick("turbo_meta.safetensors", 1.0, 6)[0]["steps"], 6)  # a set count wins, CFG still auto
        self.assertEqual(node.pick("turbo_meta.safetensors", 1.0, 6)[0]["cfg"], 2.0)
        named = node.pick("community-8steps-lora.safetensors", 1.0)[0]
        self.assertEqual((named["steps"], named["cfg"], "shift" in named), (8, 1.0, False))
        with self.assertRaisesRegex(ValueError, "auto cannot pick"):
            node.pick("turbo_plain.safetensors", 1.0)
        node.pick("turbo_plain.safetensors", 1.0, enabled=False)  # off: nothing to pick
        self.assertNotIn("shift", node.pick("turbo_meta.safetensors", 1.0, 4, 1.0)[0])  # saved 4 / 1: as before, no shift
        seen = {}

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen.update(steps=steps, cfg=cfg, shift=float(model.get_model_object("model_sampling").shift))
            return ({"samples": torch.zeros(1, 128, 4, 4)},)

        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "simple", 1.0, 0.0, "off", turbo=turbo)
            self.assertEqual(seen, {"steps": 8, "cfg": 2.0, "shift": 9.0})
            sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "simple", 1.0, 7.0, "off", turbo=turbo)
            self.assertEqual(seen["shift"], 7.0)  # a set flow_shift wins
        finally:
            sampler.nodes.common_ksampler = original


    def test_save_destinations(self):
        """Polish 2026-12-10: the Model Saver writes into models/diffusion_models (the old default prefix 'diffusion_models/...' lands
        there, not in a nested folder); the LoRA tools keep the export name's subfolders inside models/loras and never leave it."""
        self.assertEqual(saver.model_prefix("diffusion_models/MOSS_my_merge"), "MOSS_my_merge")
        self.assertEqual(saver.model_prefix("Unet\\x/y"), "x/y")
        self.assertEqual(saver.model_prefix("MOSS/merges/a"), "MOSS/merges/a")
        self.assertEqual(saver.model_prefix("diffusion_models/"), "MOSS_HaDeS_Merged")
        self.assertEqual(saver.model_save_dir(), os.path.abspath(TMP))
        path = saver.HaDeSMossModelSaver().save(load(tiny_state_dict(8)), "diffusion_models/dest/old_default", "bfloat16", False)["result"][1]
        self.assertEqual(os.path.dirname(path), os.path.join(os.path.abspath(TMP), "dest"))
        sub = loras.lora_output_path("MOSS/sub/my_lora.safetensors", "d", overwrite_existing=True)
        self.assertEqual(sub, os.path.join(os.path.abspath(TMP), "MOSS", "sub", "my_lora.safetensors"))
        self.assertEqual(loras.lora_output_path("../../evil", "d", overwrite_existing=True), os.path.join(os.path.abspath(TMP), "evil.safetensors"))
        self.assertEqual(loras.lora_output_path("  ", "d", overwrite_existing=True), os.path.join(os.path.abspath(TMP), "d.safetensors"))
        first = loras.lora_output_path("MOSS/sub/twice", "d")
        self.assertTrue(loras.lora_output_path("MOSS/sub/twice", "d").endswith("twice_001.safetensors"))
        self.assertTrue(first.endswith(os.path.join("sub", "twice.safetensors")))


    def test_draft_preview(self):
        """MOSS Draft Preview (2026-12-03): a 25-step final gets Turbo Faithful at CFG 2, shift 9 on a clone; a turbo final gets the
        model as it is at CFG 1 and its own shift; a missing Faithful file is an error that says where to get it."""
        g = torch.Generator().manual_seed(11)
        name = "layers.2.proj.o"
        os.makedirs(os.path.join(TMP, "MOSS", "pcm"), exist_ok=True)
        safetensors.torch.save_file({f"diffusion_model.{name}.lora_up.weight": torch.randn(DIM, 2, generator=g),
                                     f"diffusion_model.{name}.lora_down.weight": torch.randn(2, DIM, generator=g)},
                                    os.path.join(TMP, "draft_other.safetensors"))
        self.assertEqual(sampler.find_faithful(["a.safetensors", "MOSS\pcm\\" + sampler.FAITHFUL_FILE]), "MOSS\pcm\\" + sampler.FAITHFUL_FILE)
        self.assertIsNone(sampler.find_faithful(["x_" + sampler.FAITHFUL_FILE]))

        class VAE:
            def decode(self, samples):
                return torch.zeros(samples.shape[0], samples.shape[2] * 16, samples.shape[3] * 16, 3)

        seen = {}

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen.update(steps=steps, cfg=cfg, sampler=sampler_name, scheduler=scheduler, patched=sorted(model.patches),
                        shift=float(model.get_model_object("model_sampling").shift), seed=seed)
            return ({"samples": torch.zeros(1, 128, 4, 6)},)

        model = load(tiny_state_dict(12))
        latent = {"samples": torch.zeros(1, 128, 4, 6)}
        node = sampler.HaDeSMossDraftPreview()
        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            if sampler.find_faithful(sampler.folder_paths.get_filename_list("loras")) is None:
                with self.assertRaisesRegex(ValueError, "huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo"):
                    node.draft(model, VAE(), [], [], latent, 5, sampler.FINAL_25, 4)
            image, info = node.draft(model, VAE(), [], [], latent, 5, sampler.FINAL_25, 4, "draft_other.safetensors")
            self.assertEqual((seen["steps"], seen["cfg"], seen["sampler"], seen["scheduler"], seen["shift"], seen["seed"]),
                             (4, 2.0, "euler", "simple", 9.0, 5))
            self.assertEqual(seen["patched"], [f"diffusion_model.{name}.weight"])
            self.assertEqual(tuple(image.shape), (1, 64, 96, 3))
            meta = common.parse_info_meta(info)
            self.assertEqual((meta["node"], meta["draft_lora"], meta["flow_shift"], meta["width"]), ("draft_preview", "draft_other.safetensors", 9.0, 96))
            self.assertEqual(model.patches, {})  # the final's model is untouched
            node.draft(model, VAE(), [], [], latent, 5, sampler.FINAL_TURBO, 3)
            self.assertEqual((seen["steps"], seen["cfg"], seen["shift"], seen["patched"]), (3, 1.0, 5.0, []))
        finally:
            sampler.nodes.common_ksampler = original

    def test_turbo_checks_the_lora_and_strength_zero(self):
        """Audit 0.8.0 #1: a LoRA for another model must not switch on the few-step settings; strength 0 means no turbo."""
        safetensors.torch.save_file({"lora_unet_other_model.lora_up.weight": torch.ones(4, 2), "lora_unet_other_model.lora_down.weight": torch.ones(2, 4)},
                                    os.path.join(TMP, "turbo_foreign.safetensors"))
        seen = {}

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen.update(steps=steps, cfg=cfg)
            return ({"samples": torch.zeros(1, 128, 4, 4)},)

        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            with self.assertRaisesRegex(ValueError, "changes no weight"):
                sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "simple", 1.0, 0.0, "off",
                                                   turbo=sampler.HaDeSMossTurbo().pick("turbo_foreign.safetensors", 1.0, 4, 1.0)[0])
            self.assertEqual(seen, {})
            info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 2.5, "er_sde", "simple", 1.0, 0.0, "off",
                                                      turbo=sampler.HaDeSMossTurbo().pick("turbo_foreign.safetensors", 0.0)[0])[2]
        finally:
            sampler.nodes.common_ksampler = original
        meta = common.parse_info_meta(info)
        self.assertEqual((seen["steps"], seen["cfg"], meta["steps"], "turbo" in meta), (25, 2.5, 25, False))

    def test_turbo_switched_off_samples_with_the_ksampler_settings(self):
        """enabled off: no LoRA applied (even a foreign one), the KSampler's own steps / CFG, no turbo in the metadata."""
        seen = {}

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen.update(steps=steps, cfg=cfg, sampler=sampler_name)
            return ({"samples": torch.zeros(1, 128, 4, 4)},)

        turbo, tinfo = sampler.HaDeSMossTurbo().pick("turbo_foreign.safetensors", 0.25, 15, 2.5, "euler", "simple", enabled=False)
        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, None, 7, 25, 3.0, "er_sde", "simple", 1.0, 0.0, "off",
                                                      turbo=turbo)[2]
        finally:
            sampler.nodes.common_ksampler = original
        meta = common.parse_info_meta(info)
        self.assertEqual((seen, meta["steps"], "turbo" in meta), ({"steps": 25, "cfg": 3.0, "sampler": "er_sde"}, 25, False))
        self.assertIs(common.parse_info_meta(tinfo)["enabled"], False)
        self.assertIn("off: the KSampler uses its own settings", tinfo)
        # enabled is added after cfg / sampler_name / scheduler, not in place of them (a second "optional" key once dropped them)
        self.assertEqual(list(sampler.HaDeSMossTurbo.INPUT_TYPES()["optional"]), ["cfg", "sampler_name", "scheduler", "enabled"])

    def test_denoise_zero_passes_the_latent_through(self):
        """Audit 0.8.0 #4: denoise 0 used to raise ZeroDivisionError while building the metadata."""
        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            return (latent,)

        original, sampler.nodes.common_ksampler = sampler.nodes.common_ksampler, fake_ksampler
        try:
            for mode in (sampler.DENOISE_CORE, sampler.DENOISE_EXACT):
                info = sampler.HaDeSMossKSampler().sample(load(tiny_state_dict(10)), None, None, {"samples": torch.zeros(1, 128, 4, 4)}, 7, 4, 1.0,
                                                          "euler", "simple", 0.0, 0.0, "off", denoise_mode=mode)[2]
                meta = common.parse_info_meta(info)
                self.assertEqual((meta["start_sigma"], meta["steps_run"], "schedule_steps" in meta), (0.0, 0, False))
        finally:
            sampler.nodes.common_ksampler = original


class TestImageSaver(unittest.TestCase):
    def test_decode_fitting_makes_room_then_tiles(self):
        """1.0.7: the decode asks ComfyUI for the measured memory (flux2-vae's measured curve, not its own estimate), decodes
        each image whole when that fits, else in the largest tile that fits, and says so."""
        calls = []

        class Patcher:
            free = 40 * 2**30

            def get_free_memory(self, device):
                return self.free

        class Vae:
            device, patcher, disable_offload = torch.device("cuda"), Patcher(), False

            def decode(self, s):
                calls.append(("whole", s.shape[0]))
                return torch.zeros(s.shape[0], s.shape[-2] * 16, s.shape[-1] * 16, 3)

            def decode_tiled(self, s, tile_x, tile_y, overlap):
                calls.append(("tiled", tile_x, s.shape[0]))
                return torch.zeros(s.shape[0], s.shape[-2] * 16, s.shape[-1] * 16, 3)
        asked = []
        vae = Vae()
        with patch.object(common.comfy.model_management, "load_models_gpu", lambda m, memory_required=0, **k: asked.append(memory_required)):
            image, note = common.decode_fitting(vae, torch.zeros(2, 128, 128, 128))  # 2048 x 2048, two images
            self.assertEqual((calls, note, image.shape[0]), ([("whole", 1), ("whole", 1)], None, 2))
            self.assertAlmostEqual(asked[0] / 2**30, 28.62, delta=0.1)  # the measured peak at 2048 x 2048
            calls.clear()
            vae.patcher.free = 12 * 2**30  # 2944 x 3840 needs about 114 GiB: the largest tile under the free memory
            image, note = common.decode_fitting(vae, torch.zeros(2, 128, 240, 184))  # audit 38b8f4f: tiles one image at a time
            self.assertEqual((calls, image.shape[0]), ([("tiled", 96, 1), ("tiled", 96, 1)], 2))
            self.assertIn("1536 px tiles", note)
            self.assertNotIn("may still run out", note)
            calls.clear()
            vae.patcher.free = 1 * 2**30  # below the smallest tile's measured 1.31 GiB: tried, and said
            image, note = common.decode_fitting(vae, torch.zeros(1, 128, 240, 184))
            self.assertEqual(calls, [("tiled", 64, 1)])
            self.assertIn("may still run out of memory", note)

    def test_cleanup_covers_the_moves_and_hooks(self):
        """audit 38b8f4f M5 / M6: the Depth model's move to the GPU and the HMS hook registration are inside their cleanup."""
        depth = importlib.import_module(f"{PACK}.moss_depth_nodes")
        moved = []

        class Model:
            def to(self, device):
                moved.append(str(device))
                if str(device) != "cpu":
                    raise torch.cuda.OutOfMemoryError("half way")
        with patch.object(depth, "get_model", return_value=Model()), \
                patch.object(depth.folder_paths, "get_full_path", return_value="x.safetensors"), \
                patch.object(depth.comfy.model_management, "get_torch_device", return_value=torch.device("cuda")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                depth.HaDeSMossDepthMap().make(torch.zeros(1, 8, 8, 3), "x.safetensors", 512)
        self.assertEqual(moved, ["cuda", "cpu"])
        src = inspect.getsource(importlib.import_module(f"{PACK}.moss_hms"))
        self.assertLess(src.index("try:\n        # registered inside the cleanup"), src.index("register_forward_pre_hook"))

    def test_registry_wrapper_records_info(self):
        """1.0.7: every node with an info output records it under its signature; the class keeps its inputs and outputs."""
        class Node:
            RETURN_TYPES, RETURN_NAMES, FUNCTION = ("INT", "STRING"), ("value", "info"), "run"

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"a": ("INT",)}}

            def run(self, a):
                return {"ui": {}, "result": (a, common.format_info("x", "latent", seed=a, width=8, height=8))}
        common.wrap_for_registry(Node)
        self.assertEqual(Node.INPUT_TYPES()["required"], {"a": ("INT",)})
        self.assertEqual(set(Node.INPUT_TYPES()["hidden"].values()), {"PROMPT", "UNIQUE_ID"})
        graph = {"5": {"class_type": "Node", "inputs": {"a": 3}}}
        out = getattr(Node(), Node.FUNCTION)(a=3, hades_graph=graph, hades_node_id="5")
        self.assertEqual(out["result"][0], 3)
        self.assertEqual(common.recorded_info(graph, "5")["seed"], 3)
        self.assertIsNone(common.recorded_info({"5": {"class_type": "Node", "inputs": {"a": 4}}}, "5"))  # other inputs: not this run
        self.assertTrue(all(getattr(c, "_hades_registry", False) for c in (sampler.HaDeSMossKSampler, enhancer.HaDeSMossPromptEnhancer, telemetry.HaDeSMossSuiteTelemetry)
                            if hasattr(c, "RETURN_NAMES")))

    def test_is_changed_takes_the_hidden_inputs(self):
        """1.0.9: ComfyUI passes the registry's hidden inputs to IS_CHANGED too. The Loader's and the Metadata Reader's raised, and
        ComfyUI ran them (and everything after them) again on every run. Every wrapped IS_CHANGED takes them and stays stable."""
        pack = importlib.import_module(PACK)
        hidden = {"hades_graph": {"1": {"class_type": "x", "inputs": {}}}, "hades_node_id": "1"}
        args = {"HaDeSMossLoader": {"unet_name": "missing.safetensors", "clip_name": "missing.safetensors", "vae_name": "missing.safetensors"},
                "HaDeSMossMetadataReader": {"lora_name": "none", "model_name": "none", "sha256": False}}
        for name, kwargs in args.items():
            cls = pack.NODE_CLASS_MAPPINGS[name]
            self.assertTrue(cls._hades_registry, name)
            a = cls.IS_CHANGED(**kwargs, **hidden)
            self.assertEqual(a, cls.IS_CHANGED(**kwargs, **hidden), name)
            self.assertEqual(a, cls.IS_CHANGED(**kwargs), name)
        for name, cls in pack.NODE_CLASS_MAPPINGS.items():  # no wrapped IS_CHANGED without the filter
            if getattr(cls, "_hades_registry", False) and hasattr(cls, "IS_CHANGED"):
                self.assertIn("hades_graph", inspect.signature(cls.IS_CHANGED).parameters, name)

    def test_saver_reads_the_graph_without_telemetry(self):
        """1.0.7: metadata not connected: the Saver walks up from its images to the HaDeS nodes' recorded infos. With two
        KSamplers the stage is the one nearest to the images and the nodes feeding it (the first stage's Latent is not in it)."""
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        L = lambda i, slot=0: [str(i), slot]
        g = {"1": {"class_type": "HaDeSMossLoader", "inputs": {"model_name": "m.safetensors"}},
             "2": {"class_type": "HaDeSMossPromptEnhancer", "inputs": {"text": "A cat.", "clip": L(1, 1)}},
             "3": {"class_type": "HaDeSMossLatent", "inputs": {"seed": 7}},
             "4": {"class_type": "HaDeSMossKSampler", "inputs": {"model": L(1), "positive": L(2), "negative": L(2, 1), "latent": L(3)}},
             "5": {"class_type": "VAEDecode", "inputs": {"samples": L(4), "vae": L(1, 2)}},
             "9": {"class_type": "HaDeSMossImageSaver", "inputs": {"images": L(5), "filename_prefix": "tests/graph"}}}
        ks = dict(steps=8, cfg=1.0, sampler="euler", scheduler="simple", width=64, height=64, flow_shift=5.0, denoise=1.0)
        infos = {"1": f("x", "loader", model_file="m.safetensors", text_encoder="te.safetensors", vae="v.safetensors"),
                 "2": f("x", "prompt_enhancer", prompt="A cat.", negative="blurry"),
                 "3": f("x", "latent", width=64, height=64, batch=1, seed=7),
                 "4": f("x", "ksampler", seed=7, **ks)}
        for nid, info in infos.items():
            common.record_info(g, nid, info)
        metas, primary = isaver.graph_metas(g, "9")
        self.assertEqual([m["node"] for m in metas], ["loader", "prompt_enhancer", "latent", "ksampler"])
        self.assertIsNone(primary)
        tel = telemetry.HaDeSMossSuiteTelemetry().audit("T", **{f"info_{i}": infos[k] for i, k in enumerate("1234", 1)})["result"][1]
        with_tel = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph", False, False, metadata=tel)["result"][0]
        alone = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph", False, False, prompt=g, unique_id="9")
        self.assertEqual(alone["result"][0], with_tel)
        self.assertTrue(common.parse_info_meta(alone["result"][1])["from_graph"])
        # a second stage: decode -> encode -> KSampler at denoise 0.3 -> decode -> Saver
        g2 = dict(g)
        g2["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": L(5), "vae": L(1, 2)}}
        g2["7"] = {"class_type": "HaDeSMossKSampler", "inputs": {"model": L(1), "positive": L(2), "negative": L(2, 1), "latent": L(6)}}
        g2["8"] = {"class_type": "VAEDecode", "inputs": {"samples": L(7), "vae": L(1, 2)}}
        g2["9"] = {"class_type": "HaDeSMossImageSaver", "inputs": {"images": L(8), "filename_prefix": "tests/graph2"}}
        for nid, info in infos.items():
            common.record_info(g2, nid, info)
        common.record_info(g2, "7", f("x", "ksampler", seed=22, **dict(ks, steps=12, denoise=0.3)))
        metas, primary = isaver.graph_metas(g2, "9")
        self.assertEqual([m["node"] for m in metas], ["loader", "prompt_enhancer", "latent", "ksampler", "ksampler"])
        self.assertEqual([m["node"] for m in primary], ["loader", "prompt_enhancer", "ksampler"])
        self.assertEqual(primary[-1]["seed"], 22)
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph2", False, False, prompt=g2, unique_id="9")
        self.assertIn("Steps: 12", out["result"][0])
        self.assertIn("Seed: 22", out["result"][0])
        self.assertIn("nearest to the images", out["ui"]["text"][0])
        # a LoRA used only in the first stage still gets its hash (Civitai links every file used), the settings stay the second's
        safetensors.torch.save_file({"x": torch.ones(2)}, os.path.join(TMP, "first_stage.safetensors"))
        g5 = {k: dict(v) for k, v in g2.items()}
        g5["11"] = {"class_type": "HaDeSMossMultiLora", "inputs": {"model": L(1)}}
        g5["4"] = dict(g5["4"], inputs=dict(g5["4"]["inputs"], model=L(11)))
        for nid, info in dict(infos, **{"7": f("x", "ksampler", seed=22, **dict(ks, steps=12, denoise=0.3)),
                                        "11": f("x", "multi_lora", enabled=True, loras=[{"name": "first_stage.safetensors", "strength": 1.0}])}).items():
            common.record_info(g5, nid, info)
        params = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph5", True, False, prompt=g5, unique_id="9")["result"][0]
        self.assertIn("Seed: 22", params)
        self.assertIn('Lora hashes: "first_stage: ', params)
        # a second Enhancer drafting a layout upstream of the first: the prompt is the one on the KSampler's positive input
        g4 = {k: dict(v) for k, v in g2.items()}
        g4["10"] = {"class_type": "HaDeSMossPromptEnhancer", "inputs": {"text": "boxes", "clip": L(1, 1)}}
        g4["2"] = {"class_type": "HaDeSMossPromptEnhancer", "inputs": {"text": L(10), "clip": L(1, 1)}}
        for nid, info in dict(infos, **{"7": f("x", "ksampler", seed=22, **dict(ks, steps=12, denoise=0.3)),
                                        "10": f("x", "prompt_enhancer", prompt="LAYOUT BOXES", negative="")}).items():
            common.record_info(g4, nid, info)
        metas, primary = isaver.graph_metas(g4, "9")
        self.assertEqual([m.get("prompt") for m in metas if m["node"] == "prompt_enhancer"], ["A cat.", "LAYOUT BOXES"])
        self.assertEqual([m["node"] for m in primary], ["loader", "prompt_enhancer", "ksampler"])
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph4", False, False, prompt=g4, unique_id="9")
        self.assertTrue(out["result"][0].startswith("A cat.\n"), out["result"][0])
        # audit 38b8f4f A2: a switch fed by two KSamplers (seeds 1 and 2) picks no stage by input order; the note asks for one
        g6 = {k: dict(v) for k, v in g.items()}
        g6["7"] = {"class_type": "HaDeSMossKSampler", "inputs": {"model": L(1), "positive": L(2), "negative": L(2, 1), "latent": L(3), "seed": 2}}
        g6["4"] = dict(g6["4"], inputs=dict(g6["4"]["inputs"], seed=1))
        g6["5"] = {"class_type": "ImageSwitch", "inputs": {"a": L(4, 1), "b": L(7, 1), "select": "b"}}
        g6["9"] = {"class_type": "HaDeSMossImageSaver", "inputs": {"images": L(5)}}
        for nid, info in dict(infos, **{"4": f("x", "ksampler", seed=1, **ks), "7": f("x", "ksampler", seed=2, **ks)}).items():
            common.record_info(g6, nid, info)
        metas, primary = isaver.graph_metas(g6, "9")
        self.assertIsNone(primary)
        self.assertEqual(sorted(m["seed"] for m in metas if m["node"] == "ksampler"), [1, 2])
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph6", False, False, prompt=g6, unique_id="9")
        self.assertIn("primary_stage_metadata", out["ui"]["text"][0])
        # M1: two identical nodes with their own ids keep their own infos
        twin = {"1": {"class_type": "HaDeSMossLatent", "inputs": {"seed": 5}}, "2": {"class_type": "HaDeSMossLatent", "inputs": {"seed": 5}}}
        common.record_info(twin, "1", f("first", "latent", seed=5, tag="one"))
        common.record_info(twin, "2", f("second", "latent", seed=5, tag="two"))
        self.assertEqual((common.recorded_info(twin, "1")["tag"], common.recorded_info(twin, "2")["tag"]), ("one", "two"))
        # nothing recorded upstream (a core-only pipeline): saved, with the note
        g3 = {"5": {"class_type": "EmptyImage", "inputs": {}}, "9": {"class_type": "HaDeSMossImageSaver", "inputs": {"images": L(5)}}}
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/graph3", False, False, prompt=g3, unique_id="9")
        self.assertIn("no HaDeS node info found", out["ui"]["text"][0])

    def test_date_token_in_filename_prefix(self):
        """YouTube report 2026-12-01: %date:...% stayed literal (the frontend expands it only for core save nodes) and the ':' broke
        the file name. The Saver expands it with the frontend's tokens; HH also means hours; unknown letters stay."""
        import time
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        now = time.struct_time((2026, 3, 4, 7, 8, 9, 0, 63, 0))
        self.assertEqual(isaver.expand_tokens("MOSS/x_%date:yyyy-MM-dd_HH-mm-ss%", [], now), "MOSS/x_2026-03-04_07-08-09")
        self.assertEqual(isaver.expand_tokens("%date:yy.M.d hh-m-s%", [], now), "26.3.4 07-8-9")
        self.assertEqual(isaver.expand_tokens("%date:yyyy%/a_%date:MM%", [], now), "2026/a_03")
        self.assertEqual(isaver.expand_tokens("%date:hh:mm%", [], now), "07_08")  # a ':' typed in the format is not a file name
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/stamp_%date:yyyy-MM-dd_HH-mm-ss%", False, False)
        name = out["ui"]["images"][0]["filename"]
        self.assertNotIn("%", name)
        self.assertRegex(name, r"^stamp_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{5}_\.png$")

    def test_two_stages_without_primary_warn(self):
        """Audit 0.8.0 #2: two KSamplers in metadata and no primary_stage_metadata is ambiguous; the node says so."""
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        tel = json.dumps({"nodes": [common.parse_info_meta(f("x", "ksampler", seed=1, steps=4, cfg=1.0, sampler="euler", scheduler="simple",
                                                             width=64, height=64, flow_shift=5.0)),
                                    common.parse_info_meta(f("x", "ksampler", seed=22, steps=12, cfg=1.0, sampler="euler", scheduler="simple",
                                                             width=64, height=64, flow_shift=5.0))]})
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/two_stage", False, False, metadata=tel, positive="A cat.")
        self.assertIn("2 KSamplers", out["ui"]["text"][0])
        self.assertIn("primary_stage_metadata", common.parse_info_meta(out["result"][1])["notes"][0])

    def test_disable_metadata_removes_all_png_text(self):
        from PIL import Image
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        meta = common.format_info("private", "prompt_enhancer", prompt="PRIVATE", negative="PRIVATE NEGATIVE")
        for embed in (False, True):
            with patch.object(isaver.args, "disable_metadata", True):
                out = isaver.HaDeSMossImageSaver().save(torch.zeros(1, 8, 8, 3), "tests/private", False, embed,
                                                       metadata=meta, prompt={"private": "value"}, extra_pnginfo={"workflow": {"private": True}})
            item = out["ui"]["images"][0]
            with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
                self.assertEqual(png.text, {})
            self.assertIn("PRIVATE", out["result"][0])

    def test_write_metadata_off_keeps_only_the_workflow(self):
        """Audit 0.9.6 F06: embed_workflow off still wrote the prompt and resource names; write_metadata is now their own switch."""
        from PIL import Image
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        meta = common.format_info("private", "prompt_enhancer", prompt="PRIVATE", negative="PRIVATE NEGATIVE")
        for embed, chunks in ((False, set()), (True, {"prompt", "workflow"})):
            out = isaver.HaDeSMossImageSaver().save(torch.zeros(1, 8, 8, 3), "tests/no_meta", False, embed, metadata=meta,
                                                   prompt={"x": 1}, extra_pnginfo={"workflow": {"y": 2}}, write_metadata=False)
            item = out["ui"]["images"][0]
            with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
                self.assertEqual(set(png.text), chunks)
            self.assertFalse(common.parse_info_meta(out["result"][1])["metadata_written"])

    def test_png_carries_a1111_parameters_and_hashes(self):
        from PIL import Image
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        safetensors.torch.save_file({"x": torch.ones(3)}, os.path.join(TMP, "style.safetensors"))
        lora_hash = isaver.file_sha256(os.path.join(TMP, "style.safetensors"))[:10]
        infos = [f("x", "prompt_enhancer", mode="caption", width=1024, height=1024, image=False, decode_fallback=False, notes=[],
                   prompt="A red fox in snow.", negative="blurry"),
                 f("x", "latent", width=1024, height=1024, batch=1, seed=7),
                 f("x", "multi_lora", enabled=True, loras=[{"name": "style.safetensors", "strength": 0.8, "weights": 12}], turbo=[]),
                 f("x", "ksampler", width=1024, height=1024, steps=25, cfg=2.5, flow_shift=5.0, sampler="er_sde", scheduler="simple",
                   seed=7, denoise=1.0, slg="off")]
        tel = telemetry.HaDeSMossSuiteTelemetry().audit("T", **{f"info_{i + 1}": s for i, s in enumerate(infos)})["result"][1]
        out = isaver.HaDeSMossImageSaver().save(torch.rand(2, 64, 64, 3), "tests/img_%seed%", True, True, metadata=tel,
                                                prompt={"1": {}}, extra_pnginfo={"workflow": {"nodes": []}})
        params = out["result"][0]
        self.assertTrue(params.startswith("A red fox in snow.\nNegative prompt: blurry\nSteps: 25, Sampler: er_sde, Schedule type: simple, "
                                          "CFG scale: 2.5, Seed: 7, Size: 1024x1024"), params)
        self.assertIn(f'Lora hashes: "style: {lora_hash}"', params)
        self.assertIn(f'"lora:style": "{lora_hash}"', params)
        self.assertEqual(len(out["ui"]["images"]), 2)
        first = out["ui"]["images"][0]
        self.assertTrue(first["filename"].startswith("img_7_"))
        png = Image.open(os.path.join(folder_paths.get_output_directory(), first["subfolder"], first["filename"]))
        self.assertEqual(png.text["parameters"], params)
        self.assertEqual(json.loads(png.text["workflow"]), {"nodes": []})
        # one info connected directly instead of Telemetry
        self.assertIn("Seed: 7", isaver.HaDeSMossImageSaver().save(torch.rand(1, 64, 64, 3), "tests/img", False, False, metadata=infos[3])["result"][0])
        with self.assertRaisesRegex(ValueError, "connect Suite Telemetry"):
            isaver.HaDeSMossImageSaver().save(torch.rand(1, 64, 64, 3), "tests/img", False, False, metadata="not metadata")
        # no metadata connected: the image is still saved, with the prompt text given and a note
        out = isaver.HaDeSMossImageSaver().save(torch.rand(1, 64, 64, 3), "tests/nometa", False, False, positive="A cat.")
        self.assertEqual(len(out["ui"]["images"]), 1)
        self.assertTrue(out["result"][0].startswith("A cat."))
        self.assertIn("metadata not connected", out["ui"]["text"][0])

    def test_a_file_replaced_after_loading_gets_no_hash(self):
        """Audit 0.9.6 F08: the hash was read at save time, so a LoRA replaced under the same name after the pipeline loaded it was
        credited with the new file's hash."""
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        path = os.path.join(TMP, "swapped.safetensors")
        safetensors.torch.save_file({"x": torch.ones(3)}, path)
        sig = common.file_sig("loras", "swapped.safetensors")
        self.assertEqual(sig[0], os.path.getsize(path))
        meta = common.format_info("x", "multi_lora", enabled=True, turbo=[],
                                  loras=[{"name": "swapped.safetensors", "strength": 1.0, "weights": 2, "sig": sig}])
        params, notes = isaver.a1111_parameters([common.parse_info_meta(meta)], "A cat.", "", True)
        self.assertIn("Lora hashes", params)
        safetensors.torch.save_file({"x": torch.zeros(5)}, path)  # replaced with another file under the same name
        os.utime(path, ns=(sig[1] + 10**9, sig[1] + 10**9))
        params, notes = isaver.a1111_parameters([common.parse_info_meta(meta)], "A cat.", "", True)
        self.assertNotIn("Lora hashes", params)
        self.assertTrue(any("changed on disk after it was loaded" in n for n in notes))

    def test_primary_stage_keeps_full_pipeline_and_uses_only_selected_resources(self):
        from PIL import Image
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        files = {}
        for name, value in (("base.safetensors", 1), ("refine.safetensors", 2),
                            ("base_lora.safetensors", 3), ("refine_lora.safetensors", 4)):
            path = os.path.join(TMP, name)
            safetensors.torch.save_file({"x": torch.full((3,), value)}, path)
            files[name] = path
        def loader(name):
            return f("x", "loader", model=name, model_file=name + ".safetensors", precision="bfloat16",
                     vae="flux2-vae.safetensors", text_encoder="qwen.safetensors")
        def stage(prompt, name, lora, seed, steps, cfg, size):
            return [f("x", "prompt_enhancer", prompt=prompt, negative="blurry"), loader(name),
                    f("x", "multi_lora", enabled=True, loras=[{"name": lora + ".safetensors", "strength": 1.0}], turbo=[]),
                    f("x", "ksampler", width=size, height=size, steps=steps, cfg=cfg, flow_shift=5.0, sampler="euler",
                      scheduler="simple", seed=seed, denoise=1.0, slg="off")]
        base = stage("Base scene.", "base", "base_lora", 11, 8, 1.0, 1024)
        refine = stage("Refined scene.", "refine", "refine_lora", 22, 12, 1.5, 1536)
        audit = telemetry.HaDeSMossSuiteTelemetry().audit
        full_json = audit("All", **{f"info_{i + 1}": item for i, item in enumerate(base + refine)})["result"][1]
        refine_json = audit("Refine", **{f"info_{i + 1}": item for i, item in enumerate(refine)})["result"][1]
        paths = lambda folder, name: files.get(name)
        with patch.object(isaver.folder_paths, "get_full_path", side_effect=paths):
            saved = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/%model%_%seed%_%steps%", True, True,
                                                       metadata=full_json, primary_stage_metadata=refine_json,
                                                       prompt={"1": {}}, extra_pnginfo={"workflow": {"nodes": []}})
            legacy = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/legacy_%model%_%seed%", True, False,
                                                        metadata=full_json)
        params = saved["result"][0]
        self.assertTrue(params.startswith("Refined scene.\nNegative prompt: blurry\nSteps: 12, Sampler: euler, Schedule type: simple, "
                                          "CFG scale: 1.5, Seed: 22, Size: 1536x1536"), params)
        self.assertIn(f"Model hash: {isaver.file_sha256(files['refine.safetensors'])[:10]}", params)
        self.assertIn(f"refine_lora: {isaver.file_sha256(files['refine_lora.safetensors'])[:10]}", params)
        self.assertNotIn("base_lora", params)
        self.assertIn("refine_22_12_", saved["ui"]["images"][0]["filename"])
        item = saved["ui"]["images"][0]
        with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
            self.assertEqual(json.loads(png.text["hades_moss"]), json.loads(full_json)["nodes"])
            self.assertEqual(json.loads(png.text["hades_moss_primary_stage"]), json.loads(refine_json)["nodes"])
            self.assertEqual(json.loads(png.text["workflow"]), {"nodes": []})
        self.assertIn("Base scene.", legacy["result"][0])
        self.assertIn("Seed: 11", legacy["result"][0])
        self.assertIn("legacy_base_11_", legacy["ui"]["images"][0]["filename"])
        item = legacy["ui"]["images"][0]
        with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
            self.assertNotIn("hades_moss_primary_stage", png.text)
        with self.assertRaisesRegex(ValueError, "exactly one KSampler"):
            isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/invalid", False, False,
                                              primary_stage_metadata=full_json)
        sampler_only = refine[-1]
        partial = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/partial_%seed%", False, False,
                                                    metadata=full_json, primary_stage_metadata=sampler_only)
        self.assertIn("Seed: 22", partial["result"][0])
        self.assertNotIn("Model:", partial["result"][0])
        self.assertNotIn("Lora hashes:", partial["result"][0])
        self.assertIn("primary stage names no model", partial["ui"]["text"][0])
        with patch.object(isaver.args, "disable_metadata", True):
            private = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/private_stage", False, False,
                                                        metadata=full_json, primary_stage_metadata=refine_json)
        item = private["ui"]["images"][0]
        with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
            self.assertEqual(png.text, {})


    def test_ksampler_traces_the_files_its_model_comes_from(self):
        """The Model field: the KSampler walks its model input up to the loaders (core or Suite), through LoRA nodes and mergers,
        and skips other outputs of the same nodes (a MOSS Loader's CLIP is not the model)."""
        sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "sft.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "base.safetensors", "weight_dtype": "default"}},
                 "3": {"class_type": "HaDeSMossModelBlockMerger", "inputs": {"model1": ["1", 0], "model2": ["2", 0], "layers_24_29": 0.3}},
                 "4": {"class_type": "HaDeSMossMultiLora", "inputs": {"model": ["3", 0], "enabled": True, "loras": "[]"}},
                 "5": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["4", 0], "positive": ["7", 0]}},
                 "6": {"class_type": "HaDeSMossLoader", "inputs": {"unet_name": "moss.safetensors", "clip_name": "te.safetensors"}},
                 "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["6", 1], "text": "x"}},
                 "8": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["6", 0]}},
                 "9": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["1", 0]}},
                 "10": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ckpt.safetensors"}},
                 "11": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["10", 0]}}}
        self.assertEqual(sampler.model_files(graph, "5"), [{"file": "sft.safetensors", "folder": "diffusion_models"},
                                                           {"file": "base.safetensors", "folder": "diffusion_models"}])
        self.assertEqual(sampler.model_files(graph, "8"), [{"file": "moss.safetensors", "folder": "diffusion_models"}])
        self.assertEqual(sampler.model_files(graph, "11"), [{"file": "ckpt.safetensors", "folder": "checkpoints"}])
        graph["12"] = {"class_type": "HaDeSMossModelBlockMerger", "inputs": {"model1": ["1", 0], "model2": ["1", 0]}}
        graph["13"] = {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["12", 0]}}
        self.assertEqual(sampler.model_files(graph, "13"), [{"file": "sft.safetensors", "folder": "diffusion_models"}])
        self.assertEqual(sampler.model_files(None, "5"), [])
        self.assertEqual(sampler.model_files(graph, "404"), [])
        if "HaDeSMossLoader" in sampler.nodes.NODE_CLASS_MAPPINGS:  # registered in ComfyUI: its CLIP output is not the model
            graph["14"] = {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["6", 1]}}
            self.assertEqual(sampler.model_files(graph, "14"), [])

    def test_saver_names_the_sampled_model_and_lists_each_lora_once(self):
        """The Model field comes from the KSampler's model, not the first MOSS Loader (a Loader used only for its text encoder);
        a merge made in the workflow is named after its sources with no model hash; a LoRA in two stages is listed once."""
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        files = {}
        for name, value in (("loader_unet.safetensors", 1), ("sampled.safetensors", 2), ("turbo.safetensors", 3)):
            files[name] = os.path.join(TMP, name)
            safetensors.torch.save_file({"x": torch.full((3,), value)}, files[name])
        loader = f("x", "loader", model="loader_unet", model_file="loader_unet.safetensors", vae="v.safetensors", text_encoder="te.safetensors")
        ks = lambda **kw: f("x", "ksampler", **{**dict(width=64, height=64, steps=8, cfg=1.0, flow_shift=5.0, sampler="euler",
                                                       scheduler="simple", seed=3, denoise=1.0, slg="off", turbo="turbo.safetensors",
                                                       turbo_strength=1.0), **kw})
        enh = f("x", "prompt_enhancer", prompt="A fisherman.", negative="")
        audit = telemetry.HaDeSMossSuiteTelemetry().audit
        paths = lambda folder, name: files.get(name)
        one = audit("T", info_1=enh, info_2=loader, info_3=ks(model_files=[{"file": "sampled.safetensors", "folder": "diffusion_models"}]),
                    info_4=ks(denoise=0.25))["result"][1]
        merge = audit("T", info_1=enh, info_2=loader, info_3=ks(model_files=[{"file": "sft.safetensors", "folder": "diffusion_models"},
                                                                             {"file": "base.safetensors", "folder": "diffusion_models"}]))["result"][1]
        legacy = audit("T", info_1=enh, info_2=loader, info_3=ks())["result"][1]
        with patch.object(isaver.folder_paths, "get_full_path", side_effect=paths):
            p1 = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/%model%", True, False, metadata=one)
            p2 = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/%model%", True, False, metadata=merge)
            p3 = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/%model%", True, False, metadata=legacy)
        params = p1["result"][0]
        self.assertIn(f"Model hash: {isaver.file_sha256(files['sampled.safetensors'])[:10]}, Model: sampled,", params)
        self.assertNotIn("loader_unet", params)
        self.assertTrue(p1["ui"]["images"][0]["filename"].startswith("sampled_"))
        turbo_hash = isaver.file_sha256(files["turbo.safetensors"])[:10]
        self.assertIn(f'Lora hashes: "turbo: {turbo_hash}"', params)  # two KSamplers with the same turbo: once
        params = p2["result"][0]
        self.assertIn("Model: merge: sft + base,", params)
        self.assertNotIn("Model hash", params)
        self.assertNotIn('"model"', params)
        self.assertIn("merge made in the workflow", p2["ui"]["text"][0])
        self.assertTrue(p2["ui"]["images"][0]["filename"].startswith("merge_"))
        self.assertIn("Model: loader_unet,", p3["result"][0])  # a KSampler info without model_files: the first Loader, as before
        report = audit("T", info_1=ks(model_files=[{"file": "sft.safetensors", "folder": "diffusion_models"},
                                                   {"file": "base.safetensors", "folder": "diffusion_models"}]))["result"][0]
        self.assertIn("model=sft.safetensors + base.safetensors", report)

class TestControl(unittest.TestCase):
    class FakeVAE:
        latent_channels = 128

        def __init__(self):
            self.sizes = []

        def encode(self, img):
            self.sizes.append(tuple(img.shape))
            return torch.full((img.shape[0], 128, img.shape[1] // 16, img.shape[2] // 16), float(img.mean()))

    def test_maps_resized_in_pixels_and_depth_only(self):
        vae, latent = self.FakeVAE(), {"samples": torch.zeros(1, 128, 48, 32)}  # 512 x 768
        cond = [[torch.zeros(1, 4, 8), {}]]
        pos, neg, maps, info = control.HaDeSMossControl().apply(cond, cond, vae, latent, "off (depth only)", 8, 4.0, 1.0, 0.0, 1.0,
                                                                 depth_map=torch.rand(1, 1536, 1024, 3), color_map=torch.rand(1, 1536, 1024, 3))
        self.assertEqual(vae.sizes, [(1, 768, 512, 3)])  # only depth encoded, at the latent size
        concat = pos[0][1]["concat_latent_image"]
        self.assertEqual(tuple(concat.shape), (1, 256, 48, 32))
        self.assertEqual(float(concat[:, :128].abs().max()), 0.0)  # color off is a zero latent
        self.assertIn("concat_latent_image", neg[0][1])
        self.assertEqual(common.parse_info_meta(info)["maps"], "depth")

    def test_flat_regions_reduce_colors(self):
        out = control.flat_regions(torch.rand(1, 64, 64, 3), 4, 2.0)
        self.assertLessEqual(len(torch.unique(out.reshape(-1, 3), dim=0)), 4)

    def test_needs_a_map(self):
        with self.assertRaisesRegex(ValueError, "connect a depth_map"):
            control.HaDeSMossControl().apply([], [], self.FakeVAE(), {"samples": torch.zeros(1, 128, 4, 4)}, "flat regions", 8, 4.0, 1.0, 0.0, 1.0)


class TestCanvasCheck(unittest.TestCase):
    def test_sizes_compared_only_with_a_layout(self):
        f = common.format_info
        ks = dict(steps=25, cfg=2.5, flow_shift=5.0, sampler="er_sde", scheduler="simple", seed=1, denoise=1.0, slg="off")
        audit = lambda *infos: json.loads(telemetry.HaDeSMossSuiteTelemetry().audit("T", **{f"info_{i + 1}": s for i, s in enumerate(infos)})["result"][1])["findings"]
        # an upscale pass: latent 1024, KSampler 2048, no layout -> no error
        self.assertEqual([x for x in audit(f("x", "latent", width=1024, height=1024, batch=1), f("x", "ksampler", width=2048, height=2048, **ks))
                          if x["level"] == "error"], [])
        # the Prompt Enhancer's layout canvas against the KSampler's -> error
        enh = f("x", "prompt_enhancer", mode="layout", width=1024, height=1536, image=False, decode_fallback=False, notes=[])
        self.assertTrue(any(x["level"] == "error" for x in audit(enh, f("x", "ksampler", width=1024, height=1024, **ks))))
        # with a Layout Editor, its canvas is the one used: the enhancer that wrote the first draft is not compared
        editor = f("x", "layout_editor", width=1024, height=1024, items=2, dropped=0)
        self.assertEqual([x for x in audit(enh, editor, f("x", "ksampler", width=1024, height=1024, **ks)) if x["level"] == "error"], [])
        # the editor's canvas against the KSampler's is still checked
        self.assertTrue(any(x["level"] == "error" for x in audit(enh, editor, f("x", "ksampler", width=1024, height=1536, **ks))))
        # one incomplete trailer is named and left out; the other checks still run (audit 0.8.1)
        broken = "x\nHADES_META " + json.dumps({"node": "ksampler", "steps": 25})
        found = audit(editor, f("x", "latent", width=512, height=512, batch=1), broken)
        self.assertTrue(any(x["level"] == "warning" and "KSampler info is incomplete" in x["message"] for x in found))
        self.assertTrue(any(x["level"] == "error" and "Canvas mismatch" in x["message"] for x in found))
        # caption mode carries no canvas
        cap = f("x", "prompt_enhancer", mode="caption", width=1024, height=1536, image=False, decode_fallback=False, notes=[])
        self.assertEqual([x for x in audit(cap, f("x", "ksampler", width=1024, height=1024, **ks)) if x["level"] == "error"], [])


class TestLoader(unittest.TestCase):
    def test_model_name_metadata_does_not_conflict_with_patcher(self):
        class Patcher:
            def set_attachments(self, key, value):
                self.key, self.value = key, value

        patcher = Patcher()
        info = common.format_model_info("loader", "loader", patcher, model="m.safetensors", model_file="MOSS/m.safetensors")
        self.assertEqual(patcher.key, "hades_moss_recipe")
        self.assertEqual(patcher.value["model"], "m.safetensors")
        self.assertEqual(common.parse_info_meta(info)["model_file"], "MOSS/m.safetensors")

    def test_precision_and_telemetry_note(self):
        loader = importlib.import_module(f"{PACK}.moss_loader_nodes")
        sd = tiny_state_dict(9)
        self.assertIn(loader.model_precision(load(sd)), ("bf16", "fp32"))  # the precision in memory: fp32 when ComfyUI runs on the CPU
        q = loader.model_precision(load_int8(sd))
        self.assertTrue(q.startswith("int8") and "weights (TensorWiseINT8Layout)" in q, q)

        info = common.format_info("x", "loader", model="m.safetensors", precision=q, weight_dtype="default", attention="comfy_kitchen_int8",
                                  layers=LAYERS, text_encoder="te.safetensors", vae="flux2-vae.safetensors")
        findings = json.loads(telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=info)["result"][1])["findings"]
        self.assertTrue(any("2.2x faster than bf16" in f["message"] for f in findings))


class TestCompareSheet(unittest.TestCase):

    def test_quant_formats_are_named_from_the_file_and_the_weights(self):
        """Audit 0.9.6 F04: an HMS model read as 'int8' (Loader) and 'int8 ConvRot' (Metadata Reader). The reader now reads each
        comfy_quant descriptor and the HMS recipe; the Loader tells W6A8 from W4A8 by the packed width."""
        loader = importlib.import_module(f"{PACK}.moss_loader_nodes")
        conf = lambda fmt, **kw: torch.tensor(list(json.dumps({"format": fmt, **kw}).encode()), dtype=torch.uint8)
        sd = {"layers.0.proj.o.weight": torch.zeros(4, 3, dtype=torch.int8), "layers.0.proj.o.comfy_quant": conf("w6a8_int8"),
              "layers.0.proj.ffn_down.weight": torch.zeros(4, 2, dtype=torch.int8), "layers.0.proj.ffn_down.comfy_quant": conf("asym_w4a8_int8"),
              "layers.0.proj.qkv.weight": torch.zeros(4, 4, dtype=torch.int8), "layers.0.proj.qkv.comfy_quant": conf("mystery_v9")}
        path = os.path.join(TMP, "quant_formats.safetensors")
        safetensors.torch.save_file(sd, path, metadata={"hades/quantization": json.dumps({"method": "HMS", "version": 1})})
        meta, tensors, start = metadata.read_header(path)
        s = metadata.model_summary(tensors, path, start)
        self.assertEqual(s["quant"], {"W6A8": 1, "W4A8": 1, "unknown format 'mystery_v9'": 1})
        self.assertFalse(s["int8_convrot"])
        self.assertTrue(metadata.quant_text(s, meta).startswith("HMS v1: "))
        sd = {"layers.0.proj.o.weight": torch.zeros(4, 4, dtype=torch.int8), "layers.0.proj.o.comfy_quant": conf("int8_tensorwise", convrot=True)}
        safetensors.torch.save_file(sd, path)
        meta, tensors, start = metadata.read_header(path)
        s = metadata.model_summary(tensors, path, start)
        self.assertEqual((s["quant"], s["int8_convrot"], metadata.quant_text(s, meta)), ({"int8 ConvRot": 1}, True, "int8 ConvRot 1 weights"))
        self.assertEqual(metadata.quant_text({"quant": {}}), "not quantized")

        class Fake:
            def __init__(self, layout, cols, k=512, convrot=False):
                self.layout_cls, self._qdata = layout, torch.zeros(1, cols)
                self._params = type("P", (), {"orig_shape": (1, k), "convrot": convrot})()
        self.assertEqual([loader.quant_kind(Fake("AsymW4A8Int8Layout", c)) for c in (384, 256, 100)], ["W6A8", "W4A8", "W4A8 / W6A8"])
        self.assertEqual(loader.quant_kind(Fake("TensorWiseINT8Layout", 512, convrot=True)), "int8 ConvRot")
        self.assertEqual(loader.quant_kind(Fake("TensorCoreFP8E4M3Layout", 512)), "fp8")

    def test_labels_from_branch_infos_and_saved_sheet(self):
        from PIL import Image
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        multi = f("x", "multi_lora", enabled=True, loras=[{"name": "MOSS\\manara\\style_s1500.safetensors", "strength": 1.0}], turbo=[])
        blockw = f("x", "lora_block_weight", lora="style_s1600.safetensors", strength_model=0.8, weights="")
        tel = json.dumps({"nodes": [common.parse_info_meta(f("x", "ksampler", seed=1001, steps=8, cfg=1.0)),
                                    common.parse_info_meta(f("x", "prompt_enhancer", prompt="A terrace at sunset."))]})
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 64, 48, 3), "tests/compare", True, True,
                                                   image_B=torch.rand(1, 32, 24, 3), image_C=torch.rand(1, 64, 48, 3),
                                                   info_A=multi, info_B=blockw, info_C=tel, label_C="", footer="")
        meta = common.parse_info_meta(out["result"][1])
        # only C carries settings and a prompt: they stay on its label, the footer names nothing A and B may not share (audit 0.8.1 #1)
        self.assertEqual(meta["labels"], ["A: style_s1500", "B: style_s1600 x0.8", "C: seed 1001 · 8 steps · CFG 1"])
        self.assertEqual(meta["label_sources"], ["info", "info", "info"])
        self.assertEqual(meta["footer"], "")
        self.assertTrue(any("scaled" in n for n in meta["notes"]))
        sheet = out["result"][0]
        self.assertEqual(sheet.shape[0], 1)
        self.assertGreater(sheet.shape[2], 3 * 48)
        item = out["ui"]["images"][0]
        with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
            self.assertIn("hades_moss_compare", png.text)
            self.assertEqual(png.size, (sheet.shape[2], sheet.shape[1]))

    def test_batch_sheets_built_one_at_a_time_match_their_files(self):
        """Audit 0.8.1 #9: sheets are now built, saved and copied into the output one at a time; each output sheet must still be
        exactly its saved PNG (the uint8 sheet / 255)."""
        import numpy as np
        from PIL import Image
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(3, 40, 32, 3), "tests/compare_batch", True, False,
                                                   image_B=torch.rand(3, 40, 32, 3), footer="seed 1")
        sheets, items = out["result"][0], out["ui"]["images"]
        self.assertEqual((sheets.shape[0], len(items)), (3, 3))
        for b, item in enumerate(items):
            with Image.open(os.path.join(TMP, item["subfolder"], item["filename"])) as png:
                expected = torch.from_numpy(np.asarray(png.convert("RGB"), dtype=np.float32) / 255.0)
            torch.testing.assert_close(sheets[b], expected, rtol=0, atol=0)

    def test_manual_label_and_preview_only(self):
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        with patch.object(cmp.folder_paths, "get_temp_directory", return_value=TMP):
            out = cmp.HaDeSMossCompareSheet().compare(torch.rand(2, 32, 32, 3), "tests/compare_preview", False, False,
                                                       image_B=torch.rand(1, 32, 32, 3), label_A="base", footer="seed 7")
        meta = common.parse_info_meta(out["result"][1])
        self.assertEqual(meta["labels"], ["A: base", "B"])
        self.assertEqual(meta["files"], [])
        self.assertEqual(out["result"][0].shape[0], 1)
        self.assertTrue(any("batch sizes differ" in n for n in meta["notes"]))
        self.assertEqual(out["ui"]["images"][0]["type"], "temp")


    def test_same_lora_on_two_models_and_settings_per_branch(self):
        """Audit 0.8.0 #6: one LoRA on two checkpoints gave two identical labels; settings that differ go on each label."""
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info

        def branch(model, seed):
            return json.dumps({"nodes": [common.parse_info_meta(f("x", "loader", model_file=model)),
                                         common.parse_info_meta(f("x", "multi_lora", loras=[{"name": "shared.safetensors", "strength": 1.0}])),
                                         common.parse_info_meta(f("x", "ksampler", seed=seed, steps=20, cfg=1.0, sampler="euler", scheduler="simple",
                                                                  width=64, height=64))]})
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/compare_models", False, False,
                                                   image_B=torch.rand(1, 32, 32, 3), info_A=branch("base.safetensors", 11),
                                                   info_B=branch("sft.safetensors", 22), footer="")
        meta = common.parse_info_meta(out["result"][1])
        self.assertEqual(meta["labels"], ["A: shared · base · seed 11", "B: shared · sft · seed 22"])
        self.assertEqual(meta["footer"], "20 steps | CFG 1 | euler / simple | 64x64")
        bad = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/compare_bad", False, False, info_A="HADES_META []")
        self.assertEqual(common.parse_info_meta(bad["result"][1])["labels"], ["A"])

    def test_footer_only_with_what_every_branch_carries(self):
        """Audit 0.8.1 #1: B without info (an image from disk) let A's seed, steps and prompt into the footer of the whole sheet."""
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        info_A = json.dumps({"nodes": [common.parse_info_meta(f("x", "ksampler", seed=123, steps=15, cfg=2.5)),
                                     common.parse_info_meta(f("x", "prompt_enhancer", prompt="A lighthouse."))]})
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/compare_one_info", False, False,
                                                   image_B=torch.rand(1, 32, 32, 3), info_A=info_A, footer="")
        meta = common.parse_info_meta(out["result"][1])
        self.assertEqual(meta["footer"], "")
        self.assertEqual(meta["labels"], ["A: seed 123 · 15 steps · CFG 2.5", "B"])
        # both branches with the same settings and prompt: in the footer once
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/compare_two_info", False, False,
                                                   image_B=torch.rand(1, 32, 32, 3), info_A=info_A, info_B=info_A, footer="")
        self.assertEqual(common.parse_info_meta(out["result"][1])["footer"], "seed 123 | 15 steps | CFG 2.5 | A lighthouse.")

    def test_model_in_footer_only_when_every_branch_names_it(self):
        """0.8.1 acceptance: a branch without a model (a stock loader) left the other branch's model in the footer for the whole sheet."""
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        ks = common.parse_info_meta(f("x", "ksampler", seed=1, steps=15, cfg=2.5, sampler="euler", scheduler="simple", width=64, height=64))
        info_A = json.dumps({"nodes": [ks, common.parse_info_meta(f("x", "loader", model_file="base.safetensors"))]})
        info_B = json.dumps({"nodes": [ks]})
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/compare_partial", False, False,
                                                   image_B=torch.rand(1, 32, 32, 3), info_A=info_A, info_B=info_B, footer="")
        meta = common.parse_info_meta(out["result"][1])
        self.assertEqual(meta["labels"], ["A: base", "B"])
        self.assertEqual(meta["footer"], "seed 1 | 15 steps | CFG 2.5 | euler / simple | 64x64")

    def test_blind_shuffles_numbers_and_keeps_the_key_in_info(self):
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        imgs = {f"image_{s}": torch.full((1, 16, 16, 3), k / 4.0) for k, s in enumerate("BCD", 1)}
        infos = {f"info_{s}": f("x", "lora_block_weight", lora=f"lora_{s}.safetensors", strength_model=1.0, weights="") for s in "ABCD"}
        run = lambda seed: cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 16, 16, 3), "tests/blind", False, False, footer="",
                                                                blind=True, blind_seed=seed, **imgs, **infos)
        out = run(5)
        meta = common.parse_info_meta(out["result"][1])
        key = meta["blind_key"]
        self.assertEqual(sorted(key), ["1", "2", "3", "4"])
        self.assertEqual(sorted(key.values()), [f"{s}: lora_{s}" for s in "ABCD"])
        self.assertNotEqual(list(key.values()), [f"{s}: lora_{s}" for s in "ABCD"])  # seed 5 does not keep the order
        # the panel shown as 1 is the image of the branch the key names, and the same seed gives the same order
        first = "ABCD".index(key["1"][0])
        self.assertAlmostEqual(float(out["result"][0][0, 50, 8, 0]), first / 4.0, places=2)
        self.assertEqual(common.parse_info_meta(run(5)["result"][1])["blind_key"], key)
        self.assertNotIn("blind_key", common.parse_info_meta(cmp.HaDeSMossCompareSheet().compare(
            torch.zeros(1, 16, 16, 3), "tests/blind", False, False, footer="", **imgs, **infos)["result"][1]))

    def test_image_a_sets_the_height_whatever_the_blind_order(self):
        """Audit 0.9.6 F05: with images of different sizes the blind seed changed the sheet's scale (B first set the height)."""
        from PIL import Image
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        sizes = set()
        for seed in range(6):
            sheet = cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 32, 32, 3), "tests/f05", False, False, footer="",
                                                         blind=True, blind_seed=seed, image_B=torch.ones(1, 64, 64, 3))["result"][0]
            sizes.add(tuple(sheet.shape[1:3]))
        plain = cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 32, 32, 3), "tests/f05", False, False, footer="",
                                                    image_B=torch.ones(1, 64, 64, 3))["result"][0]
        self.assertEqual(sizes, {tuple(plain.shape[1:3])})
        thin = cmp.build_sheet([Image.new("RGB", (4, 400)), Image.new("RGB", (1, 4000))], ["A", "B"], "", height=40)
        self.assertGreaterEqual(thin.width, 1)

    def test_a_saved_blind_sheet_tells_nothing_and_the_key_goes_apart(self):
        """Audit 0.9.6 F06: the blind key, the names and the workflow were inside the PNG the reviewer looks at."""
        from PIL import Image
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        imgs = {"image_B": torch.full((1, 16, 16, 3), 0.5)}
        infos = {f"info_{s}": f("x", "lora_block_weight", lora=f"secret_{s}.safetensors", strength_model=1.0, weights="") for s in "AB"}
        graph, extra = {"1": {"class_type": "X", "inputs": {"blind_seed": 3}}}, {"workflow": {"nodes": []}}
        out = cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 16, 16, 3), "tests/blind_saved", True, True, prompt=graph,
                                                   extra_pnginfo=extra, footer="", blind=True, blind_seed=3, **imgs, **infos)
        meta = common.parse_info_meta(out["result"][1])
        png = os.path.join(TMP, meta["files"][0])
        with Image.open(png) as im:
            text = json.dumps(dict(im.text))
        self.assertNotIn("secret_", text)
        self.assertNotIn("blind_key", text)
        self.assertNotIn("workflow", text)
        with open(os.path.join(os.path.dirname(png), meta["key_files"][0]), encoding="utf-8") as kf:
            key = json.load(kf)
        self.assertEqual(sorted(key["blind_key"].values()), ["A: secret_A", "B: secret_B"])
        self.assertIn("extra_pnginfo", key)
        # write_metadata off: no Suite chunk at all on an ordinary sheet
        out = cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 16, 16, 3), "tests/no_meta", True, False, footer="",
                                                   write_metadata=False, **imgs, **infos)
        with Image.open(os.path.join(TMP, common.parse_info_meta(out["result"][1])["files"][0])) as im:
            self.assertNotIn("hades_moss_compare", im.text)


class TestCompareSampler(unittest.TestCase):
    class Model:
        def __init__(self, recipe):
            self.recipe = recipe

        def get_attachment(self, key):
            return self.recipe if key == "hades_moss_recipe" else None

    def run_sampler(self, models, turbo=None, batch=1, **kw):
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        calls = []

        def fake_sample(_self, model, positive, negative, latent, seed, steps, cfg, sampler_name, scheduler, denoise, flow_shift, slg,
                        vae=None, turbo=None, denoise_mode=None, **_):
            calls.append((model, seed, steps, cfg))
            on = turbo is not None and turbo["strength"] != 0 and turbo.get("enabled", True)
            t = dict(turbo=turbo["lora_name"], turbo_strength=turbo["strength"]) if on else {}
            info = f("x", "ksampler", seed=seed, steps=steps, cfg=cfg, sampler=sampler_name, scheduler=scheduler, width=64, height=64,
                     denoise=1.0, flow_shift=5.0, slg="off", **t)
            return ({"samples": None}, torch.full((batch, 16, 16, 3), len(calls) / 8.0), info)

        named = {f"model_{s}": m for s, m in zip("BCD", models[1:])}
        with patch.object(cmp.HaDeSMossKSampler, "sample", fake_sample):
            out = cmp.HaDeSMossCompareSampler().compare(models[0], None, None, None, None, 7, 15, 2.5, "euler", "simple", "tests/csampler",
                                                         False, False, turbo=turbo, **named, **kw)
        return out, calls

    def test_labels_come_from_what_each_model_carries(self):
        loader = lambda name: {"node": "loader", "model": name, "model_file": f"MOSS/{name}", "precision": "bf16", "weight_dtype": "default"}
        lora_on = {"node": "multi_lora", "enabled": True, "loras": [{"name": "MOSS/forge_mega/forge_mega_s5250.safetensors", "strength": 1.0}],
                   "turbo": [], "sources": {"model": loader("mossImage_base_bf16.safetensors")}}
        merge = {"node": "multi_model_merger", "sources": {"model_1": loader("a.safetensors"), "model_2": loader("b.safetensors"),
                                                             "base_model": loader("base.safetensors")}}
        # A: LoRA on; B: Multi-LoRA off (the loader's model passed through); C: a merge; D: a model from outside the Suite
        models = [self.Model(lora_on), self.Model(loader("mossImage_base_bf16.safetensors")), self.Model(merge), self.Model(None)]
        with patch.object(importlib.import_module(f"{PACK}.moss_compare_nodes").folder_paths, "get_temp_directory", return_value=TMP):
            out, calls = self.run_sampler(models, footer="")
        meta = common.parse_info_meta(out["result"][2])
        self.assertEqual([c[1:] for c in calls], [(7, 15, 2.5)] * 4)  # every model sampled with the same seed and settings
        self.assertEqual(meta["labels"], ["A: forge_mega_s5250 · mossImage_base_bf16", "B: mossImage_base_bf16", "C: merge: a + b", "D: unknown model"])
        self.assertTrue(any("model_D carries no HaDeS MOSS recipe" in n for n in meta["notes"]))
        self.assertEqual(tuple(out["result"][1].shape), (4, 16, 16, 3))
        self.assertEqual([m["node"] for m in meta["branches"]["A"]], ["multi_lora", "ksampler", "loader"])

    def test_merge_labels_name_the_method_and_layers(self):
        """Merge Lab (2026-11-26): a Block Merger and a SLERP of the same two models were both 'merge: a + b' in the blind key."""
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        loader = lambda name: {"node": "loader", "model": name, "model_file": f"MOSS/{name}"}
        src = {"model1": loader("sft.safetensors"), "model2": loader("base.safetensors")}
        ratios = [0.0] * 18 + [0.5] * 18 + [0.0] * 6
        block = {"node": "model_block_merger", "layer_ratios": ratios, "part_ratios": {"text_embedder": 0.0, "time_modulation": 0.0, "io": 0.0},
                 "sources": src}
        slerp = {"node": "multi_model_merger", "method": "SLERP", "sources": {"model_1": src["model1"], "model_2": src["model2"]}}
        self.assertEqual(cmp.recipe_chain(block)[1], "merge (blocks 18-35 x0.5): sft + base")
        self.assertEqual(cmp.recipe_chain(slerp)[1], "merge (SLERP): sft + base")
        one = {**block, "layer_ratios": [0.0] * 41 + [1.0], "part_ratios": {"io": 0.3}}
        self.assertEqual(cmp.recipe_chain(one)[1], "merge (blocks 41 x1, io x0.3): sft + base")
        many = {**block, "layer_ratios": [0.1, 0.0, 0.2, 0.0, 0.3, 0.0, 0.4] + [0.0] * 35}
        self.assertEqual(cmp.recipe_chain(many)[1], "merge (blocks custom): sft + base")
        self.assertEqual(cmp.recipe_chain({**block, "layer_ratios": [0.0] * 42})[1], "merge (blocks x0): sft + base")
        # the sheet label keeps the ratio's dot (the name went through a file-name stem and was cut at 'x0')
        label = cmp.auto_label([{"node": "loader", "model_file": cmp.recipe_chain(block)[1]}])
        self.assertEqual(label, "merge (blocks 18-35 x0.5): sft + base")
        self.assertEqual(cmp.auto_label([{"node": "loader", "model_file": "MOSS/mossImage_sft_bf16.safetensors"}]), "mossImage_sft_bf16")

    def test_branches_keep_the_core_loader_files(self):
        """Audit 0.9.6 F02: two models from Load Diffusion Model were named on the sheet but not in the branches Telemetry reads."""
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "sft.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "base.safetensors", "weight_dtype": "default"}},
                 "9": {"class_type": "HaDeSMossCompareSampler", "inputs": {"model_A": ["1", 0], "model_B": ["2", 0]}}}
        with patch.object(importlib.import_module(f"{PACK}.moss_compare_nodes").folder_paths, "get_temp_directory", return_value=TMP):
            out, _ = self.run_sampler([self.Model(None), self.Model(None)], footer="", prompt=graph, unique_id="9")
        meta = common.parse_info_meta(out["result"][2])
        files = {s: [m for m in meta["branches"][s] if m["node"] == "ksampler"][0]["model_files"] for s in "AB"}
        self.assertEqual([f["file"] for f in files["A"]], ["sft.safetensors"])
        self.assertEqual([f["file"] for f in files["B"]], ["base.safetensors"])

    def test_images_output_keeps_every_batch_item(self):
        """Audit 0.8.1: the sheets showed whole batches but `images` gave only the first image of each model."""
        loader = {"node": "loader", "model": "base.safetensors", "model_file": "base.safetensors", "precision": "bf16", "weight_dtype": "default"}
        with patch.object(importlib.import_module(f"{PACK}.moss_compare_nodes").folder_paths, "get_temp_directory", return_value=TMP):
            out, _ = self.run_sampler([self.Model(loader), self.Model(loader)], batch=3, footer="")
        images = out["result"][1]
        self.assertEqual(tuple(images.shape), (6, 16, 16, 3))
        self.assertEqual([round(float(images[i, 0, 0, 0]) * 8) for i in range(6)], [1, 1, 1, 2, 2, 2])  # A's batch first, then B's
        self.assertEqual(out["result"][0].shape[0], 3)  # one sheet per batch index

    def test_turbo_on_and_off_and_one_cable_to_telemetry(self):
        loader = {"node": "loader", "model": "base.safetensors", "model_file": "base.safetensors", "precision": "bf16", "weight_dtype": "default"}
        sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")
        turbo, _ = sampler.HaDeSMossTurbo().pick("MOSS/turbo/T8.safetensors", 0.25, 15, 2.5, "euler", "simple")
        with patch.object(importlib.import_module(f"{PACK}.moss_compare_nodes").folder_paths, "get_temp_directory", return_value=TMP):
            on, _ = self.run_sampler([self.Model(loader), self.Model(loader)], turbo=turbo, footer="")
            off, _ = self.run_sampler([self.Model(loader), self.Model(loader)], turbo=dict(turbo, enabled=False), footer="")
        self.assertEqual(common.parse_info_meta(on["result"][2])["labels"], ["A: base + T8 x0.25", "B: base + T8 x0.25"])
        self.assertEqual(common.parse_info_meta(off["result"][2])["labels"], ["A: base", "B: base"])
        report = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=on["result"][2])["result"]
        findings = json.loads(report[1])["findings"]
        self.assertIn("Compare Sampler", report[0])
        self.assertEqual(sum("strength 0.25" in x["message"] for x in findings), 1)  # two branches, the same note once


class TestTextCheck(unittest.TestCase):
    def setUp(self):
        self.tc = importlib.import_module(f"{PACK}.moss_textcheck_nodes")

    def test_compare_form_and_similarity(self):
        tc = self.tc
        self.assertEqual(tc.norm("  Northern-Lights! "), "northern lights")
        self.assertEqual(tc.similarity("NORTHERN LIGHTS", "northern lights"), 1.0)
        self.assertAlmostEqual(tc.similarity("NORTHERN", "NORTHEN"), 1 - 1 / 8)
        self.assertEqual(tc.verdict(1.0), "exact")
        self.assertEqual(tc.verdict(0.7), "close")
        self.assertEqual(tc.verdict(0.2), "missing")
        self.assertEqual(tc.clean_answer("NONE."), "")
        self.assertEqual(tc.clean_answer('Text: "OPEN"'), "OPEN")

    def test_layout_boxes_are_read_and_failures_masked(self):
        tc = self.tc
        layout = json.dumps({"width": 512, "height": 256, "items": [
            {"label": "text", "caption": "title", "text": "NORTHERN LIGHTS", "bbox": [0, 0, 256, 64]},
            {"label": "text", "caption": "sign", "text": "OPEN", "bbox": [256, 128, 512, 256]},
            {"label": "object", "caption": "a lamp", "bbox": [0, 128, 128, 256]}]})
        seen = []

        def reader(clip, image, question, max_tokens):
            seen.append((question, tuple(image.shape)))
            if question == tc.READ_ALL:
                return "NORTHERN LIGHTS\nOPEN"
            return "NORTHERN LIGHTS" if len(seen) == 1 else "NONE"
        # the image is twice the layout canvas: boxes scale with it
        rows, mask, lines = tc.check(None, torch.rand(1, 512, 1024, 3), layout, "", 64, reader)
        self.assertEqual([r["verdict"] for r in rows], ["exact", "outside its box"])
        self.assertEqual(rows[1]["read_elsewhere"], "OPEN")
        self.assertGreaterEqual(min(seen[0][1][1:3]), 384)  # small crops are upscaled for the reader
        self.assertEqual(float(mask[0, 400, 800]), 1.0)  # the failed OPEN box, in image pixels
        self.assertEqual(float(mask[0, 50, 100]), 0.0)   # the exact title box stays black

    def test_empty_read_never_passes_and_literal_flag(self):
        """Audit 0.8.1 #2: '!!!' against an empty read was exact (both comparison forms empty), so passed was True."""
        tc = self.tc
        self.assertEqual(tc.similarity("!!!", ""), 0.0)
        self.assertEqual(tc.similarity("!!!", "!!!"), 1.0)
        self.assertLess(tc.similarity("!!!", "?"), 1.0)
        self.assertEqual(tc.similarity("HaDeS", ""), 0.0)
        layout = json.dumps({"width": 64, "height": 64, "items": [{"label": "text", "caption": "x", "text": "!!!", "bbox": [0, 0, 64, 32]},
                                                                  {"label": "text", "caption": "y", "text": "12.50", "bbox": [0, 32, 64, 64]}]})
        reads = iter(["NONE", "12 50", "12 50"])
        rows, mask, _ = tc.check(None, torch.rand(1, 64, 64, 3), layout, "", 64, lambda *a: next(reads))
        self.assertEqual(rows[0]["verdict"], "missing")
        self.assertEqual(float(mask[0, 10, 10]), 1.0)
        # the comparison form folds punctuation: exact, flagged as not literal and said so in the report
        self.assertEqual((rows[1]["verdict"], rows[1]["literal"]), ("exact", False))
        node = tc.HaDeSMossTextCheck()
        clip = type("C", (), {"generate": None})()
        check = tc.check
        with patch.object(tc, "check", lambda clip, image, layout, expected, mt: check(clip, image, layout, expected, mt, lambda *a: "12 50")):
            report = node.run(torch.rand(1, 64, 64, 3), clip, expected_text="12.50")["result"][0]
        self.assertIn("case or punctuation differ", report)

    def test_thin_box_upscale_is_bounded(self):
        """Audit 0.8.1: a 1024 x 4 box was upscaled to 98304 x 384 before the reader's 1 MP limit."""
        crop, _ = self.tc.crop_box(torch.rand(1, 64, 1024, 3), (0, 30, 1024, 34), (1024, 64), margin=0.0)
        self.assertLessEqual(max(crop.shape[1:3]), 2048)
        crop, _ = self.tc.crop_box(torch.rand(1, 64, 64, 3), (0, 0, 64, 32), (64, 64), margin=0.0)
        self.assertEqual(min(crop.shape[1:3]), 384)  # small boxes still reach the reader's minimum

    def test_a_typo_in_its_box_is_close_not_outside(self):
        """Measured case: the box and the whole image both read 'Hello Worly'; the box also holding other text."""
        tc = self.tc
        layout = json.dumps({"width": 64, "height": 64, "items": [{"label": "text", "caption": "x", "text": "Hello World", "bbox": [0, 0, 64, 32]}]})
        reader = lambda clip, image, question, max_tokens: "RELI STOR.\nHello Worly" if question == tc.READ_BOX else "Hello Worly"
        rows, mask, _ = tc.check(None, torch.rand(1, 64, 64, 3), layout, "", 64, reader)
        self.assertEqual(rows[0]["verdict"], "close")
        self.assertEqual(rows[0]["read"], "Hello Worly")
        self.assertEqual(float(mask[0, 10, 10]), 1.0)

    def test_text_split_over_three_lines_is_exact(self):
        """Measured case: MOSS painted GOOD / VIBES / ONLY on three lines of a t-shirt."""
        tc = self.tc
        reader = lambda clip, image, question, max_tokens: "GOOD\nVIBES\nONLY\nsize M"
        rows, _, _ = tc.check(None, torch.rand(1, 64, 64, 3), "", "GOOD VIBES ONLY", 64, reader)
        self.assertEqual(rows[0]["verdict"], "exact")

    def test_expected_text_without_layout_and_errors(self):
        tc = self.tc
        reader = lambda clip, image, question, max_tokens: "CAFE LUNA\nOPEN 24H"
        rows, mask, _ = tc.check(None, torch.rand(1, 64, 64, 3), "", "Cafe Luna\nCLOSED", 64, reader)
        self.assertEqual([r["verdict"] for r in rows], ["exact", "missing"])
        self.assertEqual(float(mask.sum()), 0.0)
        # a caption draft with no quoted text: nothing to read, no error, the workflow goes on (user report 2026-11-19)
        rows, mask, lines = tc.check(None, torch.rand(1, 64, 64, 3), json.dumps({"caption": "a cup"}), "", 64, reader)
        self.assertEqual((rows, float(mask.sum()), lines), ([], 0.0, []))
        clip = type("C", (), {"generate": None})()
        out = tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), clip, layout=json.dumps({"caption": "a cup"}))["result"]
        self.assertTrue(out[2])
        self.assertIn("nothing to check", out[0])
        self.assertTrue(common.parse_info_meta(out[3])["nothing_to_check"])
        # a caption draft (detailed / caption mode): its quoted texts are the texts asked for, anywhere in the image
        draft = json.dumps({"caption": 'A bakery whose sign reads "Cafe Luna", a chalkboard with “OPEN 24H” and "!!" in pencil.'})
        self.assertEqual(tc.quoted_texts(draft), ["Cafe Luna", "OPEN 24H"])
        rows, _, _ = tc.check(None, torch.rand(1, 64, 64, 3), draft, "", 64, reader)
        self.assertEqual([(r["text"], r["verdict"]) for r in rows], [("Cafe Luna", "exact"), ("OPEN 24H", "exact")])
        with self.assertRaisesRegex(ValueError, "cannot generate text"):
            tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), object(), expected_text="X")

    def test_a_batch_is_read_image_by_image_and_the_best_passed_on(self):
        """Advanced poster workflow (2026-11-26): only the first image of a batch was checked, so a seed batch could not keep
        the image with the text right. Each image is a constant colour; the reader answers by colour."""
        tc = self.tc
        answers = {1: "NORTH SEE\nHaDeS", 2: "NORTH SEA\nHaDeS", 3: "NORTH SEA\nHaDeS", 4: "NORTH\nHaDe"}
        batch = torch.stack([torch.full((64, 64, 3), k / 10) for k in (1, 2, 3, 4)])
        reader = lambda clip, image, question, max_tokens: answers[round(float(image[0, 0, 0, 0]) * 10)]
        clip = type("C", (), {"generate": None})()
        check = tc.check
        with patch.object(tc, "check", lambda c, image, layout, expected, mt: check(c, image, layout, expected, mt, reader)):
            report, mask, passed, info, best = tc.HaDeSMossTextCheck().run(batch, clip, expected_text="NORTH SEA\nHaDeS")["result"]
        self.assertEqual(tuple(best.shape), (1, 64, 64, 3))
        self.assertAlmostEqual(float(best[0, 0, 0, 0]), 0.2)  # images 2 and 3 tie at 2/2 exact: the first of them
        self.assertTrue(passed)
        meta = common.parse_info_meta(info)
        self.assertEqual(meta["best_image"], 2)
        self.assertEqual([b["exact"] for b in meta["batch"]], [1, 2, 2, 0])
        self.assertIn("image 2: 2/2 exact <- best", report)
        self.assertIn("image 1: 1/2 exact; 'NORTH SEA' close", report)  # which text failed, per image
        # image 4 read "NORTH" and "HaDe": "HaDe" is HaDeS's reading, so NORTH SEA has "NORTH" alone (audit 1.0.5 #3: it was
        # passed as close on "NORTH HaDe", one line read for two texts)
        self.assertEqual(meta["batch"][3]["not_exact"], [{"text": "NORTH SEA", "verdict": "missing"}, {"text": "HaDeS", "verdict": "close"}])
        # with no image exact, the closest reading wins: NORTH SEE (0.89) beats NORTH (0.56)
        answers.update({2: "NORTH\nHaDe", 3: "NONE"})
        with patch.object(tc, "check", lambda c, image, layout, expected, mt: check(c, image, layout, expected, mt, reader)):
            _, _, passed, info, best = tc.HaDeSMossTextCheck().run(batch, clip, expected_text="NORTH SEA\nHaDeS")["result"]
        self.assertFalse(passed)
        self.assertEqual(common.parse_info_meta(info)["best_image"], 1)
        # one image: the same report as before, and that image passed on
        with patch.object(tc, "check", lambda c, image, layout, expected, mt: check(c, image, layout, expected, mt, reader)):
            report, _, _, info, best = tc.HaDeSMossTextCheck().run(batch[1:2], clip, expected_text="NORTH SEA")["result"]
        self.assertNotIn("image 1", report)
        self.assertTrue(torch.equal(best, batch[1:2]))


class TestAuditFixes(unittest.TestCase):
    def test_png_saves_never_overwrite_and_never_leave_partial_files(self):
        """Audit 0.9.6 F03: Image Saver and Compare Sheet chose a counter, then wrote; a second ComfyUI on the same folder could
        take the same name, and an interrupted write left a partial PNG."""
        from PIL import Image
        folder = tempfile.mkdtemp(dir=TMP)
        name = lambda c: f"img_{c:05}_.png"  # noqa: E731
        open(os.path.join(folder, name(1)), "wb").close()  # another writer took counter 1 meanwhile
        f1, c1 = common.save_png(folder, name, 1, Image.new("RGB", (4, 4), "red"))
        f2, c2 = common.save_png(folder, name, 1, Image.new("RGB", (4, 4), "blue"))
        self.assertEqual((f1, c1, f2, c2), (name(2), 2, name(3), 3))
        with Image.open(os.path.join(folder, f1)) as a, Image.open(os.path.join(folder, f2)) as b:
            self.assertEqual((a.getpixel((0, 0)), b.getpixel((0, 0))), ((255, 0, 0), (0, 0, 255)))

        class Broken:
            def save(self, *a, **k):
                raise OSError("disk full")
        with self.assertRaises(OSError):
            common.save_png(folder, name, 1, Broken())
        self.assertEqual(sorted(os.listdir(folder)), [name(1), name(2), name(3)])  # no empty reservation, no .part left

    def test_ties_trim_keeps_exactly_k_with_ties(self):
        """Audit 0.8.0 #10: a magnitude threshold dropped every entry tied at the cut."""
        self.assertEqual(mergers.ties_trim(torch.ones(4), 0.5).tolist(), [1.0, 1.0, 0.0, 0.0])
        t = torch.tensor([3.0, -1.0, 2.0, -5.0])
        self.assertEqual(mergers.ties_trim(t, 0.5).tolist(), [3.0, 0.0, 0.0, -5.0])
        self.assertEqual(mergers.ties_trim(t, 1.0).tolist(), t.tolist())

    def test_write_atomic_keeps_the_old_file_on_failure(self):
        """Audit 0.8.0 #3: a failed save must not leave a partial file nor destroy the previous one."""
        path = os.path.join(TMP, "atomic.safetensors")
        with open(path, "w") as fh:
            fh.write("old")

        def boom(tmp):
            with open(tmp, "w") as fh:
                fh.write("partial")
            raise OSError("disk full")
        with self.assertRaises(OSError):
            common.write_atomic(path, boom)
        self.assertEqual(open(path).read(), "old")
        self.assertEqual([n for n in os.listdir(TMP) if n.startswith("atomic.") and n.endswith(".part")], [])
        # a failed export removes its empty placeholder; a file with content is left alone (audit 0.8.1)
        empty = common.reserve_path(lambda i: os.path.join(TMP, f"failed_{i}.safetensors"))
        with self.assertRaises(RuntimeError):
            with common.reserved(empty):
                raise RuntimeError("compression failed")
        self.assertFalse(os.path.exists(empty))
        with self.assertRaises(RuntimeError):
            with common.reserved(path):
                raise RuntimeError("later failure")
        self.assertEqual(open(path).read(), "old")
        a = common.reserve_path(lambda i: os.path.join(TMP, f"reserved_{i}.bin"))
        b = common.reserve_path(lambda i: os.path.join(TMP, f"reserved_{i}.bin"))
        self.assertNotEqual(a, b)

    def test_two_saves_with_the_same_counter_get_two_files(self):
        """Audit 0.8.1 #3: the counter was read from the folder before the weights were ready, so two exports to the same prefix
        (two ComfyUI instances) could pick the same name and the second replaced the first."""
        model = load_int8(tiny_state_dict(22))
        real = saver.folder_paths.get_save_image_path
        frozen = lambda prefix, out_dir, *a: (*real(prefix, out_dir, *a)[:2], 1, *real(prefix, out_dir, *a)[3:])
        with patch.object(saver.folder_paths, "get_save_image_path", frozen):  # both see counter 1, as two instances would
            a = saver.HaDeSMossModelSaver().save(model, "tests/same_counter", saver.PRECISIONS[1], False)["result"][1]
            b = saver.HaDeSMossModelSaver().save(model, "tests/same_counter", saver.PRECISIONS[1], False)["result"][1]
        self.assertNotEqual(a, b)
        self.assertGreater(os.path.getsize(a), 0)
        self.assertGreater(os.path.getsize(b), 0)

    def test_layout_answer_without_any_box_keeps_a_draft(self):
        """Audit 0.8.0 #8: every item without a box raised before the draft could reach the Layout Editor."""
        draft, notes = enhancer.fit_draft({"summary": {"caption": "A poster."}, "items": [{"label": "text", "caption": "Title", "text": "HELLO"},
                                                                                          {"label": "text", "caption": "Subtitle"}]}, 512, 512)
        self.assertEqual(draft["items"], [])
        self.assertEqual([d["label"] for d in draft["dropped"]], ["text", "object"])  # a text item with no text comes back as object
        with self.assertRaisesRegex(ValueError, "Layout Editor"):
            pipeline.compile_layout(draft)

    def test_an_irregular_layout_answer_still_compiles(self):
        """Audit 0.9.6 F07: a numeric summary caption, an unknown canvas, a meta that is not a list and non-finite or boolean
        coordinates passed the Enhancer and failed in the compiler."""
        answer = {"summary": {"caption": 7, "canvas": "panorama", "meta": "photo", "palette": ["red", 3, ""]},
                  "items": [{"label": "object", "caption": "a boat", "bbox": [10, 20, 200, 300]},
                            {"label": "object", "caption": "the sun", "bbox": [0, 0, float("inf"), 50]},
                            {"label": "object", "caption": "a gull", "bbox": [True, 0, 40, 40]}]}
        draft, notes = enhancer.fit_draft(answer, 512, 512)
        self.assertEqual(draft["summary"], {"caption": "7", "palette": ["red", "3"]})
        self.assertEqual([it["caption"] for it in draft["items"]], ["a boat"])
        self.assertEqual(sorted(d["caption"] for d in draft["dropped"]), ["a gull", "the sun"])
        self.assertTrue(any("canvas" in n for n in notes) and any("meta" in n for n in notes))
        pipeline.compile_layout({k: v for k, v in draft.items() if k != "dropped"})

    def test_multi_lora_row_validation(self):
        """Audit 0.8.0 minor: "on": "false" stayed on, a misspelt group key was silently dropped."""
        self.assertEqual(loras.parse_lora_rows('[{"name": "x", "on": "false"}]')[0]["on"], False)
        with self.assertRaisesRegex(ValueError, "unknown group"):
            loras.parse_lora_rows('[{"name": "x", "groups": {"layers_00_5": 1.0}}]')

    def test_info_meta_must_be_an_object(self):
        self.assertIsNone(common.parse_info_meta("HADES_META []"))
        self.assertIsNone(common.parse_info_meta('HADES_META {"x": 1}'))


class TestDenoiseSchedule(unittest.TestCase):
    def setUp(self):
        from comfy.model_sampling import ModelSamplingDiscreteFlow
        self.ms = ModelSamplingDiscreteFlow()
        self.ms.set_parameters(shift=5.0, multiplier=1000)

    def test_core_start_sigmas_match_comfy_schedule(self):
        # 4 steps, shift 5, simple: int(steps / denoise) steps, the last 4 run
        expected = {0.3: (13, 0.690), 0.5: (8, 0.833), 0.6: (6, 0.909), 0.7: (5, 0.952), 0.8: (5, 0.952), 0.9: (4, 1.0)}
        for d, (n, sigma) in expected.items():
            self.assertEqual(sampler.core_schedule_steps(4, d), n)
            self.assertAlmostEqual(sampler.start_sigma(self.ms, "euler", "simple", 4, d, sampler.DENOISE_CORE), sigma, places=3)

    def test_exact_is_continuous_and_full_at_one(self):
        full = sampler.full_sigmas(self.ms, "euler", "simple", 4)
        torch.testing.assert_close(sampler.exact_sigmas(self.ms, "euler", "simple", 4, 1.0), full, atol=1e-6, rtol=0)
        starts = [float(sampler.exact_sigmas(self.ms, "euler", "simple", 4, d)[0]) for d in (0.6, 0.7, 0.8, 0.89, 0.9)]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(len(set(round(s, 4) for s in starts)), 5)  # 0.7 and 0.8 differ, unlike the core schedule
        self.assertAlmostEqual(starts[3], 0.976, places=3)
        for d in (0.3, 0.7, 0.9):
            s = sampler.exact_sigmas(self.ms, "euler", "simple", 4, d)
            self.assertEqual(len(s), 5)
            self.assertEqual(float(s[-1]), 0.0)
            self.assertTrue(bool((s[:-1] > s[1:]).all()))
            self.assertAlmostEqual(float(s[0]), sampler.start_sigma(self.ms, "euler", "simple", 4, d, sampler.DENOISE_EXACT), places=4)

    def test_ksampler_modes_reach_the_sampler_and_info(self):
        seen = {}

        def fake_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw):
            seen["sigmas"] = kw.get("sigmas")
            return torch.zeros_like(latent_image)

        def fake_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
            seen["denoise"] = denoise
            return ({"samples": torch.zeros(1, 128, 4, 4)},)

        originals = sampler.comfy.sample.sample, sampler.nodes.common_ksampler
        sampler.comfy.sample.sample, sampler.nodes.common_ksampler = fake_sample, fake_ksampler
        try:
            run = lambda mode: common.parse_info_meta(sampler.HaDeSMossKSampler().sample(
                load(tiny_state_dict(12)), None, None, {"samples": torch.zeros(1, 128, 4, 4)}, 3, 4, 1.0, "euler", "simple", 0.7, 0.0, "off",
                denoise_mode=mode)[2])
            exact, core = run(sampler.DENOISE_EXACT), run(sampler.DENOISE_CORE)
        finally:
            sampler.comfy.sample.sample, sampler.nodes.common_ksampler = originals
        self.assertEqual(len(seen["sigmas"]), 5)
        self.assertAlmostEqual(float(seen["sigmas"][0]), exact["start_sigma"], places=4)
        self.assertEqual((exact["denoise_mode"], round(exact["start_sigma"], 3)), ("exact", 0.921))
        self.assertNotIn("schedule_steps", exact)
        self.assertEqual(seen["denoise"], 0.7)
        self.assertEqual((core["denoise_mode"], core["schedule_steps"], round(core["start_sigma"], 3)), ("core", 5, 0.952))

    def test_discard_penultimate_samplers_keep_length(self):
        self.assertEqual(len(sampler.exact_sigmas(self.ms, "dpm_2", "simple", 4, 0.7)), 5)

    def test_exact_start_sigma_is_the_schedule_actually_run(self):
        """Audit 0.8.0 #5: with schedulers starting below sigma max (ddim_uniform) the reported start was the requested point."""
        for sched in ("ddim_uniform", "simple", "beta"):
            s = sampler.exact_sigmas(self.ms, "euler", sched, 4, 0.7)
            self.assertAlmostEqual(sampler.start_sigma(self.ms, "euler", sched, 4, 0.7, sampler.DENOISE_EXACT), float(s[0]), places=5)


class TestTelemetry(unittest.TestCase):
    def test_malformed_branches_and_empty_input_are_reported(self):
        """Audit 0.9.6 F10: branches given as a list raised AttributeError; nothing connected read as 'No findings'."""
        f = common.format_info
        bad_list = f("x", "compare_sampler", labels=[], files=[], footer="", notes=[], branches=[{"node": "ksampler"}])
        bad_branch = f("x", "compare_sampler", labels=[], files=[], footer="", notes=[], branches={"A": "not a list"})
        for info in (bad_list, bad_branch):
            report, data = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=info)["result"][:2]
            self.assertTrue(any("Compare Sampler" in x["message"] for x in json.loads(data)["findings"]), report)
        report, _, summary, _ = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1="no trailer here")["result"]
        self.assertIn("No data checked", report)
        self.assertNotIn("No findings", report)
        self.assertIn("no data checked", summary)

    def test_every_trailer_is_known_to_telemetry(self):
        """The Suite's rule: every node writes a HADES_META trailer and Suite Telemetry names it instead of counting it as foreign."""
        import ast
        import glob
        names = set()
        for path in glob.glob(os.path.join(PACK_DIR, "moss_*.py")):
            for call in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
                if isinstance(call, ast.Call) and getattr(call.func, "id", None) in ("format_info", "format_model_info") and len(call.args) > 1:
                    if isinstance(call.args[1], ast.Constant):  # moss_common's own wrapper passes a variable
                        names.add(call.args[1].value)
        self.assertEqual(names, set(telemetry.NODE_NAMES))  # no unknown trailer, no stale name

    def test_turbo_notes(self):
        f = common.format_info
        base = dict(width=1024, height=1024, steps=4, cfg=1.0, flow_shift=5.0, sampler="euler", scheduler="simple", seed=0, slg="off")
        cases = {"measured": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0), 0),
                 "strength": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=0.5), 1),
                 "denoise": (dict(denoise=0.6, turbo="t.safetensors", turbo_strength=1.0), 1),
                 "steps": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0, steps=6), 1),
                 "8 steps": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0, steps=8), 0),
                 "cfg 1.5": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0, cfg=1.5), 1),
                 "er_sde": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0, sampler="er_sde"), 0),
                 "dpmpp_2m / karras": (dict(denoise=1.0, turbo="t.safetensors", turbo_strength=1.0, sampler="dpmpp_2m", scheduler="karras"), 1),
                 "no turbo, cfg 2.5": (dict(denoise=1.0, steps=25, cfg=2.5), 0),
                 "no turbo, denoise": (dict(denoise=0.6), 0),
                 "no turbo, 25 steps": (dict(denoise=1.0, steps=25), 0)}
        for name, (extra, notes) in cases.items():
            with self.subTest(name):
                data = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=f("x", "ksampler", **{**base, **extra}))["result"][1]
                self.assertEqual(sum("Turbo" in x["message"] for x in json.loads(data)["findings"]), notes)

    def test_findings(self):
        f = common.format_info
        infos = [f("x", "layout", width=1024, height=1024, items=1, multiline=[[2, 832, 192]]),
                 f("x", "latent", width=1360, height=768, batch=1),
                 f("x", "multi_model_merger", method="TIES", models=2, density=0.5, scale=1.0, modified_tensors=1, quantized=["model_2"], rescaled=[]),
                 f("x", "lora_resize", saved_path="p", rank=16, layers=1, energy_kept=0.85),
                 "foreign text"]
        report, data, summary, info = telemetry.HaDeSMossSuiteTelemetry().audit("T", **{f"info_{i + 1}": s for i, s in enumerate(infos)})["result"]
        self.assertEqual(common.parse_info_meta(info)["error"], 1)
        levels = [x["level"] for x in json.loads(data)["findings"]]
        self.assertEqual((levels.count("error"), levels.count("warning"), levels.count("note")), (1, 2, 2))  # resize energy: a note
        self.assertIn("1 input(s) without a HaDeS MOSS trailer ignored", report)

    def test_energy_rules(self):
        f = common.format_info
        audit = lambda info: [(x["level"], x["message"][:14]) for x in json.loads(telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=info)["result"][1])["findings"]]
        self.assertEqual(audit(f("x", "lora_extractor", saved_path="p", rank=32, layers=1, energy_kept=0.906)), [("warning", "LoRA Extractor")])
        self.assertEqual(audit(f("x", "lora_extractor", saved_path="p", rank=64, layers=1, energy_kept=0.959)), [])
        self.assertEqual(audit(f("x", "lora_merger", saved_path="p", rank=2, layers=1, energy_kept=0.56)), [("note", "LoRA Merger: 5")])

    def test_denoise_schedule_rules(self):
        f = common.format_info
        base = dict(width=1024, height=1024, cfg=1.0, flow_shift=5.0, sampler="euler", scheduler="simple", seed=1, slg="off")
        def findings(**extra):
            data = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=f("x", "ksampler", **{**base, **extra}))["result"][1]
            return [(x["level"], x["message"]) for x in json.loads(data)["findings"] if "denoise" in x["message"] and "Turbo" not in x["message"]]
        (level, msg), = findings(steps=4, denoise=0.9, denoise_mode="core", schedule_steps=4, start_sigma=1.0)
        self.assertEqual(level, "warning")
        self.assertIn("pure noise", msg)
        (level, msg), = findings(steps=4, denoise=0.7, denoise_mode="core", schedule_steps=5, start_sigma=0.9524)
        self.assertEqual(level, "note")
        self.assertIn("above 0.67 up to 0.80", msg)
        self.assertEqual(findings(steps=25, denoise=0.5, denoise_mode="core", schedule_steps=50), [])  # a 0.01-wide band: no note
        self.assertEqual(findings(steps=4, denoise=0.7, denoise_mode="exact", start_sigma=0.921), [])
        self.assertEqual(findings(steps=4, denoise=0.7), [])  # infos written before 0.7.3 have no schedule_steps

    def test_clean_pipeline(self):
        f = common.format_info
        infos = [f("x", "latent", width=1024, height=1024, batch=1),
                 f("x", "ksampler", width=1024, height=1024, steps=25, cfg=2.5, flow_shift=5.0, sampler="er_sde", scheduler="simple", seed=1, denoise=1.0, slg="off")]
        self.assertEqual(json.loads(telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=infos[0], info_2=infos[1])["result"][1])["findings"], [])


class FakeClip:
    """Stands in for the moss_image CLIP: records the chat text and answers with a fixed string."""
    def __init__(self, answer):
        self.answer, self.seen = answer, None

    def tokenize(self, text, images=None):
        if text.startswith("<|im_start|>"):  # the chat sent to generate(); later calls encode the conditionings
            self.seen = (text, images)
        return {"text": text}

    def generate(self, tokens, **kwargs):
        self.kwargs = kwargs
        return [0]

    def decode(self, ids):
        return self.answer

    def encode_from_tokens_scheduled(self, tokens):
        return [["cond", tokens["text"]]]


class TestPromptEnhancer(unittest.TestCase):
    def test_count_tags_read_as_adults_in_every_mode(self):
        # Danbooru 1girl / 1boy say nothing about age; "girl" in prose read as a child to MOSS-Image
        for mode in ("caption", "detailed", "layout"):
            for has_image in (False, True):
                text = enhancer.instructions(mode, has_image)
                self.assertIn("1girl", text)
                self.assertIn('"a young woman" or "a young man", never "girl", "boy" or "child", unless the idea itself states an age', text)

    def test_caption_parsing(self):
        self.assertEqual(enhancer.parse_caption('```json\n{"caption": "A red fox in snow."}\n```'), "A red fox in snow.")
        self.assertEqual(enhancer.parse_caption('Caption: "A red fox in snow."'), "A red fox in snow.")
        self.assertEqual(enhancer.parse_caption('<think>\nhmm {"x": 1}\n</think>\n\n{"caption": "A fox."}'), "A fox.")

    def test_detailed_mode_expands_and_caption_keeps_to_the_idea(self):
        detailed, caption = enhancer.instructions("detailed", False), enhancer.instructions("caption", False)
        self.assertIn("120 to 200 words", detailed)
        # a first try turned "anime girl on a rooftop" into an editorial photograph
        self.assertIn("The medium comes first and never changes", detailed)
        self.assertNotIn("Keep a minimalist brief minimalist", detailed)
        self.assertIn("Keep a minimalist brief minimalist", caption)
        self.assertNotIn("120 to 200 words", caption)
        self.assertIn('{"caption": "..."}', detailed)  # same answer format, parsed like caption
        out = enhancer.HaDeSMossPromptEnhancer().enhance(FakeClip('{"caption": "A long detailed fox."}'), "a fox", "detailed", 1024, 1024, 0.7, 0, 256)
        self.assertEqual(out["result"][2], "A long detailed fox.")

    def test_empty_caption_is_an_error(self):
        # an empty caption used to be encoded as the raw JSON answer
        for answer in ('{"caption": ""}', "   "):
            with self.assertRaisesRegex(ValueError, "no caption"):
                enhancer.HaDeSMossPromptEnhancer().enhance(FakeClip(answer), "a fox", "caption", 1024, 1024, 0.7, 0, 256)

    def test_layout_draft_is_fitted_and_compiles(self):
        answer = ('Here is the draft:\n```json\n{"width": 512, "height": 512, "summary": {"caption": "A poster.", "canvas": "single", "id": 3},'
                  '"items": [{"label": "text", "caption": "Bold title.", "text": "HELLO", "bbox": [100.4, -20, 1100, 200.6]},'
                  '{"label": "object", "caption": "No box."},'
                  '{"label": "thing", "caption": "A sun.", "bbox_2d": [300, 300, 200, 400]}]}\n```')
        node = enhancer.HaDeSMossPromptEnhancer()
        clip = FakeClip(answer)
        pos, neg, prompt, draft, w, h, info = node.enhance(clip, "a poster", "layout", 1024, 768, 0.0, 1, 512)["result"]
        d = json.loads(draft)
        self.assertEqual((w, h, d["width"], d["height"]), (1024, 768, 1024, 768))
        self.assertEqual([it["bbox"] for it in d["items"]], [[100, 0, 1024, 201], [200, 300, 300, 400]])
        self.assertEqual([it["label"] for it in d["items"]], ["text", "object"])
        self.assertNotIn("id", d["summary"])
        self.assertEqual(json.loads(prompt)["items"][0]["text"], "HELLO")
        self.assertIn("left out", info)
        # the item without a box is kept for the Layout Editor, and the compiler leaves it out of the model prompt
        self.assertEqual(d["dropped"], [{"label": "object", "caption": "No box.", "reason": "no box in the answer"}])
        self.assertNotIn("No box.", prompt)
        self.assertNotIn("dropped", json.loads(prompt))
        self.assertIn("Canvas: width 1024, height 768.", clip.seen[0])
        self.assertFalse(clip.kwargs["do_sample"])  # temperature 0 is greedy
        self.assertEqual(pos, [["cond", prompt]])
        self.assertEqual(neg, [["cond", enhancer.DEFAULT_NEGATIVE]])

    def test_caption_mode_and_image_tokens(self):
        clip = FakeClip('{"caption": "An old fisherman mending nets at dawn."}')
        image = torch.rand(2, 1500, 1000, 3)
        pos, neg, prompt, draft, *_ = enhancer.HaDeSMossPromptEnhancer().enhance(clip, "", "caption", 1360, 768, 0.7, 5, 256, image=image,
                                                                                 negative="blurry")["result"]
        self.assertEqual(prompt, "An old fisherman mending nets at dawn.")
        # the canvas goes with the caption, so the Layout Compiler's latent matches a linked width / height (0.9.6)
        self.assertEqual(json.loads(draft), {"caption": prompt, "width": 1360, "height": 768})
        text, images = clip.seen
        self.assertEqual(text.count(enhancer.VISION_BLOCK), 1)
        self.assertEqual(len(images), 1)
        self.assertLessEqual(images[0].shape[1] * images[0].shape[2], 1024 * 1024)
        self.assertEqual(images[0].shape[0], 1)
        self.assertEqual(neg, [["cond", "blurry"]])
        self.assertIn("Keep out of the image:\nblurry", text)

    def test_as_written_is_a_plain_prompt_box(self):
        clip = FakeClip("must not be used")
        pos, neg, prompt, draft, w, h, info = enhancer.HaDeSMossPromptEnhancer().enhance(clip, "a red fox", "as written", 1010, 1024, 0.7, 0, 256)["result"]
        self.assertEqual((pos, neg, prompt), ([["cond", "a red fox"]], [["cond", enhancer.DEFAULT_NEGATIVE]], "a red fox"))
        self.assertEqual((w, h), (1008, 1024))
        self.assertFalse(hasattr(clip, "kwargs"))  # nothing generated

    def test_edit_mode_adds_the_reference(self):
        class EditClip(FakeClip):
            def tokenize(self, text, images=None):
                return {"text": text, "images": len(images or [])}

            def encode_from_tokens_scheduled(self, tokens):
                return [[tokens["text"], {"images": tokens["images"]}]]

        class FakeVAE:
            def encode(self, img):
                self.size = tuple(img.shape)
                return torch.zeros(1, 128, img.shape[1] // 16, img.shape[2] // 16)

        image, vae = torch.rand(1, 600, 1200, 3), FakeVAE()  # 2:1
        for fmt, vision in (("Moss-Image-Edit", False), ("ai-toolkit", True)):
            with self.subTest(fmt):
                pos, neg, prompt, draft, w, h, info = enhancer.HaDeSMossPromptEnhancer().enhance(
                    EditClip("unused"), "her hair blonde", "as written", 1024, 1024, 0.7, 0, 256, image=image, edit_format=fmt, vae=vae)["result"]
                self.assertEqual((w, h), (1456, 720))  # about 1 MP at 2:1, 16 px grid
                self.assertEqual(vae.size, (1, 720, 1456, 3))
                for cond in (pos, neg):
                    self.assertEqual(cond[0][1]["reference_latents_method"], enhancer.EDIT_FORMATS[fmt][0])
                    self.assertEqual(tuple(cond[0][1]["reference_latents"][0].shape), (1, 128, 45, 91))
                    self.assertEqual(cond[0][0].startswith("Picture 1:"), vision)
                self.assertEqual(common.parse_info_meta(info)["edit_format"], fmt)
        with self.assertRaisesRegex(ValueError, "needs the image"):
            enhancer.HaDeSMossPromptEnhancer().enhance(EditClip("x"), "x", "as written", 1024, 1024, 0.7, 0, 256, edit_format="ai-toolkit")

    def test_needs_idea_or_image(self):
        with self.assertRaisesRegex(ValueError, "idea"):
            enhancer.HaDeSMossPromptEnhancer().enhance(FakeClip(""), "  ", "caption", 1024, 1024, 0.7, 0, 256)

    def test_detailed_with_no_idea_writes_a_random_prompt(self):
        clip = FakeClip('{"caption": "An invented scene."}')
        out = enhancer.HaDeSMossPromptEnhancer().enhance(clip, "  ", "detailed", 1024, 1024, 0.7, 7, 256)
        self.assertEqual(out["result"][2], "An invented scene.")
        medium, subject, place = enhancer.surprise_brief(7)
        chat_text = clip.seen[0]
        self.assertIn(f"Medium: {medium}", chat_text)
        self.assertIn(f"Place and time: {place}", chat_text)
        self.assertIn("No idea is given", chat_text)
        self.assertEqual(common.parse_info_meta(out["result"][6])["random_brief"], [medium, subject, place])
        # the seed decides the brief, so the same seed gives the same draw and seeds spread over the lists
        self.assertEqual(enhancer.surprise_brief(7), enhancer.surprise_brief(7))
        self.assertGreater(len({enhancer.surprise_brief(s)[0] for s in range(40)}), 12)
        # with an idea, no draw and no surprise instructions
        clip2 = FakeClip('{"caption": "A fox."}')
        enhancer.HaDeSMossPromptEnhancer().enhance(clip2, "a fox", "detailed", 1024, 1024, 0.7, 7, 256)
        self.assertNotIn("No idea is given", clip2.seen[0])

    def test_style_selector(self):
        """2026-12-06: 295 measured style names (296 measured, Wes Anderson films removed: a person); the prompt gets the measured form '<Style>. <prompt>', franchise / brand
        entries read 'In a style inspired by <name>', random is decided by the seed, and the widget is the last input."""
        moss_styles = importlib.import_module(f"{PACK}.moss_styles")
        labels = [label for _, label, _ in moss_styles.STYLES]
        self.assertEqual(len(labels), 295)
        self.assertEqual(len(set(labels)), 295)
        self.assertEqual(enhancer.STYLE_CHOICES[:2], ["off", "random"])
        self.assertEqual(list(enhancer.HaDeSMossPromptEnhancer.INPUT_TYPES()["optional"])[-1], "style")
        node = enhancer.HaDeSMossPromptEnhancer()
        # off and the default leave the prompt alone
        self.assertEqual(node.enhance(FakeClip("x"), "a red fox", "as written", 1024, 1024, 0.7, 0, 256)["result"][2], "a red fox")
        # as written: the measured form
        out = node.enhance(FakeClip("x"), "a red fox", "as written", 1024, 1024, 0.7, 0, 256, style="1950s pin-up illustration")["result"]
        self.assertEqual(out[2], "1950s pin-up illustration. a red fox")
        self.assertEqual(out[0], [["cond", out[2]]])
        meta = common.parse_info_meta(out[6])
        self.assertEqual((meta["style"], meta["style_prompt"], meta["style_random"]), ("1950s pin-up illustration", "1950s pin-up illustration", False))
        # franchise / brand: generic label in the list, always "inspired by" in the prompt
        ghibli = next(label for _, label, ins in moss_styles.STYLES if ins == "Studio Ghibli films")
        out = node.enhance(FakeClip("x"), "a red fox", "as written", 1024, 1024, 0.7, 0, 256, style=ghibli)["result"]
        self.assertEqual(out[2], "In a style inspired by Studio Ghibli films. a red fox")
        self.assertNotIn("Ghibli", ghibli)
        # caption: the model is told the style, and the caption gets the prefix once
        clip = FakeClip('{"caption": "A red fox sits in deep snow."}')
        out = node.enhance(clip, "a fox", "caption", 1024, 1024, 0.7, 0, 256, style="Cel shading")["result"]
        self.assertEqual(out[2], "Cel shading. A red fox sits in deep snow.")
        self.assertIn("Style, chosen by the user: Cel shading.", clip.seen[0])
        # franchise / brand: the model sees only our label, the name is only in the prefix
        clip = FakeClip('{"caption": "A fox in a pastoral painted scene."}')
        out = node.enhance(clip, "a fox", "caption", 1024, 1024, 0.7, 0, 256, style=ghibli)["result"]
        self.assertNotIn("Ghibli", clip.seen[0])
        self.assertIn(f"Style, chosen by the user: {ghibli}.", clip.seen[0])
        self.assertEqual(out[2], "In a style inspired by Studio Ghibli films. A fox in a pastoral painted scene.")
        self.assertEqual(json.loads(out[3])["caption"], out[2])
        clip = FakeClip('{"caption": "Cel shading. A fox."}')
        self.assertEqual(node.enhance(clip, "a fox", "caption", 1024, 1024, 0.7, 0, 256, style="Cel shading")["result"][2], "Cel shading. A fox.")
        # random: the same seed the same style, seeds spread over the list
        picks = [node.enhance(FakeClip("x"), "a fox", "as written", 1024, 1024, 0.7, s, 256, style="random")["result"] for s in (3, 3, 4)]
        self.assertEqual(picks[0][2], picks[1][2])
        self.assertTrue(common.parse_info_meta(picks[0][6])["style_random"])
        self.assertGreater(len({enhancer.pick_style("random", s)[0] for s in range(60)}), 40)
        # surprise (detailed, empty idea): the style takes the drawn medium's place
        clip = FakeClip('{"caption": "An invented scene."}')
        node.enhance(clip, "", "detailed", 1024, 1024, 0.7, 7, 256, style="Cel shading")
        self.assertIn("Medium: Cel shading", clip.seen[0])
        # layout: the summary caption starts with the style
        answer = ('{"width": 512, "height": 512, "summary": {"caption": "A poster.", "canvas": "single"},'
                  '"items": [{"label": "text", "caption": "Bold title.", "text": "HELLO", "bbox": [100, 20, 900, 200]}]}')
        draft = json.loads(node.enhance(FakeClip(answer), "a poster", "layout", 1024, 768, 0.0, 1, 512, style="Cel shading")["result"][3])
        self.assertEqual(draft["summary"]["caption"], "Cel shading. A poster.")
        with self.assertRaisesRegex(ValueError, "not in this version's list"):
            node.enhance(FakeClip("x"), "a fox", "as written", 1024, 1024, 0.7, 0, 256, style="no such style")

    def test_decode_fallback_only_on_stride_errors(self):
        try:
            import comfy_kitchen
            import comfy_kitchen.flash_attention as fa
            comfy_kitchen.flash_attention_decode_gqa, fa._decode_gqa_torch
        except (ImportError, AttributeError):
            self.skipTest("comfy-kitchen without the GQA decode kernel")
        native, torch_impl = comfy_kitchen.flash_attention_decode_gqa, fa._decode_gqa_torch
        calls = []

        def refusing(*a, **k):
            calls.append("native")
            raise RuntimeError("Unsupported Flash Attention tensor strides")
        comfy_kitchen.flash_attention_decode_gqa = refusing
        fa._decode_gqa_torch = lambda q, k, v, l, c: (calls.append("torch") or ("out", "lse"))
        try:
            with enhancer.decode_fallback() as state:
                self.assertEqual(comfy_kitchen.flash_attention_decode_gqa(1, 2, 3, 4), "out")
                self.assertEqual(comfy_kitchen.flash_attention_decode_gqa(1, 2, 3, 4, return_lse=True), ("out", "lse"))
            self.assertTrue(state["fallback"])
            self.assertEqual(calls, ["native", "torch", "torch"])  # after the first refusal the native kernel is not retried
            self.assertIs(comfy_kitchen.flash_attention_decode_gqa, refusing)  # restored on exit
        finally:
            comfy_kitchen.flash_attention_decode_gqa, fa._decode_gqa_torch = native, torch_impl


class TestMetadataReader(unittest.TestCase):
    def test_recipe_dependencies_invalidate_reader(self):
        folder_paths.folder_names_and_paths["diffusion_models"] = ([TMP], {".safetensors"})
        leaf, root = "dependency_leaf.safetensors", "dependency_root.safetensors"
        self.lora_file(os.path.join(TMP, leaf), 2, {})
        self.lora_file(os.path.join(TMP, root), 2, {"hades/source_lora": leaf, "hades/target_rank": "2"})
        reader = metadata.HaDeSMossMetadataReader
        before = reader.IS_CHANGED(root, metadata.NONE)
        self.lora_file(os.path.join(TMP, leaf), 3, {"changed": "yes"})
        self.assertNotEqual(before, reader.IS_CHANGED(root, metadata.NONE))
        self.assertEqual(reader.IS_CHANGED(root, metadata.NONE), reader.IS_CHANGED(root, metadata.NONE))
        model = "dependency_model.safetensors"
        source = {"node": "loader", "model_file": "missing_source.safetensors"}
        merge = common.format_info("merge", "model_block_merger", layer_ratios=[0.5] * LAYERS,
                                   part_ratios=dict.fromkeys(common.PARTS, 0.5), sources={"model1": source, "model2": source})
        safetensors.torch.save_file(tiny_state_dict(23), os.path.join(TMP, model), metadata={"hades/recipe": merge})
        before = reader.IS_CHANGED(metadata.NONE, model)
        safetensors.torch.save_file(tiny_state_dict(24), os.path.join(TMP, "missing_source.safetensors"))
        self.assertNotEqual(before, reader.IS_CHANGED(metadata.NONE, model))
        report, data = reader().read(metadata.NONE, model)["result"]
        operation = json.loads(data)["model"]["recipe"]["parts"][0]
        self.assertEqual(operation["settings"]["layer_ratios"], [0.5] * LAYERS)
        self.assertEqual(operation["parts"][0]["model"], "missing_source.safetensors")
        self.assertIn("model_block_merger", report)

    @staticmethod
    def lora_file(path, rank, meta):
        sd = {}
        for i in (2, 3):
            p = f"diffusion_model.layers.{i}.proj.o"
            sd.update({f"{p}.lora_up.weight": torch.zeros(DIM, rank), f"{p}.lora_down.weight": torch.zeros(rank, DIM), f"{p}.alpha": torch.tensor(float(rank))})
        safetensors.torch.save_file(sd, path, metadata=meta)

    def test_lora_model_and_recipe(self):
        """A resize of a merge whose first source was moved to a subfolder: the recipe is followed to both originals."""
        folder_paths.folder_names_and_paths["diffusion_models"] = ([TMP], {".safetensors"})
        os.makedirs(os.path.join(TMP, "moved"), exist_ok=True)
        self.lora_file(os.path.join(TMP, "moved", "meta_a.safetensors"), 4, {"settings": "8 steps"})
        self.lora_file(os.path.join(TMP, "meta_b.safetensors"), 2, {})
        self.lora_file(os.path.join(TMP, "meta_ab.safetensors"), 6, {"hades/lora_a": "meta_a.safetensors", "hades/lora_b": "meta_b.safetensors",
                                                                     "hades/weights": "0.5,1.0", "hades/rank": "6"})
        self.lora_file(os.path.join(TMP, "meta_r.safetensors"), 3, {"hades/source_lora": "meta_ab.safetensors", "hades/target_rank": "3",
                                                                    "hades/dynamic_energy": "0.0"})
        safetensors.torch.save_file(tiny_state_dict(10), os.path.join(TMP, "meta_model.safetensors"))
        info, js = metadata.HaDeSMossMetadataReader().read("meta_r.safetensors", "meta_model.safetensors")["result"]
        d = json.loads(js)
        lt, mt = d["lora"]["tensors"], d["model"]["tensors"]
        self.assertEqual((lt["rank_max"], lt["layers"], lt["layer_modules"], lt["alphas"]), (3, [2, 3], ["proj.o"], [3.0]))
        self.assertEqual(common.parse_info_meta(info)["recipe"], {os.path.join("moved", "meta_a.safetensors"): 0.5, "meta_b.safetensors": 1.0})
        self.assertEqual((mt["moss_image"], len(mt["layers"]), mt["fused_qkv"], mt["int8_convrot"]), (True, LAYERS, True, False))

    def test_model_recipe_is_saved_and_followed(self):
        """The Model Saver writes its recipe input; the reader follows the Loader's model and the Multi-LoRA's LoRAs named in it."""
        self.test_lora_model_and_recipe()  # the meta_* files
        recipe = "\n".join([common.format_info("HaDeS MOSS Loader | 6 layers", "loader", model_file="meta_model.safetensors"),
                             common.format_info("HaDeS MOSS Multi-LoRA | 1 of 1 on", "multi_lora", enabled=True,
                                                loras=[{"name": "meta_r.safetensors", "strength": 0.5, "groups": {"layers_00_05": 0.0}}], turbo=[])])
        path, info = saver.HaDeSMossModelSaver().save(load(tiny_state_dict(11)), "tests/recipe", "bfloat16", True, recipe=recipe)["result"][1:]
        self.assertTrue(common.parse_info_meta(info)["recipe"])
        name = os.path.relpath(path, TMP)
        text, js = metadata.HaDeSMossMetadataReader().read(metadata.NONE, name)["result"]
        r = json.loads(js)["model"]["recipe"]
        self.assertEqual(r["text"], recipe)
        loader_part, lora_part = r["parts"]
        self.assertEqual((loader_part["model"], "text" in loader_part), ("meta_model.safetensors", False))
        self.assertEqual(metadata.recipe_leaves(lora_part), {os.path.join("moved", "meta_a.safetensors"): 0.25, "meta_b.safetensors": 0.5})
        self.assertIn("model meta_model.safetensors  (no recipe in the file)", text)
        self.assertIn("[groups: layers_00_05 0]", text)
        # a recipe with include_metadata off is not written, and the info says so
        info = saver.HaDeSMossModelSaver().save(load(tiny_state_dict(11)), "tests/nometa", "bfloat16", False, recipe=recipe)["result"][2]
        self.assertIn("recipe NOT saved", info)
        self.assertTrue(common.parse_info_meta(text)["model_recipe"])
        # without a recipe the file says so
        path = saver.HaDeSMossModelSaver().save(load(tiny_state_dict(11)), "tests/norecipe", "bfloat16", True)["result"][1]
        self.assertIn("Recipe: none in the file", metadata.HaDeSMossMetadataReader().read(metadata.NONE, os.path.relpath(path, TMP))["result"][0])

    def test_extractor_writes_model_names(self):
        sd = tiny_state_dict(12)
        base = load(sd)
        sd["layers.1.proj.o.weight"] = (sd["layers.1.proj.o.weight"].float() + 0.01).to(torch.bfloat16)
        path = loras.HaDeSMossLoraExtractor().extract(load(sd), base, 4, "meta_extracted", overwrite_existing=True,
                                                      tuned_name="tuned.safetensors", base_name="base.safetensors")["result"][0]
        text = metadata.HaDeSMossMetadataReader().read(os.path.basename(path), metadata.NONE)["result"][0]
        self.assertIn("extracted from tuned.safetensors - base.safetensors", text)

    def test_errors(self):
        with open(os.path.join(TMP, "not_safetensors.safetensors"), "wb") as f:
            f.write(b"PK\x03\x04 not a safetensors file")
        with self.assertRaisesRegex(ValueError, "not a safetensors file"):
            metadata.HaDeSMossMetadataReader().read("not_safetensors.safetensors", metadata.NONE)
        with self.assertRaisesRegex(ValueError, "pick a LoRA"):
            metadata.HaDeSMossMetadataReader().read(metadata.NONE, metadata.NONE)


class DepthMapTest(unittest.TestCase):
    """MOSS Depth Map on transformers' Depth Anything with a tiny made-up width: a Depth-Anything-V2-*-hf style safetensors file loads
    (every weight must match), the map has the asked size, the model reloads when the file changes (audit 0.9.9 M4), a missing file,
    a .pth and a foreign file give clear errors, and the node reads nothing but safetensors from models/depth_anything."""
    TINY = 32  # DINOv2 width of the made-up architecture

    def setUp(self):
        self.depth = importlib.import_module(f"{PACK}.moss_depth_nodes")
        self.depth._MODELS.clear()
        self.depth.ARCH[self.TINY] = (2, 4, [1, 2, 3, 4], [8, 16, 32, 32], 8, "Tiny")
        self.dir = tempfile.mkdtemp(prefix="hades_depth_")
        self.saved_get = self.depth.folder_paths.get_full_path
        self.depth.folder_paths.get_full_path = lambda folder, name: (
            os.path.join(self.dir, name) if folder == "depth_anything" and os.path.isfile(os.path.join(self.dir, name)) else None)

    def tearDown(self):
        self.depth.ARCH.pop(self.TINY, None)
        self.depth.folder_paths.get_full_path = self.saved_get

    def hf_file(self, seed=0):
        """The tiny model's weights named as the Hugging Face -hf files name them (transformers 4's attention names, whichever
        transformers is installed)."""
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config
        torch.manual_seed(seed)
        cfg = DepthAnythingConfig(backbone_config=Dinov2Config(hidden_size=self.TINY, num_attention_heads=2, num_hidden_layers=4,
                                                               intermediate_size=4 * self.TINY, patch_size=14, image_size=518,
                                                               out_indices=[1, 2, 3, 4], apply_layernorm=True, reshape_hidden_states=False),
                                  reassemble_hidden_size=self.TINY, patch_size=14, neck_hidden_sizes=[8, 16, 32, 32], fusion_hidden_size=8,
                                  head_hidden_size=32, depth_estimation_type="relative")
        sd = {}
        for k, v in DepthAnythingForDepthEstimation(cfg).state_dict().items():
            for old, new in self.depth.V5_ATTENTION:
                k = k.replace(new, old)
            sd[k] = v.detach().clone().contiguous()
        return sd

    def write(self, sd, name="tiny.safetensors"):
        safetensors.torch.save_file(sd, os.path.join(self.dir, name))

    def test_both_transformers_attention_names(self):
        """The -hf files name DINOv2's attention as transformers 4 (attention.attention.query ...); transformers 5 renamed it
        (attention.q_proj ...), which the Ubuntu CI installs: the names follow the installed model's keys."""
        sd = {"backbone.encoder.layer.0.attention.attention.key.weight": torch.ones(1),
              "backbone.encoder.layer.0.attention.output.dense.bias": torch.zeros(1), "head.conv1.weight": torch.zeros(1)}
        self.assertEqual(self.depth.match_names(sd, {"backbone.encoder.layer.0.attention.attention.query.weight"}), sd)
        self.assertEqual(sorted(self.depth.match_names(sd, {"backbone.encoder.layer.0.attention.q_proj.weight"})),
                         ["backbone.encoder.layer.0.attention.k_proj.weight", "backbone.encoder.layer.0.attention.o_proj.bias",
                          "head.conv1.weight"])

    def test_map_size_range_and_reload(self):
        self.write(self.hf_file())
        out, info = self.depth.HaDeSMossDepthMap().make(torch.rand(2, 40, 60, 3), "tiny.safetensors", 64)
        self.assertEqual(tuple(out.shape), (2, 64, 96, 3))  # 64 on the shorter side
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertTrue(torch.equal(out[..., 0], out[..., 2]))
        self.assertTrue(torch.equal(out * 255, torch.round(out * 255)))  # whole 8-bit steps, as the original map
        meta = common.parse_info_meta(info)
        self.assertEqual((meta["node"], meta["ckpt"], meta["images"], meta["attention"]), ("depth_map", "tiny.safetensors", 2, "single scale"))
        model = self.depth._MODELS["tiny.safetensors"][1]
        self.assertEqual(model.backbone.config._attn_implementation, "sdpa")
        self.depth.HaDeSMossDepthMap().make(torch.rand(1, 32, 32, 3), "tiny.safetensors", 64)
        self.assertIs(self.depth._MODELS["tiny.safetensors"][1], model)  # kept between runs
        self.write(self.hf_file(seed=1))  # another file under the same name
        path = os.path.join(self.dir, "tiny.safetensors")
        os.utime(path, ns=(os.stat(path).st_mtime_ns + 10**9,) * 2)
        self.depth.HaDeSMossDepthMap().make(torch.rand(1, 32, 32, 3), "tiny.safetensors", 64)
        self.assertIsNot(self.depth._MODELS["tiny.safetensors"][1], model)
        self.assertEqual(len(self.depth._MODELS), 1)  # the old model is dropped

    def test_files_that_do_not_fit_are_errors(self):
        sd = self.hf_file()
        del sd["backbone.layernorm.weight"]
        self.write(sd)
        with self.assertRaisesRegex(RuntimeError, "does not fit"):
            self.depth.HaDeSMossDepthMap().make(torch.rand(1, 32, 32, 3), "tiny.safetensors", 64)
        self.write({"model.diffusion_model.x": torch.zeros(2)}, "other.safetensors")  # not Depth Anything at all
        with self.assertRaisesRegex(RuntimeError, "not a Depth Anything V2"):
            self.depth.HaDeSMossDepthMap().make(torch.rand(1, 32, 32, 3), "other.safetensors", 64)

    def test_only_safetensors_and_nothing_downloaded(self):
        with self.assertRaisesRegex(RuntimeError, "depth_anything_v2_vitl_hf.safetensors not found"):
            self.depth.HaDeSMossDepthMap().make(torch.zeros(1, 8, 8, 3), "depth_anything_v2_vitl_hf.safetensors", 64)
        open(os.path.join(self.dir, "old.pth"), "wb").close()  # a pickle file is never read, even when it is there
        with self.assertRaisesRegex(RuntimeError, "old.pth not found"):
            self.depth.HaDeSMossDepthMap().make(torch.zeros(1, 8, 8, 3), "old.pth", 64)
        self.assertEqual(self.depth._MODELS, {})

    def test_reads_only_its_own_folder(self):
        """After the 0.9.9 and 1.0.0 Registry flags: the node imports, patches and reads nothing of another node pack, loads no pickle
        and reads no environment variable."""
        src = open(self.depth.__file__, encoding="utf-8").read()
        for banned in ("sys.path", "importlib", "custom_controlnet_aux", "custom_nodes", ".forward =", "torch.load", "pickle", "os.environ"):
            self.assertNotIn(banned, src)
        with patch.object(self.depth.folder_paths, "get_filename_list", lambda folder: []):
            self.assertEqual(self.depth.ckpt_list(), [self.depth.DEFAULT])  # an empty folder still lists the name to download
        with patch.object(self.depth.folder_paths, "get_filename_list", lambda folder: ["a.safetensors", "b.pth"]):
            self.assertEqual(self.depth.ckpt_list(), ["a.safetensors"])

    def test_telemetry_names_it(self):
        self.assertEqual(telemetry.NODE_NAMES["depth_map"], "Depth Map")

class TestAudit099(unittest.TestCase):
    """Regression tests of the 0.9.9 audit's findings (A = high, M = medium, B = low)."""

    @classmethod
    def setUpClass(cls):
        cls.sd = tiny_state_dict(9)
        cls.model = load(cls.sd)

    def test_a1_a_lora_whose_factors_do_not_fit_is_an_error(self):
        g = torch.Generator().manual_seed(1)
        bad = {"diffusion_model.layers.0.proj.o.lora_A.weight": torch.randn(4, DIM + 8, generator=g),  # a key of the model, wrong width
               "diffusion_model.layers.0.proj.o.lora_B.weight": torch.randn(DIM, 4, generator=g)}
        safetensors.torch.save_file(bad, os.path.join(TMP, "bad_shape.safetensors"))
        with self.assertRaisesRegex(ValueError, "do not fit this model"):
            loras.HaDeSMossMultiLora().apply(self.model, True, json.dumps([{"name": "bad_shape.safetensors"}]))
        qkv = {"diffusion_model.layers.1.proj.qkv.lora_A.weight": torch.randn(4, DIM, generator=g),  # fused qkv, 2 x dim instead of 3
               "diffusion_model.layers.1.proj.qkv.lora_B.weight": torch.randn(2 * DIM, 4, generator=g)}
        safetensors.torch.save_file(qkv, os.path.join(TMP, "bad_qkv.safetensors"))
        with self.assertRaisesRegex(ValueError, "proj.qkv"):
            loras.load_lora_patches("bad_qkv.safetensors", self.model)
        # a control adapter widening video_embedder is allowed; any other set / diff of another shape is not
        w = self.sd["video_embedder.weight"]
        state = {"diffusion_model.video_embedder.weight": w, "diffusion_model.layers.0.proj.o.weight": self.sd["layers.0.proj.o.weight"]}
        wide = torch.zeros(w.shape[0], w.shape[1] * 3)
        self.assertEqual(loras.patch_shape_errors({"diffusion_model.video_embedder.weight": ("set", (wide,))}, state), [])
        self.assertEqual(len(loras.patch_shape_errors({"diffusion_model.layers.0.proj.o.weight": ("diff", (torch.zeros(DIM, DIM + 1),))}, state)), 1)
        # 2026-12-02: an HMS v1 linear stores its weight packed (e.g. 9216 x 2304 for a 9216 x 3072 qkv); the check must use the module's
        # in / out features, or every LoRA on an HMS model is refused (the turbo on the Low VRAM example failed with 1.0.0-1.0.1)
        class Q(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(DIM, DIM * 3 // 4), requires_grad=False)
                self.in_features, self.out_features, self.quant_format = DIM, DIM, "hms"
        holder = torch.nn.Module()
        holder.diffusion_model = torch.nn.Module()
        holder.diffusion_model.o = Q()
        packed = {"diffusion_model.o.weight": holder.diffusion_model.o.weight}
        lora = comfy.lora.load_lora({"o.lora_up.weight": torch.randn(DIM, 2), "o.lora_down.weight": torch.randn(2, DIM)},
                                    {"o": "diffusion_model.o.weight"})
        self.assertEqual(loras.patch_shape_errors(lora, packed, holder), [])
        self.assertEqual(len(loras.patch_shape_errors(lora, packed)), 1)  # without the module, the packed shape is all there is
        holder.diffusion_model.o.in_features = DIM + 4
        self.assertEqual(len(loras.patch_shape_errors(lora, packed, holder)), 1)  # a real mismatch is still caught

    def test_a2_contradicting_signatures_get_no_hash_in_either_order(self):
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        path = os.path.join(TMP, "a2_unet.safetensors")
        safetensors.torch.save_file({"x": torch.ones(3)}, path)
        st = os.stat(path)
        now, old = [st.st_size, st.st_mtime_ns], [st.st_size, st.st_mtime_ns - 10**9]
        f = common.format_info
        loader = common.parse_info_meta(f("x", "loader", model="a2_unet", model_file="a2_unet.safetensors", model_sig=old,
                                          vae="v.safetensors", text_encoder="te.safetensors"))
        ks = common.parse_info_meta(f("x", "ksampler", width=64, height=64, steps=8, cfg=1.0, flow_shift=5.0, sampler="euler",
                                      scheduler="simple", seed=1, denoise=1.0, slg="off",
                                      model_files=[{"file": "a2_unet.safetensors", "folder": "diffusion_models", "sig": now}]))
        self.assertEqual(isaver.recorded_sigs([loader, ks]), isaver.recorded_sigs([ks, loader]))
        self.assertEqual(isaver.recorded_sigs([loader, ks])[("diffusion_models", "a2_unet.safetensors")], isaver.CONFLICT)
        with patch.object(isaver.folder_paths, "get_full_path", side_effect=lambda folder, name: path):
            for metas in ([loader, ks], [ks, loader]):
                params, notes = isaver.a1111_parameters(metas, "A cat.", "", True)
                self.assertNotIn("Model hash", params)
            same = dict(loader, model_sig=now)
            self.assertIn("Model hash", isaver.a1111_parameters([same, ks], "A cat.", "", True)[0])

    def test_a2_the_loader_reloads_a_file_replaced_under_the_same_name(self):
        loader = importlib.import_module(f"{PACK}.moss_loader_nodes")
        path = os.path.join(TMP, "a2_loader.safetensors")
        safetensors.torch.save_file({"x": torch.ones(3)}, path)
        with patch.object(folder_paths, "get_full_path", side_effect=lambda folder, name: path):
            first = loader.HaDeSMossLoader.IS_CHANGED("u", "c", "v")
            self.assertEqual(first, loader.HaDeSMossLoader.IS_CHANGED("u", "c", "v"))
            safetensors.torch.save_file({"x": torch.zeros(5)}, path)
            os.utime(path, ns=(os.stat(path).st_mtime_ns + 10**9,) * 2)
            self.assertNotEqual(first, loader.HaDeSMossLoader.IS_CHANGED("u", "c", "v"))

    def test_a4_an_untagged_cache_needs_a_verified_draw(self):
        import random
        sys.path.insert(0, os.path.join(PACK_DIR, "tools"))
        argv = sys.argv
        try:
            pcm = importlib.import_module("moss_pcm_train")
        finally:
            sys.argv = argv
        run = tempfile.mkdtemp(prefix="hades_pcm_data_")
        prompts = ["a cat", "a dog", "a horse", "a fox"]
        with open(os.path.join(run, "prompts.json"), "w", encoding="utf-8") as fh:
            json.dump(prompts, fh)
        drawn = random.Random(0 + 7).sample(prompts, 4)
        torch.save({f"{i}_25_64": torch.full((1, 128, 4, 4), float(prompts.index(p))) for i, p in enumerate(drawn)},
                   os.path.join(run, "reg_pairs.pt"))
        torch.save({p: torch.zeros(1, 2, 8) for p in prompts}, os.path.join(run, "prompts.pt"))
        with self.assertRaisesRegex(SystemExit, "cannot be verified"):  # no report_dmd.json: nothing proves the draw
            pcm.load_data(run, 4, 0, 4, 25, 64)
        with open(os.path.join(run, "report_dmd.json"), "w", encoding="utf-8") as fh:
            json.dump({"args": {"seed": 0, "reg_pairs": 4, "reg_teacher_steps": 25, "size": 64}}, fh)
        data, _, manifest = pcm.load_data(run, 4, 0, 4, 25, 64)
        self.assertEqual([float(x.flatten()[0]) for _, x in data], [float(prompts.index(p)) for p, _ in data])  # each latent its prompt
        self.assertEqual((manifest["tagged"], manifest["untagged_verified"]), (0, 4))
        with self.assertRaisesRegex(SystemExit, "seed 0 \\(asked 1\\)"):  # the audit's case: another selection seed
            pcm.load_data(run, 4, 1, 4, 25, 64)
        torch.save({p: torch.zeros(1, 2, 8) for p in prompts[:3]}, os.path.join(run, "prompts.pt"))
        with self.assertRaisesRegex(SystemExit, "no embedding"):
            pcm.load_data(run, 4, 0, 4, 25, 64)

    def test_m10_a_skipped_step_still_reaches_the_final_save(self):
        """The update loop has no `continue` (a non-finite gradient used to skip the save of the last update) and the report
        counts optimizer steps and skipped steps apart."""
        import ast
        src = open(os.path.join(PACK_DIR, "tools", "moss_pcm_train.py"), encoding="utf-8").read()
        train = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "train")
        loop = next(n for n in train.body if isinstance(n, ast.For) and ast.unparse(n.target) == "update")
        own = [n for n in ast.walk(loop) if isinstance(n, ast.Continue)]
        inner = [c for f in ast.walk(loop) if isinstance(f, (ast.For, ast.While)) and f is not loop for c in ast.walk(f) if isinstance(c, ast.Continue)]
        self.assertEqual(len(own), len(inner))
        self.assertIn('"optimizer_steps": update - skipped', src)
        self.assertIn('"skipped": skipped', src)

    def test_m1_control_without_the_adapter_is_an_error(self):
        width = self.sd["video_embedder.weight"].shape[1]
        self.assertEqual(sampler.embedder_width(self.model), width)
        cond = [[torch.zeros(1, 4, 8), {"concat_latent_image": torch.zeros(1, 256, 4, 4)}]]
        with self.assertRaisesRegex(ValueError, "control adapter"):
            sampler.check_control_adapter(self.model, cond, cond)
        sampler.check_control_adapter(self.model, [[torch.zeros(1, 4, 8), {}]], [])  # no map: nothing to check
        adapted = self.model.clone()
        wide = torch.zeros(self.sd["video_embedder.weight"].shape[0], width + 256)
        adapted.add_patches({sampler.EMBEDDER_KEY: ("set", (wide,))}, 1.0)
        self.assertEqual(sampler.embedder_width(adapted), width + 256)
        sampler.check_control_adapter(adapted, cond, cond)
        off = self.model.clone()
        off.add_patches({sampler.EMBEDDER_KEY: ("set", (wide,))}, 0.0)  # the adapter at strength 0 is not applied
        with self.assertRaises(ValueError):
            sampler.check_control_adapter(off, cond, cond)

    def test_edit_lora_on_the_embedder_with_a_control_adapter(self):
        """2026-12-03 (Anime to Photo): an edit LoRA with a video_embedder LoRA (down 128 wide) next to the control adapter (a 'set' that
        widens the embedder). The core could not reshape the LoRA and dropped it (adapter first) or the 'set' overwrote it (LoRA first);
        and once the cached model kept the widened weight, a second run refused the LoRA. Now the LoRA lands on the latent channels."""
        key = loras.EMBEDDER
        w = self.sd["video_embedder.weight"].float()
        out, native = w.shape
        g = torch.Generator().manual_seed(7)
        down, up = torch.randn(4, native, generator=g), torch.randn(out, 4, generator=g)
        safetensors.torch.save_file({"diffusion_model.video_embedder.lora_A.weight": down, "diffusion_model.video_embedder.lora_B.weight": up},
                                    os.path.join(TMP, "edit_embedder.safetensors"))
        wide = torch.randn(out, native + 256, generator=g)
        expected = wide.clone()
        expected[:, :native] += 0.5 * (up @ down)
        for adapter_first in (True, False):
            m = self.model.clone()
            if adapter_first:
                m.add_patches({key: ("set", (wide,))}, 1.0)
            loras.add_lora_by_group(m, self.model, "edit_embedder.safetensors", 0.5, {})
            if not adapter_first:
                m.add_patches({key: ("set", (wide,))}, 1.0)
                self.assertEqual(loras.fit_widened_embedder(m), 1)
            got = comfy.lora.calculate_weight(m.patches[key], w.clone(), key)
            self.assertTrue(torch.allclose(got, expected, atol=1e-4), adapter_first)
        plain = self.model.clone()  # no adapter: the LoRA stays a LoRA
        loras.add_lora_by_group(plain, self.model, "edit_embedder.safetensors", 0.5, {})
        self.assertEqual(plain.patches[key][0][1].name, "lora")
        # the cached model still holding the widened weight must not make the LoRA look wrong
        stale = {key: torch.zeros(out, native + 256)}
        patches = loras.load_lora_patches("edit_embedder.safetensors", self.model)
        self.assertEqual(loras.patch_shape_errors(patches, stale, self.model.model), [])

    def test_m2_a_few_step_lora_is_checked_only_against_its_own_sampler(self):
        rows = json.dumps([{"name": "turbo8.safetensors", "on": True, "strength": 1.0}, {"name": "off.safetensors", "on": False}])
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "base.safetensors"}},
                 "2": {"class_type": "HaDeSMossMultiLora", "inputs": {"model": ["1", 0], "enabled": True, "loras": rows}},
                 "3": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["2", 0]}},
                 "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "zero.safetensors", "strength_model": 0.0}},
                 "5": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["4", 0]}}}
        self.assertEqual(sampler.model_loras(graph, "3"), ["turbo8.safetensors"])
        self.assertEqual(sampler.model_loras(graph, "5"), [])
        self.assertIsNone(sampler.model_loras(None, "3"))
        f = common.format_info
        ml = f("x", "multi_lora", enabled=True, loras=[{"name": "turbo8.safetensors", "strength": 1.0}],
               turbo=[{"name": "turbo8.safetensors", "steps": 8}])
        ks = lambda steps, carried: f("x", "ksampler", width=64, height=64, steps=steps, cfg=1.0, flow_shift=5.0, sampler="euler",
                                      scheduler="simple", seed=1, denoise=1.0, slg="off", model_loras=carried)
        audit = telemetry.HaDeSMossSuiteTelemetry().audit
        two_stage = json.loads(audit("T", info_1=ml, info_2=ks(8, ["turbo8.safetensors"]), info_3=ks(25, []))["result"][1])
        self.assertFalse([x for x in two_stage["findings"] if "trained for 8 steps" in x["message"]])
        wrong = json.loads(audit("T", info_1=ml, info_2=ks(25, ["turbo8.safetensors"]))["result"][1])
        self.assertTrue([x for x in wrong["findings"] if "trained for 8 steps" in x["message"]])

    def test_m6_a_missing_weight_is_an_error_and_the_rescale_comes_first(self):
        names = [("a", dict(self.sd)), ("b", {k: v for k, v in self.sd.items() if k != "layers.3.proj.o.weight"})]
        with self.assertRaisesRegex(ValueError, "layers.3.proj.o.weight"):
            common.check_compatible(names)
        # fp16-fixed model2 (residual writes x 1/16) where one writer is still equal in raw values: it must be rescaled too
        sd = {k: v.clone() for k, v in self.sd.items()}
        kept = "text_embedder.blocks.1.ffn_down.weight"
        for k in sd:
            if common._RESIDUAL_WRITER_RE.match(k):
                if k == kept:
                    continue
                sd[k] = (sd[k].float() / 16).to(torch.bfloat16)
            elif k.startswith("shared_block_modulation."):
                rows = sd[k].float().clone()
                for c in common._MODULATION_GATES:
                    rows.view(6, -1, *rows.shape[1:])[c] /= 16
                sd[k] = rows.to(torch.bfloat16)
        m, _, _, _, scale = common.apply_block_merge(self.model, load(sd), [1.0] * LAYERS, dict.fromkeys(common.PARTS, 1.0))
        self.assertAlmostEqual(scale, 16.0, places=1)
        torch.testing.assert_close(patched_weight(m, kept), self.sd[kept].float() * 16, rtol=0, atol=2e-2)

    def test_m8_literal_none_and_labels_are_kept(self):
        tc = importlib.import_module(f"{PACK}.moss_textcheck_nodes")
        self.assertEqual(tc.clean_answer("NONE", ["NONE"]), "NONE")
        self.assertEqual(tc.clean_answer("NONE", ["OPEN"]), "")
        self.assertEqual(tc.clean_answer("TEXT: OPEN", ["TEXT: OPEN"]), "TEXT: OPEN")
        self.assertEqual(tc.clean_answer("Text: OPEN", ["OPEN"]), "OPEN")
        self.assertEqual(tc.clean_answer("<think>x</think> \"OPEN!\"", ["OPEN!"]), "OPEN!")
        clip = type("C", (), {"generate": None})()
        check = tc.check
        with patch.object(tc, "check", lambda clip, image, layout, expected, mt: check(clip, image, layout, expected, mt, lambda *a: "12 50")):
            loose = tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), clip, expected_text="12.50")
            strict = tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), clip, expected_text="12.50", strict=True)
        self.assertTrue(loose["result"][2])
        self.assertFalse(strict["result"][2])  # strict: case and punctuation must match too
        self.assertTrue(common.parse_info_meta(strict["result"][3])["strict"])

    def test_m9_nothing_is_hashed_when_nothing_is_written(self):
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        tel = telemetry.HaDeSMossSuiteTelemetry().audit("T", info_1=f("x", "loader", model="m", model_file="m.safetensors",
                                                                 vae="v.safetensors", text_encoder="te.safetensors"),
                                                        info_2=f("x", "multi_lora", enabled=True, turbo=[],
                                                                 loras=[{"name": "style.safetensors", "strength": 1.0}]))["result"][1]
        def boom(*a, **k):
            raise AssertionError("hashed a file for a PNG that gets no metadata")
        with patch.object(isaver, "file_sha256", boom):
            isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/m9_off", False, False, metadata=tel, write_metadata=False)
            with patch.object(isaver.args, "disable_metadata", True):
                isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/m9_disabled", True, False, metadata=tel)

    def test_b1_a_blind_footer_names_only_the_prompt(self):
        from PIL import Image
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        f = common.format_info
        ks = common.parse_info_meta(f("x", "ksampler", seed=1, steps=15, cfg=2.5, sampler="euler", scheduler="simple", width=64, height=64))
        info = json.dumps({"nodes": [ks, common.parse_info_meta(f("x", "loader", model_file="secretbase.safetensors"))]})
        out = cmp.HaDeSMossCompareSheet().compare(torch.rand(1, 32, 32, 3), "tests/b1_blind", True, False, image_B=torch.rand(1, 32, 32, 3),
                                                   info_A=info, info_B=info, footer="", blind=True, blind_seed=1, write_metadata=False)
        meta = common.parse_info_meta(out["result"][1])
        self.assertNotIn("secretbase", meta["footer"])
        self.assertNotIn("15 steps", meta["footer"])
        with Image.open(os.path.join(TMP, meta["files"][0])) as im:
            self.assertNotIn("hades_moss_compare", im.text)

    def test_b3_a_corrupt_tensor_entry_is_an_invalid_file(self):
        import struct
        path = os.path.join(TMP, "b3_corrupt.safetensors")
        header = json.dumps({"w": {"dtype": "F32", "shape": "4"}}).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(header)) + header)
        with self.assertRaisesRegex(ValueError, "invalid safetensors header"):
            metadata._read_header(path)

    def test_b5_a_huge_core_schedule_is_not_rebuilt_for_the_report(self):
        import time
        ms = self.model.get_model_object("model_sampling")
        t0 = time.time()
        self.assertIsNone(sampler.start_sigma(ms, "euler", "simple", 200, 0.001, sampler.DENOISE_CORE))
        self.assertLess(time.time() - t0, 1.0)
        self.assertIsNotNone(sampler.start_sigma(ms, "euler", "simple", 20, 0.5, sampler.DENOISE_CORE))


class TestAudit104(unittest.TestCase):
    """Audit 1.0.4 (2026-12-07): the findings fixed in the Suite's nodes, each with the case the audit reproduced."""

    @classmethod
    def setUpClass(cls):
        cls.sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")
        cls.tc = importlib.import_module(f"{PACK}.moss_textcheck_nodes")
        cls.isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        import comfy.model_sampling as cms

        class FlowSampling(cms.ModelSamplingDiscreteFlow, cms.CONST):
            pass
        cls.ms = FlowSampling()
        cls.ms.set_parameters(shift=5.0)

    def test_a3_every_shipped_example_has_the_widget_count_its_nodes_declare(self):
        """The style list added a widget to the Prompt Enhancer and 29 nodes of 22 examples kept the old count: the package
        check of CI failed. This counts widgets as the CI check does, from each node's INPUT_TYPES, with no server."""
        pack = importlib.import_module(PACK)
        scalar = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
        bad = []
        for path in sorted(glob.glob(os.path.join(PACK_DIR, "examples", "**", "*.json"), recursive=True)):
            for node in json.load(open(path, encoding="utf-8"))["nodes"]:
                cls = pack.NODE_CLASS_MAPPINGS.get(node["type"])
                if cls is None:
                    continue
                n = 0
                spec = cls.INPUT_TYPES()
                for section in ("required", "optional"):
                    for _, s in spec.get(section, {}).items():
                        opts = s[1] if len(s) > 1 else {}
                        if (isinstance(s[0], list) or s[0] in scalar) and not opts.get("forceInput"):
                            n += 1 + bool(opts.get("control_after_generate"))
                if len(node.get("widgets_values") or []) != n:
                    bad.append(f"{os.path.basename(path)} {node['type']} {len(node.get('widgets_values') or [])} != {n}")
        self.assertEqual(bad, [])

    def test_a1_a_wired_lora_strength_is_counted_as_applied(self):
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "PrimitiveFloat", "inputs": {"value": 0.0}},
                 "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "a.safetensors", "strength_model": ["2", 0]}},
                 "4": {"class_type": "HaDeSMossLoraBlockWeight", "inputs": {"model": ["3", 0], "lora_name": "b.safetensors", "strength_model": 0.0}},
                 "5": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["4", 0]}}}
        self.assertEqual(self.sampler.model_loras(graph, "5"), ["a.safetensors"])

    def test_a1_b_a_failing_report_keeps_the_sampled_image(self):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.sampler.report_safely(lambda: 1 / 0, "fallback", "x"), "fallback")

    def test_a2_beta_at_high_step_counts_reports_the_schedule_that_ran(self):
        """beta merges repeated sigmas: 150 steps give a 150-sigma schedule, and the report indexed sigma 151 (IndexError)."""
        sig, ran = self.sampler.run_schedule(self.ms, "euler", "beta", 150, 1.0)
        self.assertEqual(ran, 149)
        self.assertAlmostEqual(sig, float(self.ms.sigma_max), places=4)
        self.assertIsNotNone(self.sampler.start_sigma(self.ms, "euler", "beta", 200, 1.0, self.sampler.DENOISE_CORE))
        self.assertEqual(self.sampler.run_schedule(self.ms, "euler", "simple", 25, 1.0)[1], 25)
        self.assertEqual(self.sampler.run_schedule(self.ms, "euler", "simple", 10, 0.5)[1], 10)

    def test_m1_the_signature_stays_the_one_of_the_loaded_model(self):
        class Base:
            pass

        loaded = type("Patcher", (), {})()
        loaded.model = Base()
        first = self.sampler.anchor_sigs(loaded, [{"file": "m.safetensors", "folder": "diffusion_models", "sig": [1, 1]}])
        self.assertEqual(first[0]["sig"], [1, 1])
        later = self.sampler.anchor_sigs(loaded, [{"file": "m.safetensors", "folder": "diffusion_models", "sig": [2, 2]}])
        self.assertEqual(later[0]["sig"], [1, 1])  # the file was replaced; the cached model is still the first one
        other = type("Patcher", (), {})()
        other.model = Base()
        self.assertEqual(self.sampler.anchor_sigs(other, [{"file": "m.safetensors", "folder": "diffusion_models", "sig": [2, 2]}])[0]["sig"], [2, 2])

    def test_m7_two_files_of_one_name_in_two_folders_are_two_sources(self):
        graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "fixture.safetensors"}},
                 "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "fixture.safetensors", "weight_dtype": "default"}},
                 "3": {"class_type": "HaDeSMossModelBlockMerger", "inputs": {"model1": ["1", 0], "model2": ["2", 0]}},
                 "4": {"class_type": "HaDeSMossKSampler", "inputs": {"model": ["3", 0]}}}
        files = self.sampler.model_files(graph, "4")
        self.assertEqual([(f["folder"], f["file"]) for f in files],
                         [("checkpoints", "fixture.safetensors"), ("diffusion_models", "fixture.safetensors")])

    def run_text_check(self, answers, expected, strict):
        """A two-image batch; each image a constant colour, the reader answering by colour."""
        tc = self.tc
        batch = torch.stack([torch.full((64, 64, 3), k / 10) for k in (1, 2)])
        reader = lambda clip, image, question, max_tokens: answers[round(float(image[0, 0, 0, 0]) * 10)]
        clip = type("C", (), {"generate": None})()
        check = tc.check
        with patch.object(tc, "check", lambda c, image, layout, expected_, mt: check(c, image, layout, expected_, mt, reader)):
            return tc.HaDeSMossTextCheck().run(batch, clip, expected_text=expected, strict=strict)["result"]

    def test_m2_strict_mode_keeps_the_only_literal_image(self):
        report, mask, passed, info, best = self.run_text_check({1: "OPEN", 2: "OPEN!"}, "OPEN!", strict=True)
        self.assertTrue(passed)
        self.assertAlmostEqual(float(best[0, 0, 0, 0]), 0.2)
        report, mask, passed, info, best = self.run_text_check({1: "OPEN", 2: "OPEN"}, "OPEN!", strict=True)
        self.assertFalse(passed)

    def test_m2_strict_mode_marks_a_box_that_differs_in_punctuation(self):
        tc = self.tc
        layout = json.dumps({"width": 64, "height": 64, "items": [{"label": "text", "text": "OPEN!", "bbox": [8, 8, 56, 32]}]})
        clip = type("C", (), {"generate": None})()
        check = tc.check
        with patch.object(tc, "check", lambda c, image, lay, expected, mt: check(c, image, lay, expected, mt, lambda *a: "OPEN")):
            report, mask, passed, info, best = tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), clip, layout=layout, strict=True)["result"]
            self.assertFalse(passed)
            self.assertGreater(float(mask.sum()), 0.0)
            report, mask, passed, info, best = tc.HaDeSMossTextCheck().run(torch.rand(1, 64, 64, 3), clip, layout=layout, strict=False)["result"]
            self.assertTrue(passed)
            self.assertEqual(float(mask.sum()), 0.0)

    def test_b2_a_text_asked_twice_needs_two_readings(self):
        rows, _, _ = self.tc.check(None, torch.rand(1, 64, 64, 3), "", "OPEN\nOPEN", 64, lambda *a: "OPEN")
        self.assertEqual([r["verdict"] for r in rows], ["exact", "missing"])
        rows, _, _ = self.tc.check(None, torch.rand(1, 64, 64, 3), "", "OPEN\nOPEN", 64, lambda *a: "OPEN\nOPEN")
        self.assertEqual([r["verdict"] for r in rows], ["exact", "exact"])

    def test_m3_control_at_zero_leaves_the_conditioning_untouched(self):
        class NoEncode(TestControl.FakeVAE):
            def encode(self, img):
                raise AssertionError("strength 0 encodes no map")
        cond = [[torch.zeros(1, 4, 8), {}]]
        pos, neg, maps, info = control.HaDeSMossControl().apply(cond, cond, NoEncode(), {"samples": torch.zeros(1, 128, 8, 8)}, "off (depth only)",
                                                                 8, 4.0, 0.0, 0.0, 1.0, depth_map=torch.rand(1, 128, 128, 3))
        self.assertIs(pos, cond)
        self.assertNotIn("concat_latent_image", neg[0][1])
        self.assertEqual(tuple(maps.shape), (1, 128, 128, 3))
        self.sampler.check_control_adapter(type("M", (), {"model": None})(), pos, neg)  # no adapter needed: no error

    def test_m4_a_flat_depth_prediction_is_a_finite_map(self):
        depth = importlib.import_module(f"{PACK}.moss_depth_nodes")

        class Flat(torch.nn.Module):
            def forward(self, pixel_values):
                return type("Out", (), {"predicted_depth": torch.zeros(1, pixel_values.shape[2], pixel_values.shape[3])})()

        out = depth.depth_map(Flat(), torch.rand(64, 64, 3), 64, torch.device("cpu"))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(out.min()), float(out.max()))

        class Broken(Flat):
            def forward(self, pixel_values):
                return type("Out", (), {"predicted_depth": torch.full((1, pixel_values.shape[2], pixel_values.shape[3]), float("nan"))})()
        with self.assertRaisesRegex(ValueError, "not numbers"):
            depth.depth_map(Broken(), torch.rand(64, 64, 3), 64, torch.device("cpu"))

    def test_m5_a_lora_replaced_under_the_same_name_is_not_served_from_the_cache(self):
        path = os.path.join(TMP, "m5.safetensors")
        safetensors.torch.save_file({"a": torch.zeros(4)}, path)
        rows = json.dumps([{"name": "m5.safetensors", "strength": 1.0}])
        before = loras.HaDeSMossMultiLora.IS_CHANGED(enabled=True, loras=rows)
        bw_before = loras.HaDeSMossLoraBlockWeight.IS_CHANGED(lora_name="m5.safetensors")
        turbo_before = self.sampler.HaDeSMossTurbo.IS_CHANGED(lora_name="m5.safetensors")
        safetensors.torch.save_file({"a": torch.zeros(8)}, path)
        self.assertNotEqual(loras.HaDeSMossMultiLora.IS_CHANGED(enabled=True, loras=rows), before)
        self.assertNotEqual(loras.HaDeSMossLoraBlockWeight.IS_CHANGED(lora_name="m5.safetensors"), bw_before)
        self.assertNotEqual(self.sampler.HaDeSMossTurbo.IS_CHANGED(lora_name="m5.safetensors"), turbo_before)
        self.assertEqual(loras.HaDeSMossMultiLora.IS_CHANGED(enabled=True, loras="not json"), "not json")

    def test_m6_two_control_adapters_on_one_model_stop_with_the_cause(self):
        mod = torch.nn.Linear(128, 8, bias=False)
        m = type("M", (), {})()
        m.model = type("B", (), {})()
        m.model.diffusion_model = type("D", (), {"video_embedder": mod})()
        wide = torch.zeros(8, 384)
        m.patches = {loras.EMBEDDER: [(1.0, ("set", (wide,)), 1.0, None, None), (1.0, ("set", (wide,)), 1.0, None, None)]}
        with self.assertRaisesRegex(ValueError, "2 control adapters"):
            loras.fit_widened_embedder(m)
        m.patches = {loras.EMBEDDER: [(1.0, ("set", (wide,)), 1.0, None, None)]}
        self.assertEqual(loras.fit_widened_embedder(m), 0)

    def test_b3_a_truncated_file_is_reported_as_truncated(self):
        import struct
        path = os.path.join(TMP, "b3_truncated.safetensors")
        header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(header)) + header)
        with self.assertRaisesRegex(ValueError, "truncated"):
            metadata._read_header(path)
        with open(path, "ab") as fh:
            fh.write(b"\0" * 16)
        self.assertEqual(metadata._read_header(path)[0], {})

    def test_b5_the_settings_line_carries_the_denoise_schedule(self):
        ks = {"node": "ksampler", "steps": 8, "sampler": "euler", "scheduler": "simple", "cfg": 1.0, "seed": 1, "width": 64, "height": 64,
              "flow_shift": 5.0, "denoise": 0.5, "denoise_mode": "exact", "start_sigma": 0.8333}
        text, _ = self.isaver.a1111_parameters([ks], positive="x", with_hashes=False)
        self.assertIn('Denoise schedule: "exact, start sigma 0.8333"', text)
        full = {**ks, "denoise": 1.0, "steps_run": 149, "steps": 150}
        text, _ = self.isaver.a1111_parameters([full], positive="x", with_hashes=False)
        self.assertIn("Steps run: 149", text)



class TestAudit105(unittest.TestCase):
    """Audit 1.0.5 (2026-12-08): the findings fixed in the Suite's nodes, each with the case the audit reproduced."""

    @classmethod
    def setUpClass(cls):
        cls.tc = importlib.import_module(f"{PACK}.moss_textcheck_nodes")

    def check(self, expected, answer):
        rows, _, _ = self.tc.check(None, torch.rand(1, 64, 64, 3), "", expected, 64, lambda *a: answer)
        return rows

    def test_2_the_literal_reading_wins_among_equals(self):
        rows = self.check("OPEN", "OPEN\nOPEN!")
        self.assertEqual((rows[0]["read"], rows[0]["literal"]), ("OPEN", True))
        self.assertTrue(self.tc.row_ok(rows[0], strict=True))
        rows = self.check("OPEN\nOPEN", "OPEN!\nOPEN")  # the second one asked gets the next reading, not "missing"
        self.assertEqual([(r["read"], r["verdict"]) for r in rows], [("OPEN", "exact"), ("OPEN!", "exact")])
        rows = self.check("OPEN\nOPEN", "OPEN")  # audit 1.0.4 B2 still holds
        self.assertEqual([r["verdict"] for r in rows], ["exact", "missing"])

    def test_3_one_reading_does_not_pass_two_texts(self):
        for expected in ("NEW YORK\nYORK", "YORK\nNEW YORK"):
            rows = {r["text"]: r for r in self.check(expected, "NEW\nYORK")}
            self.assertEqual(rows["NEW YORK"]["verdict"], "exact")
            self.assertEqual(rows["YORK"]["verdict"], "missing")
            self.assertIn("no read line is left", rows["YORK"]["note"])
        rows = self.check("NEW YORK\nYORK", "NEW\nYORK\nYORK")
        self.assertEqual([r["verdict"] for r in rows], ["exact", "exact"])

    def test_9_shared_branches_are_walked_once(self):
        sampler = importlib.import_module(f"{PACK}.moss_sampler_nodes")
        graph = {"0": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors", "weight_dtype": "default"}}}
        for i in range(1, 41):  # each merger takes the previous one in both inputs: 2^40 paths through 40 outputs
            graph[str(i)] = {"class_type": "ModelMergeSimple", "inputs": {"model1": [str(i - 1), 0], "model2": [str(i - 1), 0], "ratio": 0.5}}
        graph["k"] = {"class_type": "X", "inputs": {"model": ["40", 0]}}
        t = time.perf_counter()
        self.assertEqual([f["file"] for f in sampler.model_files(graph, "k")], ["m.safetensors"])
        self.assertLess(time.perf_counter() - t, 1.0)

    def test_10_a_header_whose_bytes_do_not_match_its_tensors_is_invalid(self):
        import struct

        def write(name, entries, data):
            path = os.path.join(TMP, name)
            header = json.dumps(entries).encode("utf-8")
            with open(path, "wb") as fh:
                fh.write(struct.pack("<Q", len(header)) + header + data)
            return path
        with self.assertRaisesRegex(ValueError, "does not match its bytes"):  # F32 x 10 declared over 4 bytes
            metadata._read_header(write("a105_short.safetensors", {"w": {"dtype": "F32", "shape": [10], "data_offsets": [0, 4]}}, b"\0" * 4))
        with self.assertRaisesRegex(ValueError, "does not match its bytes"):  # a gap between two tensors
            metadata._read_header(write("a105_gap.safetensors", {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                                                                  "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}, b"\0" * 12))
        ok = write("a105_ok.safetensors", {"a": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
                                            "b": {"dtype": "F32", "shape": [], "data_offsets": [8, 12]}}, b"\0" * 12)
        self.assertEqual(metadata._read_header(ok)[0], {})
        real = os.path.join(TMP, "a105_real.safetensors")
        safetensors.torch.save_file({"x": torch.zeros(3, 5), "y": torch.zeros(2, dtype=torch.bfloat16)}, real)
        self.assertEqual(len(metadata._read_header(real)[1]), 2)

    def test_11_every_test_battery_runs_in_ci(self):
        with open(os.path.join(PACK_DIR, ".github", "workflows", "ci.yml"), encoding="utf-8") as fh:
            ci = fh.read()
        for path in glob.glob(os.path.join(PACK_DIR, "tests", "test_*.*")):
            self.assertIn(f"tests/{os.path.basename(path)}", ci, f"{os.path.basename(path)} is not run by CI")

    def test_15_no_blind_sheet_is_left_without_its_key(self):
        cmp = importlib.import_module(f"{PACK}.moss_compare_nodes")
        infos = {f"info_{s}": common.format_info("x", "lora_block_weight", lora=f"l_{s}.safetensors", strength_model=1.0, weights="")
                 for s in "AB"}
        folder = os.path.join(TMP, "tests")
        before = set(os.listdir(folder)) if os.path.isdir(folder) else set()
        with patch.object(cmp, "_write_text", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                cmp.HaDeSMossCompareSheet().compare(torch.zeros(1, 16, 16, 3), "tests/a105_blind", True, True, footer="", blind=True,
                                                    blind_seed=3, image_B=torch.full((1, 16, 16, 3), 0.5), **infos)
        after = set(os.listdir(folder)) if os.path.isdir(folder) else set()
        self.assertEqual([f for f in after - before if f.startswith("a105_blind")], [])


class TestAudit106(unittest.TestCase):
    """Audit 1.0.6 (2026-12-08): the findings fixed in the Suite's nodes, each with the case the audit reproduced."""

    def test_m1_a_literal_reading_goes_to_the_literal_text(self):
        tc = importlib.import_module(f"{PACK}.moss_textcheck_nodes")
        rows, _, _ = tc.check(None, torch.rand(1, 64, 64, 3), "", "OPEN!\nOPEN", 64, lambda *a: "OPEN")
        by = {r["text"]: r for r in rows}
        self.assertEqual((by["OPEN"]["verdict"], by["OPEN"]["literal"]), ("exact", True))
        self.assertEqual(by["OPEN!"]["verdict"], "missing")

    def test_m2_a1111_names_the_face_pass_after_the_primary_stage_and_an_idle_turbo_is_no_resource(self):
        isaver = importlib.import_module(f"{PACK}.moss_image_saver_nodes")
        f = common.format_info
        ks = f("x", "ksampler", width=64, height=64, steps=8, cfg=1.0, flow_shift=5.0, sampler="euler", scheduler="simple", seed=7,
               denoise=1.0, slg="off")
        fd = f("x", "face_detailer", found=2, redrawn=1, denoise=0.5, steps=8, cfg=1.0, turbo="turbo_fd.safetensors",
               turbo_strength=0.8)
        audit = telemetry.HaDeSMossSuiteTelemetry().audit
        full_json = audit("All", info_1=ks, info_2=fd)["result"][1]
        stage_json = audit("Stage", info_1=ks)["result"][1]
        with patch.object(isaver.folder_paths, "get_full_path", return_value=None):
            params = isaver.HaDeSMossImageSaver().save(torch.rand(1, 8, 8, 3), "tests/a106_fd", False, False, metadata=full_json,
                                                       primary_stage_metadata=stage_json)["result"][0]
        self.assertIn('Face detailer: "denoise 0.5, 8 steps, CFG 1, 1 of 2 faces, turbo turbo_fd x 0.8"', params)
        idle = {"node": "face_detailer", "found": 1, "redrawn": 0, "denoise": 0.0, "turbo": "turbo_fd.safetensors"}
        self.assertEqual(isaver.resources([idle]), [])
        self.assertEqual(isaver.later_face_passes([idle], [idle, dict(idle, denoise=0.2)]), [dict(idle, denoise=0.2)])

    def test_b3_bytes_after_the_last_tensor_are_invalid(self):
        real = os.path.join(TMP, "a106_extra.safetensors")
        safetensors.torch.save_file({"x": torch.zeros(3, 5)}, real)
        with open(real, "ab") as fh:
            fh.write(b"\0" * 5)
        with self.assertRaisesRegex(ValueError, "5 bytes after its last tensor"):
            metadata._read_header(real)


    def test_registry_description_fits(self):
        """2026-12-08: `comfy node publish` of 1.0.6 refused a 1103-character description ("description is too long"); 1.0.5's
        964 passed. Kept under 1000."""
        import tomllib
        with open(os.path.join(PACK_DIR, "pyproject.toml"), "rb") as fh:
            description = tomllib.load(fh)["project"]["description"]
        self.assertLessEqual(len(description), 1000)


if __name__ == "__main__":
    unittest.main(argv=TEST_ARGV, verbosity=2)
