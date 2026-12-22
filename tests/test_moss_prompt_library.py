"""MOSS Prompt Save / MOSS Prompt Library tests (CPU, no model): libraries written to a temporary models/moss_prompts.

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_prompt_library.py
"""
import importlib
import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PACK_DIR))
TEST_ARGV, sys.argv = sys.argv, [sys.argv[0], "--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import folder_paths  # noqa: E402

PACK = os.path.basename(PACK_DIR)
pn = importlib.import_module(f"{PACK}.moss_prompt_nodes")
common = importlib.import_module(f"{PACK}.moss_common")
recipes = importlib.import_module(f"{PACK}.moss_prompt_recipe")
server = importlib.import_module(f"{PACK}.moss_prompt_server")
enh = importlib.import_module(f"{PACK}.moss_enhancer_nodes")
SAMPLE = "HaDeS MOSS sample prompts.txt"


class LibraryFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hades_moss_prompts_")
        self.saved_paths = folder_paths.folder_names_and_paths[pn.FOLDER]
        folder_paths.folder_names_and_paths[pn.FOLDER] = ([self.tmp], self.saved_paths[1])  # never the host ComfyUI's folder
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)

    def tearDown(self):
        folder_paths.folder_names_and_paths[pn.FOLDER] = self.saved_paths
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, prompt, library="my prompts", name="", if_exists="keep both", negative="", prompt_info=None):
        return pn.HaDeSMossPromptSave().save(prompt, library, name, if_exists, negative, prompt_info)["result"]

    def load(self, library="my prompts.json", select="index", index=0, name=""):
        return self.load_all(library, select, index, name)[:5]

    def load_all(self, library="my prompts.json", select="index", index=0, name=""):
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        return pn.HaDeSMossPromptLibrary().load(library, select, index, name)["result"]

    def read(self, library="my prompts.json"):
        with open(os.path.join(self.tmp, library), encoding="utf-8") as f:
            return json.load(f)


class PromptLibraryTests(LibraryFolder):
    def test_save_then_load_by_index_name_random(self):
        self.save("A red fox sitting in fresh snow at dawn", negative="blurry")
        self.save("An old lighthouse on a cliff in a storm", name="lighthouse")
        data = self.read()
        self.assertEqual(data["format"], "hades_moss_prompts")
        self.assertEqual([e["name"] for e in data["prompts"]], ["A red fox sitting in fresh snow at dawn", "lighthouse"])
        prompt, negative, name, count, info = self.load(index=0)
        self.assertEqual((prompt, negative, count), ("A red fox sitting in fresh snow at dawn", "blurry", 2))
        self.assertEqual(self.load(select="name", name="LightHouse")[0], "An old lighthouse on a cliff in a storm")
        self.assertEqual(self.load(index=3)[2], "lighthouse")  # past the end starts again
        self.assertEqual(common.parse_info_meta(info)["node"], "prompt_library")
        a = self.load(select="random", index=7)[2]
        self.assertEqual(a, self.load(select="random", index=7)[2])  # same seed, same entry

    def test_same_prompt_not_added_twice(self):
        self.save("A quiet harbour at night")
        _, info = self.save("A quiet harbour at night  ")
        self.assertEqual(len(self.read()["prompts"]), 1)
        self.assertFalse(common.parse_info_meta(info)["saved"])
        self.save("A quiet harbour at night", negative="text")  # another negative is another entry
        self.assertEqual(len(self.read()["prompts"]), 2)

    def test_names_keep_both_and_replace(self):
        self.save("first", name="hero")
        self.save("second", name="hero")
        self.assertEqual([e["name"] for e in self.read()["prompts"]], ["hero", "hero (2)"])
        self.save("third", name="Hero", if_exists="replace")
        prompts = self.read()["prompts"]
        self.assertEqual([e["prompt"] for e in prompts], ["third", "second"])
        self.assertEqual(prompts[0]["name"], "Hero")

    def test_long_prompt_auto_name_is_short(self):
        self.save("A very long prompt about a mountain village with wooden houses, smoke from chimneys and a river")
        name = self.read()["prompts"][0]["name"]
        self.assertLessEqual(len(name), 48)
        self.assertTrue("A very long prompt".startswith(name[:18]))

    def test_enhancer_info_gives_prompt_style_and_drops_default_negative(self):
        info = common.format_info("x", "prompt_enhancer", mode="caption", style="Pencil drawing", seed=5,
                                  prompt="Pencil drawing. A cat on a chair", negative=enh.DEFAULT_NEGATIVE)
        self.save("", prompt_info=info)
        e = self.read()["prompts"][0]
        self.assertEqual(e["prompt"], "Pencil drawing. A cat on a chair")
        self.assertEqual(e["negative"], "")
        self.assertEqual(e["enhancer"], {"mode": "caption", "style": "Pencil drawing", "seed": 5})

    def test_library_name_is_cleaned_and_kept_in_folder(self):
        self.save("x", library="../../evil/name")
        self.assertEqual(os.listdir(self.tmp), ["evilname.json"])
        with self.assertRaises(ValueError):
            self.save("x", library="///")

    def test_txt_library_one_prompt_per_line(self):
        with open(os.path.join(self.tmp, "list.txt"), "w", encoding="utf-8") as f:
            f.write("# my list\nA castle in fog\n\nA field of sunflowers\n")
        self.assertIn("list.txt", pn.library_names())
        prompt, negative, name, count, _ = self.load("list.txt", index=1)
        self.assertEqual((prompt, negative, name, count), ("A field of sunflowers", "", "A field of sunflowers", 2))
        with open(os.path.join(self.tmp, "twice.txt"), "w", encoding="utf-8") as f:
            f.write("A cat\nA cat\n")
        self.assertEqual(self.load("twice.txt", index=1)[2], "A cat (2)")  # same text twice: names stay unique

    def test_plain_json_list_is_read_and_kept_on_save(self):
        with open(os.path.join(self.tmp, "hand.json"), "w", encoding="utf-8") as f:
            json.dump(["one", {"prompt": "two", "name": "b"}, {"no": "prompt"}], f)
        self.assertEqual(self.load("hand.json", select="name", name="b")[0], "two")
        self.assertEqual(self.load("hand.json")[3], 2)
        self.save("three", library="hand")
        self.assertEqual(len(self.read("hand.json")["prompts"]), 4)  # nothing dropped

    def test_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "no library chosen"):
            pn.HaDeSMossPromptLibrary().load(pn.NO_LIBRARY, "index", 0, "")
        with open(os.path.join(self.tmp, "bad.json"), "w", encoding="utf-8") as f:
            f.write("{broken")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            self.load("bad.json")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            self.save("x", library="bad")
        self.save("x")
        with self.assertRaisesRegex(ValueError, "no entry named"):
            self.load(select="name", name="nope")
        with self.assertRaisesRegex(ValueError, "nothing to save"):
            self.save("   ")

    def test_is_changed_follows_the_file(self):
        self.save("x")
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        a = pn.HaDeSMossPromptLibrary.IS_CHANGED(library="my prompts.json")
        self.save("y")
        self.assertNotEqual(a, pn.HaDeSMossPromptLibrary.IS_CHANGED(library="my prompts.json"))

    def test_folder_deleted_while_running(self):
        """A library folder deleted after ComfyUI listed it: its cached list raised FileNotFoundError and the node vanished from
        object_info (found while measuring the fifteenth video)."""
        gone = tempfile.mkdtemp(prefix="hades_moss_prompts_gone_")  # first in the list, as models/moss_prompts is
        with open(os.path.join(self.tmp, "my prompts.json"), "w", encoding="utf-8") as f:
            json.dump(["x"], f)
        folder_paths.folder_names_and_paths[pn.FOLDER] = ([gone, self.tmp], self.saved_paths[1])
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        self.assertIn("my prompts.json", pn.library_names())  # cached now, with both folders
        sub = gone
        os.rmdir(sub)
        self.assertIn("my prompts.json", pn.library_names())
        self.assertIn("library", pn.HaDeSMossPromptLibrary.INPUT_TYPES()["required"])

    def test_empty_folder_shows_a_hint(self):
        self.assertEqual(pn.library_names(), [pn.NO_LIBRARY])

    def test_sample_library_listed_read_only_and_never_written(self):
        folder_paths.folder_names_and_paths[pn.FOLDER] = ([self.tmp, pn.SAMPLE_DIR], self.saved_paths[1])
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        self.assertIn(SAMPLE, pn.library_names())
        prompt, _, name, count, _ = self.load(SAMPLE)
        self.assertTrue(prompt.startswith("Photograph of an old fisherman"))
        self.assertEqual(count, 5)
        self.save("x", library="HaDeS MOSS sample prompts")  # a .json in the user's folder, the sample untouched
        self.assertEqual(sorted(os.listdir(self.tmp)), ["HaDeS MOSS sample prompts.json"])
        folder_paths.folder_names_and_paths[pn.FOLDER] = ([pn.SAMPLE_DIR], self.saved_paths[1])
        self.assertNotEqual(os.path.normcase(pn.save_folder()), os.path.normcase(pn.SAMPLE_DIR))

    def test_registered_folders(self):
        paths = [os.path.normcase(os.path.abspath(x)) for x in self.saved_paths[0]]
        self.assertEqual(paths[0], os.path.normcase(os.path.join(folder_paths.models_dir, "moss_prompts")))
        self.assertIn(os.path.normcase(pn.SAMPLE_DIR), paths)

    # ---- recipes ----
    SEED = 0xFFFFFFFFFFFFFFFD  # past what a JavaScript number holds

    def pipeline(self, seed=SEED, **sampler):
        """(info, graph) of Loader + Enhancer + Latent + Multi-LoRA + KSampler, recorded as a run records them, and the save node "s"."""
        graph = {"l": {"class_type": "L", "inputs": {}}, "e": {"class_type": "E", "inputs": {"clip": ["l", 1]}},
                 "a": {"class_type": "A", "inputs": {}}, "m": {"class_type": "M", "inputs": {"model": ["l", 0]}},
                 "k": {"class_type": "K", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent_image": ["a", 0], "seed": seed, **sampler}},
                 "s": {"class_type": "S", "inputs": {"recipe_info": ["k", 2]}}}
        infos = {
            "l": common.format_info("x", "loader", model_file="no such model.safetensors", text_encoder="te.safetensors", vae="v.safetensors"),
            "e": common.format_info("x", "prompt_enhancer", mode="caption", seed=3, prompt="A heron at dusk", negative=enh.DEFAULT_NEGATIVE),
            "a": common.format_info("x", "latent", width=832, height=1216, batch=1, seed=0),
            "m": common.format_info("x", "multi_lora", loras=[{"name": "sub/no such lora.safetensors", "strength": 0.6, "groups": {"layers_00_05": 0.0}}]),
            "k": common.format_info("x", "ksampler", **{"width": 832, "height": 1216, "steps": 8, "cfg": 3.5, "flow_shift": 9.0, "sampler": "euler",
                                                        "scheduler": "beta", "seed": seed, "denoise": 1.0, "slg": "off", **sampler})}
        for k, v in infos.items():
            common.record_info(graph, k, v)
        return infos["k"], graph

    def save_recipe(self, library="my prompts", name="", if_exists="keep both", **kw):
        info, graph = self.pipeline(**kw)
        return pn.HaDeSMossPromptSave().save("", library, name, if_exists, recipe_info=info, graph=graph, unique_id="s")["result"]

    def test_recipe_saved_from_the_sampler_and_given_back(self):
        self.save_recipe()
        e = self.read()["prompts"][0]
        self.assertEqual((e["prompt"], e["negative"]), ("A heron at dusk", enh.DEFAULT_NEGATIVE))  # one cable: the prompt comes along
        self.assertEqual(e["recipe"]["files"], [{"type": "model", "file": "no such model.safetensors"},
                                                {"type": "lora", "file": "sub/no such lora.safetensors", "strength": 0.6, "groups": {"layers_00_05": 0.0}}])
        self.assertNotIn("notes", e["recipe"])
        out = self.load_all()
        self.assertEqual(out[5:], (self.SEED, 832, 1216, 8, 3.5, "euler", "beta", 1.0, 9.0))
        self.assertIn("no such lora x 0.6", out[4])
        self.assertEqual(len(out), len(pn.HaDeSMossPromptLibrary.RETURN_TYPES))
        self.assertEqual(len(out), len(pn.HaDeSMossPromptLibrary.OUTPUT_TOOLTIPS))

    def test_another_seed_is_another_entry_and_the_same_recipe_is_not(self):
        self.save_recipe(seed=1)
        self.save_recipe(seed=1)
        self.save_recipe(seed=2)
        self.assertEqual([e["recipe"]["seed"] for e in self.read()["prompts"]], [1, 2])

    def test_recipe_notes_say_what_it_does_not_hold(self):
        self.save_recipe(denoise=0.5)
        self.assertIn("another image", " ".join(self.read()["prompts"][0]["recipe"]["notes"]))

    def test_recipe_info_without_a_sampler_keeps_the_prompt_and_says_so(self):
        _, info = pn.HaDeSMossPromptSave().save("a", "my prompts", "", "keep both", recipe_info=common.format_info("x", "latent", width=1, height=1))["result"]
        self.assertIn("no recipe kept", info)
        self.assertNotIn("recipe", self.read()["prompts"][0])

    def test_entry_without_recipe_or_with_a_bad_one_gives_the_defaults(self):
        self.save("plain")
        self.assertEqual(self.load_all()[5:], (0, 1024, 1024, 25, 2.5, "er_sde", "simple", 1.0, 0.0))
        with open(os.path.join(self.tmp, "hand.json"), "w", encoding="utf-8") as f:
            json.dump([{"prompt": "x", "recipe": {"seed": "abc", "steps": -4, "cfg": 7, "sampler_name": "nope"}}], f)
        out = self.load_all("hand.json")
        self.assertEqual(out[5:], (0, 1024, 1024, 25, 7.0, "er_sde", "simple", 1.0, 0.0))
        for word in ("seed", "steps", "nope"):
            self.assertIn(word, out[4])

    # ---- the editor's route ----
    def refused(self, body, reason):
        with self.assertRaises(server.Refused) as cm:
            server.write_back(body)
        self.assertEqual(cm.exception.reason, reason)
        return str(cm.exception)

    def test_editor_round_trip_changes_nothing_it_does_not_edit(self):
        self.save_recipe()
        self.save("two", name="second")
        before = self.read()
        before["mine"] = "kept"
        before["prompts"][0]["enhancer"]["seed"] = self.SEED
        before["prompts"].append({"note": "no prompt"})
        with open(os.path.join(self.tmp, "my prompts.json"), "w", encoding="utf-8") as f:
            json.dump(before, f)
        sent = json.loads(json.dumps(server.read_library("my prompts.json")))
        self.assertEqual(sent["entries"][0]["recipe"]["seed"], str(self.SEED))
        server.write_back(sent)
        self.assertEqual(self.read(), before)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "my prompts.json.bak")))
        self.assertNotIn("my prompts.json.bak", pn.library_names())

    def test_editor_edits_reorders_and_checks(self):
        self.save("one", name="a")
        self.save("two", name="b")
        d = server.read_library("my prompts.json")
        d["entries"].reverse()
        d["entries"][0]["recipe"] = {"seed": "12", "steps": "8", "cfg": "3.5", "width": ""}
        d["entries"][0]["negative"] = "blur"
        server.write_back(d)
        e = self.read()["prompts"][0]
        self.assertEqual((e["name"], e["negative"], e["recipe"]), ("b", "blur", {"seed": 12, "steps": 8, "cfg": 3.5}))
        d = server.read_library("my prompts.json")
        for field, value in (("seed", "1.5"), ("steps", "many"), ("cfg", "nan"), ("denoise", 2)):
            d["entries"][0]["recipe"] = {field: value}
            self.assertIn(field, self.refused(d, "error"))
        d["entries"][0].update(recipe=None, prompt=" ")
        self.assertIn("no prompt", self.refused(d, "error"))
        self.assertEqual(self.read()["prompts"][0], e)  # nothing written by the refused ones

    def test_editor_does_not_write_over_a_newer_file(self):
        self.save("one")
        d = server.read_library("my prompts.json")
        self.save("two")
        self.refused(d, "changed")
        self.assertEqual(len(self.read()["prompts"]), 2)
        server.write_back({**d, "force": True})
        self.assertEqual(len(self.read()["prompts"]), 1)

    def test_editor_saves_txt_and_sample_as_a_new_json(self):
        folder_paths.folder_names_and_paths[pn.FOLDER] = ([self.tmp, pn.SAMPLE_DIR], self.saved_paths[1])
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        with open(os.path.join(pn.SAMPLE_DIR, SAMPLE), "rb") as f:
            sample = f.read()
        d = server.read_library(SAMPLE)
        self.assertFalse(d["editable"])
        self.refused({**d, "save_as": "//"}, "name")
        self.assertEqual(server.write_back({**d, "save_as": "../mine"})["library"], "mine.json")
        self.assertEqual(os.listdir(self.tmp), ["mine.json"])
        self.refused({**d, "save_as": "mine"}, "name")  # never over another library
        with open(os.path.join(pn.SAMPLE_DIR, SAMPLE), "rb") as f:
            self.assertEqual(f.read(), sample)

    def test_editor_only_reaches_listed_libraries(self):
        outside = os.path.join(os.path.dirname(self.tmp), "hades_outside.json")
        with open(outside, "w", encoding="utf-8") as f:
            json.dump(["x"], f)
        try:
            for name in ("../hades_outside.json", outside, "", None, "config.yaml", "a\0.json"):
                with self.assertRaises(server.Refused):
                    server.read_library(name)
                self.refused({"library": name, "entries": [{"name": "n", "prompt": "p"}], "force": True}, "missing")
            with open(outside, encoding="utf-8") as f:
                self.assertEqual(json.load(f), ["x"])
        finally:
            os.remove(outside)

    def test_route_answers(self):
        self.save("one")

        class Request:
            def __init__(self, kind, body=None):
                self.content_type, self.query, self.body = kind, {"library": "my prompts.json", "names": "1"}, body

            async def json(self, loads=json.loads):
                return loads(self.body)
        got = asyncio.run(server.get_prompts(Request("")))
        self.assertEqual(json.loads(got.text)["names"], ["one"])
        self.assertEqual(asyncio.run(server.post_prompts(Request("text/plain", "{}"))).status, 415)
        self.assertEqual(asyncio.run(server.post_prompts(Request("application/json", "{"))).status, 400)
        self.assertEqual(asyncio.run(server.post_prompts(Request("application/json", "{}"))).status, 400)



class AuditA3f2d25(LibraryFolder):
    """The outside audit of a3f2d25 (2026-12-22)."""
    ENTRY = {"name": "a", "prompt": "p", "negative": "", "recipe": None, "rest": "{}"}

    def put(self, name, raw):
        with open(os.path.join(self.tmp, name), "wb") as f:
            f.write(raw)

    def post(self, name, entry, **more):
        body = {"library": name, "stamp": server.stamp(os.path.join(self.tmp, name)), "entries": [entry], **more}
        r = asyncio.run(server.answer(lambda: server.write_back(body)))
        return r.status, json.loads(r.text)

    def get(self, name):
        r = asyncio.run(server.answer(lambda: server.read_library(name)))
        return r.status, json.loads(r.text, parse_constant=self.fail)  # as a browser: NaN is not JSON

    def test_not_a_number_never_reaches_the_file_or_the_browser(self):
        self.put("a.json", b'{"prompts": [{"name": "a", "prompt": "p", "w": 1e999, "recipe": {"cfg": NaN, "seed": 3}}]}')
        status, data = self.get("a.json")
        self.assertEqual((status, data["entries"][0]["recipe"]), (200, {"cfg": None, "seed": "3"}))
        self.assertEqual(json.loads(data["entries"][0]["rest"]), {"w": None})
        before = self.read("a.json")["prompts"][0]["name"]
        status, data = self.post("a.json", {**self.ENTRY, "recipe": {"extra": float("nan")}})
        self.assertEqual((status, before), (400, "a"))
        self.assertIn("nothing was written", data["error"])
        self.assertEqual(self.post("a.json", {**self.ENTRY, "rest": '{"x": NaN}'})[0], 200)
        self.assertIsNone(self.read("a.json")["prompts"][0]["x"])
        self.assertFalse([f for f in os.listdir(self.tmp) if f.endswith(".part")])

    def test_wrong_shapes_are_refused_by_name(self):
        self.put("a.json", b'{"prompts": ["p"]}')
        for wrong in ({"rest": 123}, {"rest": {"a": 1}}, {"recipe": "x"}, {"recipe": {"files": 5}}, {"recipe": {"notes": "abc"}}):
            self.assertEqual(self.post("a.json", {**self.ENTRY, **wrong})[0], 400, wrong)
        for bad in (123, "abc"):  # written by hand: read, not a crash
            self.assertIn("seed 1", recipes.recipe_text({"seed": 1, "files": bad, "notes": bad}))
            self.assertTrue(pn.same_recipe({"files": bad}, {"files": bad}))
        self.assertIsNone(recipes.check_recipe({"sampler_name": "   "}))

    def test_a_file_that_is_not_utf8_is_named(self):
        self.put("u.json", b'{"prompts": [{"prompt": "\xff\xfe"}]}')
        for status, data in (self.get("u.json"), self.post("u.json", self.ENTRY)):
            self.assertEqual(status, 400)
            self.assertIn("u.json is not UTF-8", data["error"])
        with self.assertRaisesRegex(ValueError, "not UTF-8"):
            self.save("a fox", library="u")

    def test_errors_do_not_show_the_folder(self):
        self.put("a.json", b'{"prompts": ["p"]}')
        with unittest.mock.patch.object(server, "read_entries", side_effect=PermissionError(13, "Permission denied", self.tmp)):
            status, data = self.get("a.json")
        self.assertEqual(status, 500)
        self.assertNotIn(os.path.basename(self.tmp), data["error"])
        with unittest.mock.patch.object(server, "stamp", side_effect=FileNotFoundError(2, "gone", self.tmp)):
            self.assertEqual(self.get("a.json")[0], 404)

    def test_a_copy_cannot_hide_the_sample(self):
        with self.assertRaisesRegex(ValueError, "own sample"):
            self.save("a fox", library="HaDeS MOSS sample recipes")
        self.put("list.txt", b"a fox\n")
        status, data = self.post("list.txt", self.ENTRY, save_as="HaDeS MOSS sample recipes")
        self.assertEqual((status, data["reason"]), (409, "name"))
        self.assertEqual(self.post("list.txt", self.ENTRY, save_as="my HaDeS MOSS sample recipes")[0], 200)

    def test_another_text_encoder_is_another_recipe(self):
        self.assertFalse(pn.same_recipe({"seed": 1, "text_encoder": "a"}, {"seed": 1, "text_encoder": "b"}))

if __name__ == "__main__":
    unittest.main(argv=TEST_ARGV)
