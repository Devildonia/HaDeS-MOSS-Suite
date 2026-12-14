"""MOSS Prompt Save / MOSS Prompt Library tests (CPU, no model): libraries written to a temporary models/moss_prompts.

Run from a ComfyUI checkout with this pack in custom_nodes:
    python custom_nodes/<this pack>/tests/test_moss_prompt_library.py
"""
import importlib
import json
import os
import shutil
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

import folder_paths  # noqa: E402

PACK = os.path.basename(PACK_DIR)
pn = importlib.import_module(f"{PACK}.moss_prompt_nodes")
common = importlib.import_module(f"{PACK}.moss_common")
enh = importlib.import_module(f"{PACK}.moss_enhancer_nodes")
SAMPLE = "HaDeS MOSS sample prompts.txt"


class PromptLibraryTests(unittest.TestCase):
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
        folder_paths.filename_list_cache.pop(pn.FOLDER, None)
        return pn.HaDeSMossPromptLibrary().load(library, select, index, name)["result"]

    def read(self, library="my prompts.json"):
        with open(os.path.join(self.tmp, library), encoding="utf-8") as f:
            return json.load(f)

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


if __name__ == "__main__":
    unittest.main(argv=TEST_ARGV)
