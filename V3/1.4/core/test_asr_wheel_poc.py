import importlib.util
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent.parent / "tools"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WheelCorpusTests(unittest.TestCase):
    def test_spoken_abbreviations_and_numbers_have_encodable_targets(self):
        corpus = load_tool("asr_wheel_corpus")
        number_to_words = {3: "three", 50: "fifty"}.__getitem__

        reference, spoken = corpus.prepare_text(
            "tid range 50 nm m3", number_to_words
        )

        self.assertEqual(reference, "TID RANGE FIFTY NAUTICAL MILES M THREE")
        self.assertEqual(spoken, "T I D RANGE FIFTY NAUTICAL MILES M THREE")

    def test_inventory_includes_alternate_radar_and_crew_states(self):
        inventory_tool = load_tool("asr_wheel_inventory")
        inventory = inventory_tool.build_inventory(
            TOOLS.parent / "Wheel_Menu" / "F-14A-B"
        )
        phrases = {item["text"] for item in inventory["phrases"]}

        self.assertIn("radar.stt.break_lock", inventory["action_ids"])
        self.assertIn("disable jester", phrases)
        self.assertIn("enable jester", phrases)
        self.assertIn("tid range 50 nm", phrases)
        ambiguous = next(item for item in inventory["phrases"] if item["text"] == "100 nm")
        self.assertGreater(len(ambiguous["action_ids"]), 1)

    def test_inventory_rejects_missing_menu_definitions(self):
        inventory_tool = load_tool("asr_wheel_inventory")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                inventory_tool.build_inventory(Path(directory))

    def test_word_error_counts_insertions_deletions_and_substitutions(self):
        evaluation = load_tool("asr_wheel_evaluate")
        self.assertEqual(
            evaluation.word_errors(
                ["SET", "TID", "RANGE", "FIFTY"], ["SET", "RANGE", "FORTY", "PLEASE"]
            ),
            3,
        )


if __name__ == "__main__":
    unittest.main()
