import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dcs_binding_reader


class PilotCommandBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.install_directory = self.root / "DCS"
        self.saved_games_directory = self.root / "Saved Games" / "DCS"
        self.default_path = (
            self.install_directory
            / dcs_binding_reader.PILOT_INPUT_DIRECTORIES["ab"]
            / "default.lua"
        )
        self.default_path.parent.mkdir(parents=True)
        self.default_path.write_text(
            "\n".join(
                (
                    '{ combos = {{ key = "U" }}, name = _(\'Catapult Hook Up\'), category = _(\'Flight Control\') },',
                    '{ combos = {{ key = "W" }}, name = _(\'Fire Weapon\'), category = _(\'Weapons\') },',
                    '{ combos = {}, name = _(\'Unbound Control\'), category = _(\'Systems\') },',
                    '{ combos = {{ key = "P" }}, name = _(\'Pitch Axis\'), category = _(\'Axis Commands\') },',
                )
            ),
            encoding="utf-8",
        )
        diff_path = (
            self.saved_games_directory
            / "Config"
            / "Input"
            / "F-14"
            / "keyboard"
            / "Keyboard.diff.lua"
        )
        diff_path.parent.mkdir(parents=True)
        diff_path.write_text(
            """
["1"] = {
    ["name"] = "Catapult Hook Up",
    ["added"] = {{["key"] = "J", ["reformers"] = {"LShift"}}},
    ["removed"] = {{["key"] = "U", ["reformers"] = {}}},
},
["2"] = {
    ["name"] = "Fire Weapon",
    ["added"] = {{["key"] = "F", ["reformers"] = {}}},
    ["removed"] = {{["key"] = "W", ["reformers"] = {}}},
},
["3"] = {
    ["name"] = "Unbound Control",
    ["added"] = {{["key"] = "K", ["reformers"] = {}}},
    ["removed"] = {},
},
""",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_pilot_commands_merge_keyboard_defaults_and_diff(self):
        with (
            patch(
                "dcs_binding_reader._find_dcs_install_dir",
                return_value=self.install_directory,
            ),
            patch(
                "dcs_binding_reader.find_dcs_saved_games",
                return_value=self.saved_games_directory,
            ),
        ):
            commands = dcs_binding_reader.load_f14_pilot_commands("F-14A")

        self.assertEqual(
            commands["Catapult Hook Up"],
            {"category": "Flight Control", "key": "lshift+j"},
        )
        self.assertEqual(
            commands["Fire Weapon"],
            {"category": "Weapons", "key": "f"},
        )
        self.assertEqual(
            commands["Unbound Control"],
            {"category": "Systems", "key": "k"},
        )
        self.assertNotIn("Pitch Axis", commands)

    def test_pilot_command_categories_include_unbound_discrete_actions(self):
        with patch(
            "dcs_binding_reader._find_dcs_install_dir",
            return_value=self.install_directory,
        ):
            categories = (
                dcs_binding_reader.load_f14_pilot_command_categories()
            )

        self.assertEqual(
            categories,
            ["Flight Control", "Systems", "Weapons"],
        )
