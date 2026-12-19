import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
        self.shared_default_path = (
            self.install_directory
            / dcs_binding_reader.PILOT_INPUT_DIRECTORIES["shared"]
            / "default.lua"
        )
        self.shared_default_path.parent.mkdir(parents=True)
        self.shared_default_path.write_text(
            "{down = 1, name = _('Tomcat Ball'), category = _('Communications')},",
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
["4"] = {
    ["name"] = "Tomcat Ball",
    ["added"] = {{["key"] = "B", ["reformers"] = {"LAlt", "LCtrl", "LShift"}}},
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
            {"category": "Flight Control", "categories": ["Flight Control"], "key": "lshift+j"},
        )
        self.assertEqual(
            commands["Fire Weapon"],
            {"category": "Weapons", "categories": ["Weapons"], "key": "f"},
        )
        self.assertEqual(
            commands["Tomcat Ball"],
            {"category": "Communications", "categories": ["Communications"], "key": "lalt+lctrl+lshift+b"},
        )
        self.assertEqual(
            commands["Unbound Control"],
            {"category": "Systems", "categories": ["Systems"], "key": "k"},
        )
        self.assertNotIn("Pitch Axis", commands)

    def test_jester_shortcuts_apply_diff_and_exclude_menu_and_context_controls(self):
        with self.default_path.open("a", encoding="utf-8") as file:
            file.write(
                "\n{ combos = {{ key = 'N' }}, name = _('Nav - Next Waypoint'), "
                "category = _('Jester AI') },\n"
                "{ combos = {}, name = _('Radar - VSL High'), "
                "category = _('Jester AI') },\n"
                "{ combos = {{ key = 'P' }}, name = _('Nav - Previous Waypoint'), "
                "category = _('Jester AI') },\n"
                "{ combos = {{ key = 'A' }}, name = _('Toggle Menu'), "
                "category = _('Jester AI') },\n"
                "{ combos = {{ key = 'B' }}, name = _('Jester Context Action HOLD "
                "(button, direct bind)'), category = _('Jester AI') },\n"
                "{ combos = {{ key = 'C' }}, name = _('Jester Menu Left'), "
                "category = _('Jester AI') },\n"
            )
        diff_path = (
            self.saved_games_directory / "Config" / "Input" / "F-14"
            / "keyboard" / "Keyboard.diff.lua"
        )
        with diff_path.open("a", encoding="utf-8") as file:
            file.write(
                '\n["5"] = {["name"] = "Nav - Next Waypoint", '
                '["added"] = {{["key"] = "J"}}, '
                '["removed"] = {{["key"] = "N"}}},\n'
                '["6"] = {["name"] = "Nav - Previous Waypoint", '
                '["removed"] = {{["key"] = "P"}}},\n'
            )
        with (
            patch("dcs_binding_reader._find_dcs_install_dir", return_value=self.install_directory),
            patch("dcs_binding_reader.find_dcs_saved_games", return_value=self.saved_games_directory),
        ):
            commands = dcs_binding_reader.load_f14_jester_shortcuts("F-14A")
            pilot_commands = dcs_binding_reader.load_f14_pilot_commands("F-14A")
        self.assertEqual(commands["Nav - Next Waypoint"]["key"], "j")
        self.assertIsNone(commands["Radar - VSL High"]["key"])
        self.assertIsNone(commands["Nav - Previous Waypoint"]["key"])
        self.assertNotIn("Toggle Menu", commands)
        self.assertNotIn("Jester Menu Left", commands)
        self.assertFalse(any("Context Action" in name for name in commands))
        self.assertNotIn("Nav - Next Waypoint", pilot_commands)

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
            ["Communications", "Flight Control", "Systems", "Weapons"],
        )

    def test_dcs_translations_table_categories_and_translated_diff_name(self):
        with self.default_path.open("a", encoding="utf-8") as file:
            file.write(
                "\n{ combos = {}, name = _('Auto Start'), category = _('Cheat') },\n"
                "{ combos = {{ key = 'V' }}, name = _('Visor'), "
                "category = {_('General'), _('Helmet')} },\n"
                "{ combos = {{ key = 'G' }}, name = _('Gear'), "
                "category = _('Gears, brakes, and hook') },\n"
            )
        diff_path = (
            self.saved_games_directory / "Config" / "Input" / "F-14"
            / "keyboard" / "Keyboard.diff.lua"
        )
        with diff_path.open("a", encoding="utf-8") as file:
            file.write(
                '\n["5"] = {["name"] = "Automatic Startup Procedure", '
                '["added"] = {{["key"] = "J"}}},\n'
            )
        translations = {"Cheat": "Assist", "Auto Start": "Automatic Startup Procedure"}
        catalog = Mock()
        catalog.gettext.side_effect = lambda text: translations.get(text, text)
        with (
            patch("dcs_binding_reader._find_dcs_install_dir", return_value=self.install_directory),
            patch("dcs_binding_reader.find_dcs_saved_games", return_value=self.saved_games_directory),
            patch("dcs_binding_reader._load_dcs_input_translations", return_value=catalog),
        ):
            commands = dcs_binding_reader.load_f14_pilot_commands("F-14A")
            categories = dcs_binding_reader.load_f14_pilot_command_categories()
            selected = dcs_binding_reader.translate_pilot_categories(["Cheat", "Weapons"])

        self.assertEqual(selected, ["Assist", "Weapons"])
        self.assertIn("Assist", categories)
        self.assertNotIn("Cheat", categories)
        self.assertIn("Helmet", categories)
        self.assertIn("Gears, brakes, and hook", categories)
        self.assertEqual(commands["Visor"]["categories"], ["General", "Helmet"])
        self.assertEqual(commands["Gear"]["categories"], ["Gears, brakes, and hook"])
        self.assertEqual(commands["Automatic Startup Procedure"]["key"], "j")
        self.assertEqual(commands["Auto Start"], commands["Automatic Startup Procedure"])

    def test_ambiguous_translated_diff_suppresses_both_bindings(self):
        with self.default_path.open("a", encoding="utf-8") as file:
            file.write(
                "\n{ combos = {{ key = 'A' }}, name = _('First'), category = _('Systems') },\n"
                "{ combos = {{ key = 'B' }}, name = _('Second'), category = _('Systems') },\n"
            )
        diff_path = (
            self.saved_games_directory / "Config" / "Input" / "F-14"
            / "keyboard" / "Keyboard.diff.lua"
        )
        with diff_path.open("a", encoding="utf-8") as file:
            file.write('\n["5"] = {["name"] = "Second", ["added"] = {{["key"] = "X"}}},\n')
        catalog = Mock()
        catalog.gettext.side_effect = lambda text: "Second" if text == "First" else text
        with (
            patch("dcs_binding_reader._find_dcs_install_dir", return_value=self.install_directory),
            patch("dcs_binding_reader.find_dcs_saved_games", return_value=self.saved_games_directory),
            patch("dcs_binding_reader._load_dcs_input_translations", return_value=catalog),
        ):
            commands = dcs_binding_reader.load_f14_pilot_commands("F-14A")

        self.assertIsNone(commands["First"]["key"])
        self.assertIsNone(commands["Second"]["key"])
