import json
import io
import tempfile
import unittest
from pathlib import Path
from threading import RLock, local
from unittest.mock import patch

from jester_actions import DCSActionExecutor


def ollama_response(content):
    return io.BytesIO(json.dumps({
        "message": {"content": json.dumps(content)}
    }).encode("utf-8"))


class RadioVoiceIntentTests(unittest.TestCase):
    def setUp(self):
        core_directory = Path(__file__).resolve().parent
        self.executor = DCSActionExecutor.__new__(DCSActionExecutor)
        self.executor._log = lambda _message: None
        self.executor.custom_commands_path = (
            core_directory / "custom_commands.json"
        )
        self.executor.custom_commands = self.executor._load_custom_commands()
        self.executor.aircraft_model = None
        self.executor.enabled_pilot_command_categories = set()
        self.executor.pilot_command_keys = {}
        self.executor.pilot_command_definitions = {}
        self.executor.pilot_command_bindings_available = False
        self.executor.voice_exceptions_path = core_directory / "voice_exceptions.json"
        self.executor.menu_tree_dir = (
            core_directory.parent / "Wheel_Menu" / "F-14A-B"
        )
        self.executor.radar_stt_active = False
        self.executor.menu_states = dict(
            DCSActionExecutor.INITIAL_MENU_STATES
        )
        self.executor.get_telemetry_summary_func = None
        self.executor.on_unresolved = None
        self.executor.ollama_cpu_only = True
        self.executor.ollama_cpu_threads = 4
        self.executor.enable_ollama_intent_fallback = True
        self.executor.binding_lock = RLock()
        self.executor.command_log_context = local()
        self.executor._intent_word_weights_cache = None
        self.executor.current_menu_route = None
        self.executor._last_intent_resolution_score = 0.0
        self.executor._last_intent_candidate_ids = []
        self.executor.voice_vocabulary = self.executor._load_voice_vocabulary()
        (
            self.executor.menu_actions,
            self.executor.menu_action_ids_by_label,
        ) = self.executor._load_menu_actions()

    def test_duplicate_unbound_pilot_action_names_are_skipped_safely(self):
        pilot_commands = {
            "Radar Altimeter Control Knob": {
                "category": "Flight Controls",
                "key": None,
            },
            "radar altimeter control knob": {
                "category": "Flight Controls",
                "key": "r",
            },
        }

        with patch(
            "jester_actions.load_f14_pilot_commands",
            return_value=pilot_commands,
        ):
            self.executor._refresh_pilot_command_keys("F-14B")

        self.assertTrue(self.executor.pilot_command_bindings_available)
        self.assertNotIn(
            "radar altimeter control knob",
            self.executor.pilot_command_definitions,
        )
        self.assertNotIn(
            "radar altimeter control knob",
            self.executor.pilot_command_keys,
        )

    def test_recognition_domain_and_retry_vocabulary_use_category_prefixes(self):
        self.assertEqual(
            self.executor.get_recognition_domain(
                "Jester, Radar, target size small"
            ),
            "radar",
        )
        self.assertEqual(
            self.executor.get_recognition_domain("Data Link, set host"),
            "radio",
        )
        self.assertIsNone(
            self.executor.get_recognition_domain("tatapo salute")
        )

        radar_terms = self.executor.get_whisper_retry_terms(
            "Radar target size small",
            "radar",
        )
        generic_terms = self.executor.get_whisper_retry_terms(
            "tatapo salute",
        )
        self.assertTrue(
            any("target size" in term for term in radar_terms)
        )
        self.assertIn("catapult salute", generic_terms)

    def test_command_attempt_can_defer_llm_and_unresolved_recording(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {}
        unresolved_records = []
        self.executor.on_unresolved = (
            lambda *args, **kwargs: unresolved_records.append(args)
        )
        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.executor.execute_command(
                "unrecognized command",
                [0.0],
                allow_intent_model=False,
                record_unresolved=False,
            )

        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["resolution_method"],
            "unresolved",
        )
        self.assertEqual(unresolved_records, [])

    def test_pilot_commands_require_an_exact_name_and_enabled_category(self):
        self.executor.aircraft_model = "F-14A"
        self.executor.wheel_mapping_supported = False
        self.executor.enabled_pilot_command_categories = {
            "AFCS Control Panel"
        }
        self.executor.pilot_command_keys = {
            "battery switch on": {
                "action_id": "pilot.keyboard.battery_switch_on",
                "display_name": "Battery Switch ON",
                "category": "AFCS Control Panel",
                "key": "lshift+b",
            }
        }
        self.executor.pilot_command_definitions = dict(
            self.executor.pilot_command_keys
        )
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        self.executor._execute_command_locked("Battery Switch ON")
        self.executor._execute_command_locked("turn on battery switch")
        self.executor.enabled_pilot_command_categories.clear()
        self.executor._execute_command_locked("Battery Switch ON")

        self.assertEqual(sent_keys, ["lshift+b"])

    def test_pilot_command_accepts_any_of_its_dcs_categories(self):
        self.executor.aircraft_model = "F-14A"
        self.executor.wheel_mapping_supported = False
        self.executor.enabled_pilot_command_categories = {"Helmet"}
        self.executor.pilot_command_definitions = {
            "visor": {
                "action_id": "pilot.keyboard.visor",
                "display_name": "Visor",
                "category": "General",
                "categories": ["General", "Helmet"],
                "key": "v",
            }
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        self.executor._execute_command_locked("Visor")
        self.executor.enabled_pilot_command_categories.clear()
        self.executor._execute_command_locked("Visor")

        self.assertEqual(sent_keys, ["v"])

    def test_jester_shortcut_prefers_binding_and_suppresses_unbound_or_open_menu(self):
        self.executor.aircraft_model = "F-14A"
        self.executor.wheel_mapping_supported = True
        shortcuts = {
            "Nav - Next Waypoint": {"key": "lshift+n"},
            "Radar - VSL High": {"key": None},
        }
        with patch("jester_actions.load_f14_jester_shortcuts", return_value=shortcuts):
            self.executor._refresh_jester_shortcuts("F-14A")
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        with patch("jester_actions.urllib.request.urlopen") as urlopen, patch.object(
            self.executor, "_resolve_menu_action"
        ) as wheel_resolver:
            self.executor._execute_command_locked("Jester, nav next waypoint")
            self.executor._execute_command_locked("Jester, radar VSL high")
            self.executor.current_menu_route = [2]
            self.executor._execute_command_locked("Jester, nav next waypoint")
        self.assertEqual(sent, ["lshift+n"])
        urlopen.assert_not_called()
        wheel_resolver.assert_not_called()

    def test_jester_break_lock_shortcut_requires_active_stt(self):
        self.executor.aircraft_model = "F-14A"
        break_lock = {"key": "b"}
        shortcuts = {
            "Radar - Break Lock": break_lock,
            "Release Radar Track": break_lock,
        }
        with patch("jester_actions.load_f14_jester_shortcuts", return_value=shortcuts):
            self.executor._refresh_jester_shortcuts("F-14A")
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor._execute_command_locked("radar break lock")
        self.executor._execute_command_locked("release radar track")
        self.executor.radar_stt_active = True
        self.executor._execute_command_locked("radar break lock")
        self.executor._execute_command_locked("release radar track")
        self.assertEqual(sent, ["b", "b"])

    def test_pilot_command_paraphrases_do_not_fall_back_to_jester_intents(self):
        self.executor.wheel_mapping_supported = True
        self.executor.enabled_pilot_command_categories = {
            "AFCS Control Panel"
        }
        self.executor.pilot_command_definitions = {
            "battery switch on": {
                "action_id": "pilot.keyboard.battery_switch_on",
                "display_name": "Battery Switch ON",
                "category": "AFCS Control Panel",
                "key": "lshift+b",
            }
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with (
            patch.object(self.executor, "_resolve_menu_action") as menu_resolver,
            patch.object(
                self.executor,
                "_resolve_menu_intent_with_llm",
            ) as llm_resolver,
        ):
            self.executor._execute_command_locked(
                "please turn on battery switch"
            )

        self.assertEqual(sent_keys, [])
        menu_resolver.assert_not_called()
        llm_resolver.assert_not_called()

    def test_vague_catapult_context_does_not_invoke_inference(self):
        self.executor.aircraft_model = "F-14A"
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch.object(
            self.executor,
            "_resolve_catapult_command_with_llm",
        ) as catapult_resolver:
            self.executor._execute_command_locked("Catapult")

        self.assertEqual(sent_keys, [])
        catapult_resolver.assert_not_called()

    def test_catapult_llm_fallback_is_limited_to_catapult_actions(self):
        self.executor.aircraft_model = "F-14A"
        self.executor.pilot_command_bindings_available = False
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": "carrier.catapult_salute"}
                    )
                }
            }
        ).encode("utf-8")
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch(
            "jester_actions.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as urlopen:
            self.executor.execute_command(
                "Jester, request a catapult launch and salute"
            )

        request_payload = json.loads(urlopen.call_args.args[0].data)
        allowed_actions = json.loads(
            request_payload["messages"][1]["content"]
        )["allowed_actions"]
        self.assertEqual(
            {action["action_id"] for action in allowed_actions},
            {"carrier.catapult_salute"},
        )
        self.assertEqual(sent_keys, ["lshift+u"])
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "carrier.catapult_salute",
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["resolution_method"],
            "catapult_intent_model",
        )

    def test_catapult_uses_current_keyboard_diff_and_suppresses_unbound_action(self):
        self.executor.aircraft_model = "F-14A"
        self.executor.pilot_command_bindings_available = True
        self.executor.pilot_command_keys = {
            "catapult hook up": {
                "action_id": "pilot.keyboard.catapult_hook_up",
                "display_name": "Catapult Hook Up",
                "category": "Flight Control",
                "key": "lshift+j",
            }
        }
        self.executor.pilot_command_definitions = dict(
            self.executor.pilot_command_keys
        )
        sent_keys = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        self.executor._log = logs.append

        self.executor._execute_command_locked("Catapult Hook Up")
        self.executor.pilot_command_keys = {}
        self.executor.pilot_command_definitions = {
            "catapult hook up": {
                "action_id": "pilot.keyboard.catapult_hook_up",
                "display_name": "Catapult Hook Up",
                "category": "Flight Control",
                "key": None,
            }
        }
        self.executor._execute_command_locked("Catapult Hook Up")

        self.assertEqual(sent_keys, ["lshift+j"])
        self.assertIn(
            "[ACTION] -> Catapult Hook Up has no active keyboard binding; "
            "keystroke suppressed.",
            logs,
        )

    def test_salute_alias_uses_configured_binding_without_inference(self):
        self.executor.aircraft_model = "F-14B"
        self.executor.pilot_command_bindings_available = True
        self.executor.pilot_command_definitions = {
            "catapult salute": {
                "key": "lshift+j",
            }
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            for enabled in (False, True):
                with self.subTest(llm_enabled=enabled):
                    self.executor.update_llm_intent_fallback(enabled)
                    self.executor.execute_command("salute", allow_intent_model=False)
                    self.assertEqual(
                        self.executor.last_command_diagnostics["selected_action_id"],
                        "carrier.catapult_salute",
                    )
                    self.assertEqual(
                        self.executor.last_command_diagnostics["resolution_method"],
                        "custom_command_phrase",
                    )
        self.assertEqual(sent_keys, ["lshift+j", "lshift+j"])
        urlopen.assert_not_called()

    def test_catapult_commands_send_their_configured_key_presses(self):
        self.executor.aircraft_model = "F-14A"
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        for transcript, action_id, expected_key in (
            (
                "Catapult hook up",
                "carrier.catapult_hook_up",
                "u",
            ),
            (
                "Jester, salute to launch",
                "carrier.catapult_salute",
                "lshift+u",
            ),
        ):
            with self.subTest(transcript=transcript):
                self.executor.last_command_diagnostics = {
                    "selected_action_id": None,
                    "selected_action_path": None,
                    "resolution_method": "unresolved",
                }
                self.executor._execute_command_locked(transcript)

                self.assertEqual(sent_keys[-1], expected_key)
                self.assertEqual(
                    self.executor.last_command_diagnostics["selected_action_id"],
                    action_id,
                )
                self.assertEqual(
                    self.executor.last_command_diagnostics["resolution_method"],
                    "custom_command_phrase",
                )

        self.executor.aircraft_model = "F-14B"
        self.executor._execute_command_locked("Hook up catapult")

        self.assertEqual(sent_keys, ["u", "lshift+u", "u"])

    def test_catapult_commands_are_suppressed_for_unsupported_aircraft(self):
        self.executor.aircraft_model = "F/A-18C"
        sent_keys = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        self.executor._log = logs.append

        self.executor._execute_command_locked("Catapult hook up")

        self.assertEqual(sent_keys, [])
        self.assertIn(
            "[ACTION] -> Catapult commands require a supported F-14 "
            "pilot aircraft; keystroke suppressed.",
            logs,
        )

    def test_hooked_up_recognition_uses_catapult_binding_only_on_f14(self):
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        self.executor.aircraft_model = "F-14B"
        self.executor.wheel_mapping_supported = False

        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.executor.execute_command("Hooked up")
            self.assertEqual(sent_keys, ["u"])
            self.assertEqual(
                self.executor.last_command_diagnostics["selected_action_id"],
                "carrier.catapult_hook_up",
            )
            self.executor.aircraft_model = None
            self.executor.execute_command("Hooked up")

        self.assertEqual(sent_keys, ["u"])
        urlopen.assert_not_called()

    def test_radio_commands_navigate_to_the_matching_menu_item(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        commands = (
            ("Jester, use guard radio", "radio.arc_182.use_guard", [1, 1]),
            ("Jester, use manual radio", "radio.arc_182.use_manual", [1, 2]),
            ("Jester, use channel radio", "radio.arc_182.use_channel", [1, 3]),
            ("Jester, tune manual radio", "radio.arc_182.tune_manual", [1, 4]),
            ("Jester, select channel radio", "radio.arc_182.select_channel", [1, 5]),
            ("Jester, select mode radio", "radio.arc_182.select_mode", [1, 6]),
            ("Jester, tune ATC radio", "radio.arc_182.tune_atc", [1, 7]),
            ("Jester, tune TAC radio", "radio.arc_182.tune_tac", [1, 8]),
        )

        with patch("jester_actions.time.sleep"):
            for transcript, action_id, route in commands:
                with self.subTest(transcript=transcript):
                    sent_keys.clear()
                    self.executor.current_menu_route = None
                    self.executor._execute_command_locked(transcript)

                    action = self.executor.menu_actions[action_id]
                    expected_route = (
                        route
                        if action["type"]
                        in {"sub_wheel", "sequence_input_wheel", "dynamic_list"}
                        else None
                    )
                    self.assertEqual(self.executor.current_menu_route, expected_route)
                    self.assertEqual(
                        sent_keys,
                        ["CLOSE", "MENU", "MENU"]
                        + [f"SLOT_{slot}" for slot in route],
                    )

    def test_radio_channel_number_selects_confirmed_bank_and_channel(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        cases = (
            ("jester set radio channel channel 3", 3, 3),
            ("jester select radio channel 5", 3, 5),
            ("jester set radio channel six", 4, 1),
            ("jester set radio channel nine", 4, 4),
            ("jester set radio channel nineteen", 6, 4),
            ("jester set radio channel twenty one", 7, 1),
            ("jester set radio channel 30", 8, 5),
        )
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            for transcript, bank, slot in cases:
                with self.subTest(transcript=transcript):
                    sent = []
                    self.executor.send_dcs_key = lambda key: sent.append(key) or True
                    self.executor.current_menu_route = None
                    self.executor.execute_command(transcript)
                    self.assertEqual(
                        sent,
                        ["CLOSE", "MENU", "MENU", "SLOT_1", "SLOT_5",
                         f"SLOT_{bank}", f"SLOT_{slot}"],
                    )
                    self.assertIsNone(self.executor.current_menu_route)
            self.executor.current_menu_route = [1, 5]
            sent.clear()
            self.executor.execute_command("channel 3")
            self.assertEqual(sent, ["SLOT_3", "SLOT_3"])
            self.assertIsNone(self.executor.current_menu_route)
            for channel in range(1, 31):
                with self.subTest(channel=channel):
                    sent.clear()
                    self.executor.execute_command(f"radio channel {channel}")
                    self.assertEqual(
                        sent[-2:],
                        [f"SLOT_{(channel - 1) // 5 + 3}",
                         f"SLOT_{(channel - 1) % 5 + 1}"],
                    )
        urlopen.assert_not_called()

    def test_invalid_radio_channel_requests_do_not_send_keys(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor._log = logs.append
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            for transcript in (
                "jester set radio channel 0",
                "jester set radio channel 31",
                "jester set radio channel 3 and 4",
            ):
                with self.subTest(transcript=transcript):
                    self.executor.current_menu_route = None
                    self.executor.execute_command(transcript)
                    self.assertEqual(sent, [])
            del self.executor.dcs_keys["3"]
            self.executor.execute_command("jester set radio channel 3")
        self.assertEqual(sent, [])
        self.assertTrue(any("binding" in message for message in logs))
        urlopen.assert_not_called()

    def test_active_scan_elevation_menu_resolves_its_altitude_option(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            for transcript in ("5000 feet", "5 000 feet", "5 000"):
                with self.subTest(transcript=transcript):
                    self.executor.current_menu_route = None
                    self.executor.execute_command(
                        "Jester scan elevation 15 NM"
                    )
                    self.assertEqual(
                        self.executor.current_menu_route,
                        [2, 1, 2, 2],
                    )
                    sent_keys.clear()
                    self.executor.execute_command(transcript)

                    self.assertEqual(
                        self.executor.last_command_diagnostics[
                            "selected_action_id"
                        ],
                        "radar.scan_elevation.15_nm.altitude.5000_ft",
                    )
                    self.assertEqual(sent_keys, ["SLOT_2"])
                    self.assertIsNone(self.executor.current_menu_route)

        urlopen.assert_not_called()

    def test_explicit_target_size_opens_submenu_without_guessing_option(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            self.executor.execute_command("Jester radar target size")

        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.settings.target_size",
        )
        self.assertEqual(self.executor.current_menu_route, [2, 1, 5, 5])
        self.assertEqual(
            sent_keys,
            [
                "CLOSE",
                "MENU",
                "MENU",
                "SLOT_2",
                "SLOT_1",
                "SLOT_5",
                "SLOT_5",
            ],
        )

    def test_local_intent_model_cannot_select_unspoken_target_size_option(self):
        target_size_normal = self.executor.menu_actions[
            "radar.settings.target_size.normal"
        ]
        self.assertFalse(
            self.executor._has_spoken_menu_option(
                "Jester radar target size",
                target_size_normal,
            )
        )
        self.assertTrue(
            self.executor._has_spoken_menu_option(
                "Jester radar target size normal",
                target_size_normal,
            )
        )

        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": "radar.settings.target_size.normal"}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch(
            "jester_actions.urllib.request.urlopen",
            return_value=FakeResponse(),
        ):
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm(
                    "Jester radar target size"
                )
            )

    def test_plural_data_link_hosts_uses_local_intent_inference(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": "radio.datalink.set_host"}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                FakeResponse(),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.executor.execute_command(
                "Jester, Data Link set hosts"
            )
            diagnostics = dict(self.executor.last_command_diagnostics)
            route_after_selection = self.executor.current_menu_route

            self.executor.execute_command("exit")

        payload = json.loads(urlopen.call_args_list[0].args[0].data)
        user_context = json.loads(payload["messages"][1]["content"])
        candidate_ids = {
            action["action_id"]
            for action in user_context["allowed_actions"]
        }
        self.assertIn("radio.datalink.set_host", candidate_ids)
        self.assertNotIn("radio.datalink", candidate_ids)
        self.assertEqual(
            diagnostics["selected_action_id"],
            "radio.datalink.set_host",
        )
        self.assertEqual(route_after_selection, [7, 3])
        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_7", "SLOT_3", "CLOSE"],
        )
        self.assertIsNone(self.executor.current_menu_route)

    def test_inferred_dynamic_inputs_stop_at_the_input_menu(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        for transcript, action_id, route in (
            ("Jester data link set host hawkeye", "radio.datalink.set_host", [7, 3]),
            ("Jester data link set host 7", "radio.datalink.set_host", [7, 3]),
            ("Jester set tacan channel 74", "navigation.tacan.select_channel", [5, 5, 2]),
        ):
            with self.subTest(transcript=transcript):
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                self.executor.current_menu_route = None
                response = io.BytesIO(json.dumps({
                    "message": {"content": json.dumps({"action_id": action_id})}
                }).encode())
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[response, ollama_response({"verdict": "match"})],
                ):
                    self.executor.execute_command(transcript)
                self.assertEqual(self.executor.current_menu_route, route)
                self.assertEqual(
                    sent, ["CLOSE", "MENU", "MENU"] + [f"SLOT_{n}" for n in route]
                )

    def test_negated_and_conflicting_menu_requests_send_no_keys(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        for transcript in (
            "Jester do not drop tank",
            "Jester don't drop tank",
            "Jester data link mode on and off",
            "Jester radar target size small and large",
            "Jester turn radar off",
            "Jester tid range 50 100",
            "Jester tid range 40",
        ):
            with self.subTest(transcript=transcript):
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                self.executor.current_menu_route = None
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen",
                    return_value=io.BytesIO(
                        b'{"message":{"content":"{\\"action_id\\":null}"}}'
                    ),
                ):
                    self.executor.execute_command(transcript)
                self.assertEqual(sent, [])

    def test_llm_cannot_invent_or_reverse_menu_values(self):
        cases = (
            ("Jester change tid range to 40", "radar.tid_range.50_nm"),
            ("Jester change tid range", "radar.tid_range.50_nm"),
            ("Jester data link mode", "radio.datalink.mode_off"),
            ("Jester data link mode on", "radio.datalink.mode_off"),
            ("Jester turn radar off", "utility.crew_contract.active_toggle"),
            ("Jester radar target size small and large", "radar.settings.target_size.small"),
        )
        for transcript, action_id in cases:
            with self.subTest(transcript=transcript):
                action = self.executor.menu_actions[action_id]
                response = io.BytesIO(json.dumps({
                    "message": {"content": json.dumps({"action_id": action_id})}
                }).encode())
                with patch.object(
                    self.executor, "_retrieve_local_intent_candidates",
                    return_value=[(action_id, action)],
                ), patch("jester_actions.urllib.request.urlopen", return_value=response):
                    self.assertIsNone(self.executor._resolve_menu_intent_with_llm(transcript))

    def test_inferred_radar_range_requires_and_uses_spoken_value(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {"tid_range_50": "RANGE_50"}
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        response = io.BytesIO(json.dumps({
            "message": {"content": json.dumps({"action_id": "radar.tid_range.50_nm"})}
        }).encode())
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[response, ollama_response({"verdict": "match"})],
        ):
            self.executor.execute_command("Jester change the radar range to fifty")
        self.assertEqual(sent, ["RANGE_50"])
        self.assertEqual(
            self.executor.last_command_diagnostics["resolution_method"],
            "local_intent_model",
        )

    def test_input_inference_abstention_keeps_explicit_parent_menu(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        for enabled, allow_attempt in ((True, True), (False, True), (True, False)):
            with self.subTest(enabled=enabled, allow_attempt=allow_attempt):
                self.executor.update_llm_intent_fallback(enabled)
                self.executor.current_menu_route = None
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                response = io.BytesIO(
                    b'{"message":{"content":"{\\"action_id\\":null}"}}'
                )
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen", return_value=response
                ) as urlopen:
                    self.executor.execute_command(
                        "Jester set tacan channel 74",
                        allow_intent_model=allow_attempt,
                    )
                self.assertEqual(self.executor.current_menu_route, [5, 5])
                self.assertEqual(
                    sent, ["CLOSE", "MENU", "MENU", "SLOT_5", "SLOT_5"]
                )
                self.assertEqual(urlopen.called, enabled and allow_attempt)

    def test_eject_off_does_not_match_generic_off_actions(self):
        for transcript in (
            "Jester set eject off",
            "Jester set e jet off",
        ):
            with self.subTest(transcript=transcript):
                self.assertIsNone(
                    self.executor._resolve_menu_action(transcript)
                )
                self.assertEqual(
                    self.executor._retrieve_local_intent_candidates(
                        transcript
                    ),
                    [],
                )
                with patch(
                    "jester_actions.urllib.request.urlopen"
                ) as urlopen:
                    self.assertIsNone(
                        self.executor._resolve_menu_intent_with_llm(
                            transcript
                        )
                    )

                urlopen.assert_not_called()

    def test_wake_word_only_transcript_is_ignored_before_command_handling(self):
        self.executor.wheel_mapping_supported = True
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        logs = []
        self.executor._log = logs.append

        self.executor._execute_command_locked("Jester, please.")

        self.assertEqual(sent_keys, [])
        self.assertIn(
            "[PARSER] Transcript contained no command words; ignored.",
            logs,
        )


    def test_menu_interaction_timeout_resets_and_exits_menu(self):
        created_timers = []

        class FakeTimer:
            def __init__(self, interval, callback, args=()):
                self.interval = interval
                self.callback = callback
                self.args = args
                self.cancelled = False
                created_timers.append(self)

            def start(self):
                pass

            def cancel(self):
                self.cancelled = True

        self.executor.binding_lock = RLock()
        self.executor.current_menu_route = [1]
        self.executor.pending_m3_code = "12"
        self.executor.dcs_keys = {"close_menu": "CLOSE"}
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.threading.Timer", FakeTimer):
            self.executor._update_menu_interaction(None, recognized=True)
            self.assertEqual(
                created_timers[-1].interval,
                DCSActionExecutor.MENU_INTERACTION_TIMEOUT_SECONDS,
            )
            first_timer = created_timers[-1]

            self.executor._update_menu_interaction([1], recognized=False)
            self.assertIs(self.executor._menu_interaction_timer, first_timer)

            self.executor._update_menu_interaction([1], recognized=True)
            self.assertTrue(first_timer.cancelled)
            started_timer = created_timers[-1]

            self.executor.set_voice_pipeline_active(True)
            self.assertTrue(started_timer.cancelled)
            self.assertIsNone(self.executor._menu_interaction_timer)

            self.executor.set_voice_pipeline_active(False)
            timeout_timer = created_timers[-1]
            self.assertIs(self.executor._menu_interaction_timer, timeout_timer)

            timeout_timer.callback(*timeout_timer.args)

        self.assertEqual(sent_keys, ["CLOSE"])
        self.assertIsNone(self.executor.current_menu_route)
        self.assertEqual(self.executor.pending_m3_code, "")
        self.assertFalse(self.executor.menu_interaction_active)

    def test_tune_tac_without_radio_context_is_not_guessed(self):
        action_id = self.executor._resolve_menu_action("Jester, tune TAC")

        self.assertIsNone(action_id)
        self.assertIn(
            "radio.arc_182.tune_tac",
            self.executor._last_intent_candidate_ids,
        )
        self.assertIn(
            "navigation.tacan.tune_tac",
            self.executor._last_intent_candidate_ids,
        )

    def test_numeric_match_does_not_establish_menu_intent(self):
        for transcript in ("fresh 1", "press 1", "random phrase 2"):
            with self.subTest(transcript=transcript):
                self.assertIsNone(
                    self.executor._resolve_menu_action(transcript)
                )

    def test_navigation_waypoint_phrase_does_not_match_unrelated_actions(self):
        for number in (1, 2, 3):
            transcript = f"navigate to waypoint {number}"
            with self.subTest(transcript=transcript):
                self.assertIsNone(self.executor._resolve_menu_action(transcript))
                candidate_ids = {
                    action_id
                    for action_id, _action
                    in self.executor._retrieve_local_intent_candidates(transcript)
                }
                self.assertIn(
                    f"navigation.select_destination.wpt{number}", candidate_ids
                )
                self.assertNotIn("radar.air_to_air", candidate_ids)
                self.assertNotIn(f"weapons.air_to_ground.ripple_quantity.{number}", candidate_ids)

    def test_navigate_to_waypoint_is_grounded_as_destination(self):
        action_id = "navigation.select_destination.wpt1"
        for phrase in ("navigate to waypoint 1", "navigate to way point one"):
            self.assertTrue(self.executor.has_recognition_retry_evidence(phrase))
        response_body = json.dumps({
            "message": {"content": json.dumps({"action_id": action_id})}
        }).encode("utf-8")
        for phrase, expected in (
            ("navigate to waypoint 1", action_id),
            ("navigate to way point one", action_id),
            ("navigate to waypoint 2", None),
            ("navigate to waypoint 1 with pizza", None),
            ("restore waypoint 1", None),
            ("manually enter waypoint 1", None),
        ):
            verdict = "match" if expected else "mismatch"
            with self.subTest(phrase=phrase), patch(
                "jester_actions.urllib.request.urlopen",
                side_effect=[
                    io.BytesIO(response_body),
                    ollama_response({"verdict": verdict}),
                ],
            ):
                self.assertEqual(
                    self.executor._resolve_menu_intent_with_llm(phrase), expected
                )

        for action_id in (
            "navigation.restore_mission.wpt1",
            "navigation.manual_enter.wpt1",
        ):
            action = self.executor.menu_actions[action_id]
            with self.subTest(action_id=action_id), patch.object(
                self.executor, "_retrieve_local_intent_candidates",
                return_value=[(action_id, action)],
            ), patch(
                "jester_actions.urllib.request.urlopen",
                side_effect=[
                    ollama_response({"action_id": action_id}),
                    ollama_response({"verdict": "mismatch"}),
                ],
            ):
                self.assertIsNone(self.executor._resolve_menu_intent_with_llm(
                    "navigate to waypoint 1"
                ))

        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                io.BytesIO(response_body),
                ollama_response({"verdict": "match"}),
            ],
        ):
            self.executor.execute_command("navigate to way point one")
        self.assertEqual(
            sent, ["CLOSE", "MENU", "MENU", "SLOT_5", "SLOT_1", "SLOT_1"]
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "navigation.select_destination.wpt1",
        )

    def test_spoken_destination_steer_point_reaches_grounded_model(self):
        action_id = "navigation.select_destination.wpt1"
        transcript = "destination steer point waypoint 1"
        self.assertTrue(self.executor.has_recognition_retry_evidence(transcript))
        response_body = json.dumps({
            "message": {"content": json.dumps({"action_id": action_id})}
        }).encode("utf-8")
        for phrase, expected in (
            (transcript, action_id),
            ("destination steer point waypoint 2", None),
            ("destination steer point waypoint 1 with pizza", None),
        ):
            verdict = "match" if expected else "mismatch"
            with self.subTest(phrase=phrase), patch(
                "jester_actions.urllib.request.urlopen",
                side_effect=[
                    io.BytesIO(response_body),
                    ollama_response({"verdict": verdict}),
                ],
            ):
                self.assertEqual(
                    self.executor._resolve_menu_intent_with_llm(phrase), expected
                )

        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                io.BytesIO(response_body),
                ollama_response({"verdict": "match"}),
            ],
        ):
            self.executor.execute_command(transcript)
        self.assertEqual(
            sent, ["CLOSE", "MENU", "MENU", "SLOT_5", "SLOT_1", "SLOT_1"]
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"], action_id
        )

    def test_deterministic_first_pass_does_not_report_model_as_disabled(self):
        self.executor.wheel_mapping_supported = True
        self.executor._log = (
            lambda message: self.executor.command_log_context.messages.append(message)
        )
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            logs = self.executor.execute_command(
                "destination steer point waypoint 1",
                allow_intent_model=False,
                record_unresolved=False,
            )
        urlopen.assert_not_called()
        self.assertTrue(any("deferred" in line for line in logs))
        self.assertFalse(any("fallback is disabled" in line for line in logs))

    def test_spoken_waypoint_selects_only_the_active_menu_option(self):
        routes = {
            (5, 1): "navigation.select_destination",
            (5, 2): "navigation.restore_mission",
            (5, 3): "navigation.manual_enter",
            (5, 4): "navigation.map",
        }
        for route, action_prefix in routes.items():
            self.executor.current_menu_route = list(route)
            for number, spoken in ((1, "one"), (2, "two"), (3, "three")):
                for phrase in (f"waypoint {spoken}", f"navigation way point {spoken}"):
                    with self.subTest(route=route, phrase=phrase):
                        self.assertEqual(
                            self.executor._resolve_menu_action(phrase),
                            f"{action_prefix}.wpt{number}",
                        )

    def test_waypoint_from_root_does_not_choose_a_wpt_action_directly(self):
        self.assertIsNone(
            self.executor._resolve_menu_action("navigation waypoint one")
        )
        self.executor.current_menu_route = [5, 1]
        for phrase in (
            "jester waypoint one",
            "waypoint four",
            "waypoint one two",
            "weight point one",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(
                    self.executor._resolve_current_menu_option(phrase)
                )

    def test_numbered_destination_request_does_not_stop_at_parent_menu(self):
        transcript = "jester navigation set destination waypoint 1"

        self.assertIsNone(self.executor._resolve_menu_action(transcript))
        candidate_ids = {
            action_id
            for action_id, _action
            in self.executor._retrieve_local_intent_candidates(transcript)
        }
        self.assertIn("navigation.select_destination.wpt1", candidate_ids)
        self.assertNotIn(
            "navigation.select_destination_steerpoint",
            candidate_ids,
        )

        self.assertEqual(
            self.executor._resolve_menu_action(
                "select destination steerpoint"
            ),
            "navigation.select_destination_steerpoint",
        )

    def test_navigation_destination_uses_the_utility_root_route(self):
        expected_routes = {
            "navigation.menu": [5],
            "navigation.select_destination_steerpoint": [5, 1],
            "navigation.select_destination.wpt1": [5, 1, 1],
        }
        for action_id, route in expected_routes.items():
            with self.subTest(action_id=action_id):
                self.assertEqual(
                    self.executor.menu_actions[action_id]["route"],
                    route,
                )

        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.time.sleep"):
            self.executor._navigate_to_menu_action(
                "navigation.select_destination.wpt1"
            )

        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_5", "SLOT_1", "SLOT_1"],
        )

    def test_toggle_commands_match_both_state_labels(self):
        commands = {
            "collapse tid": "radar.tid.expand",
            "expand tid": "radar.tid.expand",
            "disable auto expand": "utility.crew_contract.auto_expand_toggle",
            "enable auto expand": "utility.crew_contract.auto_expand_toggle",
            "set single": "weapons.air_to_ground.pairs_toggle",
            "set pairs": "weapons.air_to_ground.pairs_toggle",
        }

        for transcript, action_id in commands.items():
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.executor._resolve_menu_action(transcript),
                    action_id,
                )

    def test_partial_tid_collapse_phrase_does_not_trigger_expand(self):
        for transcript in ("or pid collapse", "collapse"):
            with self.subTest(transcript=transcript):
                self.assertIsNone(
                    self.executor._resolve_menu_action(transcript)
                )
                self.assertNotIn(
                    "radar.tid.expand",
                    self.executor._last_intent_candidate_ids,
                )

    def test_textual_menu_context_can_resolve_a_numbered_input_option(self):
        self.assertEqual(
            self.executor._resolve_menu_action("manual enter WPT 1"),
            "navigation.manual_enter.wpt1",
        )

    def test_low_confidence_garbled_transcript_does_not_open_tid_wcs_menu(self):
        self.assertIsNone(
            self.executor._resolve_menu_action(
                "minutes near and su disclosure coil short baby"
            )
        )

    def test_unrelated_test_transcript_does_not_select_radio_test_mode(self):
        action_id = self.executor._resolve_menu_action("test the spot")

        self.assertIsNone(action_id)
        self.assertNotIn(
            "radio.arc_182.select_mode.mode_test",
            self.executor._last_intent_candidate_ids,
        )

    def test_explicit_radio_mode_test_command_is_preserved(self):
        action_id = self.executor._resolve_menu_action("radio mode test")

        self.assertEqual(
            action_id,
            "radio.arc_182.select_mode.mode_test",
        )

    def test_reordered_command_keywords_resolve_to_the_same_action(self):
        commands = {
            "fuel external drop tank jettison": (
                "radar.wvr.jettison_drop_tanks"
            ),
            "radio use guard": "radio.arc_182.use_guard",
        }

        for transcript, action_id in commands.items():
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.executor._resolve_menu_action(transcript),
                    action_id,
                )

    def test_target_aspect_nose_resolves_when_transcribed_as_notes(self):
        self.assertEqual(
            self.executor._resolve_menu_action(
                "Jester radar target aspect notes"
            ),
            "radar.settings.target_aspect.nose",
        )

    def test_crew_contract_menu_contains_state_and_toggle_actions(self):
        expected_actions = {
            "utility.crew_contract.active_toggle": (
                [8, 1],
                "set inactive",
                "enable jester",
            ),
            "utility.crew_contract.talking_toggle": (
                [8, 2],
                "set no talking",
                "set talking",
            ),
            "utility.crew_contract.eject_mode_toggle": (
                [8, 3],
                "set eject both",
                "set eject rio only",
            ),
            "utility.crew_contract.landing_callouts_toggle": (
                [8, 4],
                "disable landing callouts",
                "enable landing callouts",
            ),
            "utility.crew_contract.auto_expand_toggle": (
                [8, 5],
                "enable auto expand",
                "disable auto expand",
            ),
            "utility.crew_contract.auto_vid_toggle": (
                [8, 6],
                "disable auto vid",
                "enable auto vid",
            ),
            "utility.crew_contract.no_reply_bandit_toggle": (
                [8, 7],
                "treat no reply as bandit",
                "treat no reply as bogey",
            ),
        }

        for action_id, (route, visible_intent, blocked_intent) in expected_actions.items():
            with self.subTest(action_id=action_id):
                action = self.executor.menu_actions[action_id]
                self.assertEqual(action["route"], route)
                self.assertIn(visible_intent, action["intent_synonyms"])
                self.assertIn(
                    action_id,
                    {
                        candidate_id
                        for candidate_id, _candidate in
                        self.executor._retrieve_local_intent_candidates(
                            visible_intent
                        )
                    },
                )
                expected_blocked_action = (
                    None
                    if action_id == "utility.crew_contract.active_toggle"
                    else action_id
                )
                self.assertEqual(
                    self.executor._resolve_menu_action(blocked_intent),
                    expected_blocked_action,
                )

        active_options = {
            action_id
            for action_id, action in self.executor.menu_actions.items()
            if action["route"][:1] == [8] and len(action["route"]) == 2
        }
        self.assertEqual(active_options, set(expected_actions))
        self.executor.menu_states["jester_active_status"] = "inactive"
        (
            self.executor.menu_actions,
            self.executor.menu_action_ids_by_label,
        ) = self.executor._load_menu_actions()
        inactive_root_options = {
            action_id
            for action_id, action in self.executor.menu_actions.items()
            if len(action["route"]) == 1
        }
        self.assertEqual(
            inactive_root_options,
            {"utility.crew_contract.enable"},
        )
        self.assertEqual(
            set(self.executor.menu_actions),
            {"utility.crew_contract.enable"},
        )
        self.assertEqual(
            self.executor.menu_actions[
                "utility.crew_contract.enable"
            ]["label"],
            "enable",
        )
        self.assertIn(
            "utility.crew_contract.enable",
            {
                action_id
                for action_id, _action in self.executor._retrieve_local_intent_candidates(
                    "enable jester"
                )
            },
        )

    def test_crew_contract_transitions_refresh_state_driven_menu(self):
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        self.assertEqual(
            self.executor._resolve_menu_action("set talking"),
            "utility.crew_contract.talking_toggle",
        )
        self.assertEqual(
            self.executor._resolve_menu_action("set no talking"),
            "utility.crew_contract.talking_toggle",
        )

        with patch("jester_actions.time.sleep"):
            self.executor._navigate_to_menu_action(
                "utility.crew_contract.talking_toggle"
            )
            self.assertEqual(
                self.executor.menu_states["crew_contract_talking"],
                "SET_TALKING",
            )
            self.assertEqual(
                self.executor.menu_actions[
                    "utility.crew_contract.talking_toggle"
                ]["label"],
                "set talking",
            )
            self.assertEqual(
                self.executor._resolve_menu_action("set no talking"),
                "utility.crew_contract.talking_toggle",
            )
            self.assertEqual(
                self.executor._resolve_menu_action("set talking"),
                "utility.crew_contract.talking_toggle",
            )
            self.assertIn(
                "utility.crew_contract.talking_toggle",
                {
                    action_id
                    for action_id, _action in
                    self.executor._retrieve_local_intent_candidates(
                        "set talking"
                    )
                },
            )

            self.executor._navigate_to_menu_action(
                "utility.crew_contract.active_toggle"
            )
            self.assertEqual(
                self.executor.menu_states["jester_active_status"],
                "inactive",
            )
            inactive_root_options = {
                action_id
                for action_id, action in self.executor.menu_actions.items()
                if len(action["route"]) == 1
            }
            self.assertEqual(
                inactive_root_options,
                {"utility.crew_contract.enable"},
            )
            self.assertEqual(
                set(self.executor.menu_actions),
                {"utility.crew_contract.enable"},
            )
            self.assertEqual(
                self.executor.menu_actions[
                    "utility.crew_contract.enable"
                ]["label"],
                "enable",
            )

            self.executor._navigate_to_menu_action(
                "utility.crew_contract.enable"
            )

        self.assertEqual(
            self.executor.menu_states["jester_active_status"],
            "active",
        )
        self.assertIn(
            "utility.crew_contract.talking_toggle",
            self.executor.menu_actions,
        )
        self.assertEqual(
            sent_keys,
            [
                "CLOSE",
                "MENU",
                "MENU",
                "SLOT_8",
                "SLOT_2",
                "CLOSE",
                "MENU",
                "MENU",
                "SLOT_8",
                "SLOT_1",
                "CLOSE",
                "MENU",
                "MENU",
                "SLOT_1",
            ],
        )

    def test_crew_contract_toggles_update_the_visible_option(self):
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        self.executor.send_dcs_key = lambda _key: True
        cases = (
            (
                "utility.crew_contract.talking_toggle",
                "set talking",
            ),
            (
                "utility.crew_contract.eject_mode_toggle",
                "set eject rio only",
            ),
            (
                "utility.crew_contract.landing_callouts_toggle",
                "enable landing callouts",
            ),
            (
                "utility.crew_contract.auto_expand_toggle",
                "disable auto expand",
            ),
            (
                "utility.crew_contract.auto_vid_toggle",
                "enable auto vid",
            ),
            (
                "utility.crew_contract.no_reply_bandit_toggle",
                "treat no reply as bogey",
            ),
        )

        with patch("jester_actions.time.sleep"):
            for action_id, next_label in cases:
                with self.subTest(action_id=action_id):
                    self.executor.menu_states = dict(
                        DCSActionExecutor.INITIAL_MENU_STATES
                    )
                    (
                        self.executor.menu_actions,
                        self.executor.menu_action_ids_by_label,
                    ) = self.executor._load_menu_actions()
                    self.executor._navigate_to_menu_action(action_id)
                    self.assertEqual(
                        self.executor.menu_actions[action_id]["label"],
                        next_label,
                    )

    def test_equivalent_relative_heading_prefers_bound_slot(self):
        canonical = "navigation.grid.heading_relative.plus_180"
        alternate = canonical + "_alt"
        for bindings, expected in (
            ({"1": "SLOT_1", "5": "SLOT_5"}, canonical),
            ({"5": "SLOT_5"}, alternate),
        ):
            with self.subTest(bindings=bindings):
                self.executor.dcs_keys = bindings
                self.executor.current_menu_route = None
                self.assertEqual(
                    self.executor._resolve_menu_action(
                        "grid heading relative plus 180 degrees"
                    ),
                    expected,
                )
                self.assertEqual(
                    self.executor._resolve_explicit_leaf_selection(
                        "grid heading relative plus 180 degrees"
                    ),
                    expected,
                )
                self.executor.current_menu_route = [5, 6, 4]
                self.assertEqual(
                    self.executor._resolve_current_menu_option("plus 180 degrees"),
                    expected,
                )
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                self.assertTrue(self.executor._select_current_submenu_action(
                    expected, "plus 180 degrees"
                ))
                self.assertEqual(sent, [bindings[str(
                    self.executor.menu_actions[expected]["route"][-1]
                )]])

        self.executor.dcs_keys = {}
        self.executor.current_menu_route = [5, 6, 4]
        selected = self.executor._resolve_current_menu_option("plus 180 degrees")
        self.assertEqual(selected, canonical)
        self.executor.send_dcs_key = lambda _key: self.fail("unbound slot was sent")
        self.assertFalse(
            self.executor._select_current_submenu_action(selected, "plus 180 degrees")
        )
        self.executor.current_menu_route = None
        self.assertIsNone(self.executor._resolve_menu_action("180 degrees"))
        self.assertEqual(
            self.executor._resolve_menu_action("grid heading absolute 180 degrees"),
            "navigation.grid.heading_absolute.180",
        )

    def test_equivalent_heading_llm_only_receives_preferred_available_candidate(self):
        canonical = "navigation.grid.heading_relative.plus_180"
        alternate = canonical + "_alt"
        for bindings, expected, excluded in (
            ({"1": "SLOT_1", "5": "SLOT_5"}, canonical, alternate),
            ({"5": "SLOT_5"}, alternate, canonical),
        ):
            with self.subTest(bindings=bindings):
                self.executor.dcs_keys = bindings
                response = json.dumps({
                    "message": {"content": json.dumps({"action_id": expected})}
                }).encode("utf-8")
                with patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[
                        io.BytesIO(response),
                        ollama_response({"verdict": "match"}),
                    ],
                ) as urlopen:
                    self.assertEqual(
                        self.executor._resolve_menu_intent_with_llm(
                            "grid heading relative plus 180 degrees"
                        ),
                        expected,
                    )
                payload = json.loads(urlopen.call_args_list[0].args[0].data)
                options = json.loads(payload["messages"][1]["content"])[
                    "allowed_actions"
                ]
                ids = {option["action_id"] for option in options}
                self.assertIn(expected, ids)
                self.assertNotIn(excluded, ids)
                self.assertNotIn(excluded, payload["format"]["properties"][
                    "action_id"
                ]["enum"])

    def test_crew_contract_current_submenu_selection_advances_state(self):
        self.executor.current_menu_route = [8]
        self.executor.dcs_keys = {
            "2": "SLOT_2",
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        selected = self.executor._select_current_submenu_action(
            "utility.crew_contract.talking_toggle",
            "set no talking",
        )

        self.assertTrue(selected)
        self.assertEqual(sent_keys, ["SLOT_2"])
        self.assertEqual(
            self.executor.menu_states["crew_contract_talking"],
            "SET_TALKING",
        )
        self.assertEqual(
            self.executor.menu_actions[
                "utility.crew_contract.talking_toggle"
            ]["label"],
            "set talking",
        )

    def test_air_to_ground_weapons_menu_routes_and_slots(self):
        expected = {
            "weapons.root": [5],
            "weapons.air_to_ground": [5, 1],
            "weapons.air_to_ground.select_ordnance": [5, 1, 1],
            "weapons.air_to_ground.bomb_delivery_mode.cmp_tgt": [5, 1, 2, 1],
            "weapons.air_to_ground.bomb_delivery_mode.cmp_plt": [5, 1, 2, 2],
            "weapons.air_to_ground.bomb_delivery_mode.cmp_ip": [5, 1, 2, 3],
            "weapons.air_to_ground.bomb_delivery_mode.man": [5, 1, 2, 4],
            "weapons.air_to_ground.pairs_toggle": [5, 1, 3],
            "weapons.air_to_ground.mechanical_fuze": [5, 1, 4],
            "weapons.air_to_ground.ripple_settings": [5, 1, 5],
            "weapons.air_to_ground.ripple_quantity.step": [5, 1, 5, 1, 1],
            "weapons.air_to_ground.ripple_quantity.28": [5, 1, 5, 1, 8],
            "weapons.air_to_ground.jettison_selected": [5, 1, 5, 6],
            "weapons.air_to_ground.select_stations.1b_8b": [5, 1, 5, 7, 1],
            "weapons.air_to_ground.select_stations.4_5": [5, 1, 5, 7, 5],
            "weapons.air_to_ground.utilities": [5, 1, 5, 8],
        }

        for action_id, route in expected.items():
            with self.subTest(action_id=action_id):
                self.assertEqual(
                    self.executor.menu_actions[action_id]["route"],
                    route,
                )

        self.assertEqual(
            self.executor.menu_actions[
                "weapons.air_to_ground.select_ordnance"
            ]["type"],
            "dynamic_list",
        )
        self.assertEqual(
            self.executor.menu_actions[
                "weapons.air_to_ground.mechanical_fuze"
            ]["type"],
            "dynamic_list",
        )
        self.assertEqual(
            self.executor.menu_actions[
                "weapons.air_to_ground.utilities"
            ]["type"],
            "dynamic_list",
        )
        self.assertEqual(
            self.executor.menu_actions[
                "weapons.air_to_ground.pairs_toggle"
            ]["toggle_label"],
            "set single",
        )

    def test_defensive_cms_rwr_menu_routes_and_slots(self):
        expected = {
            "defensive.cms_rwr": [4],
            "defensive.cms_mode": [4, 1],
            "defensive.cms_mode.auto_c_man_f": [4, 1, 1],
            "defensive.cms_mode.man_c_f": [4, 1, 2],
            "defensive.cms_mode.off": [4, 1, 3],
            "defensive.flare_mode": [4, 2],
            "defensive.flare_mode.pilot": [4, 2, 1],
            "defensive.flare_mode.normal": [4, 2, 2],
            "defensive.flare_mode.multi": [4, 2, 3],
            "defensive.chaff_program": [4, 3],
            "defensive.chaff_program.8": [4, 3, 8],
            "defensive.flare_program": [4, 4],
            "defensive.flare_program.8": [4, 4, 8],
            "defensive.cms_control_order": [4, 5],
            "defensive.cms_control_order.flare_tight": [4, 5, 6],
            "defensive.rwr_display_type": [4, 6],
            "defensive.rwr_display_type.airborne_interceptor": [4, 6, 2],
            "defensive.rwr_display_type.friendly": [4, 6, 5],
            "defensive.set_jammer_xmit": [4, 7],
        }

        for action_id, route in expected.items():
            with self.subTest(action_id=action_id):
                self.assertEqual(
                    self.executor.menu_actions[action_id]["route"],
                    route,
                )

        for action_id in (
            "defensive.cms_mode",
            "defensive.flare_mode",
            "defensive.chaff_program",
            "defensive.flare_program",
            "defensive.cms_control_order",
            "defensive.rwr_display_type",
        ):
            self.assertEqual(
                self.executor.menu_actions[action_id]["type"],
                "sub_wheel",
            )
        self.assertEqual(
            self.executor.menu_actions["defensive.set_jammer_xmit"]["type"],
            "leaf",
        )

    def test_set_tac_radio_is_resolved_by_local_intent_model(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": "radio.arc_182.tune_tac"}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                FakeResponse(),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.executor.execute_command("Jester, set TAC radio")

        request_payload = json.loads(urlopen.call_args_list[0].args[0].data)
        user_context = json.loads(request_payload["messages"][1]["content"])
        candidate_ids = {
            action["action_id"]
            for action in user_context["allowed_actions"]
        }
        self.assertIn("radio.arc_182.tune_tac", candidate_ids)
        self.assertIn("navigation.tacan.tune_tac", candidate_ids)
        self.assertLess(
            len(candidate_ids),
            len(self.executor.menu_actions),
        )
        allowed_by_id = {
            action["action_id"]: action
            for action in user_context["allowed_actions"]
        }
        self.assertIn(
            "radio > an arc 182 > tune tac",
            allowed_by_id["radio.arc_182.tune_tac"]["path"].lower(),
        )
        self.assertIn(
            "navigation > navigation > tacan > tune tac",
            allowed_by_id["navigation.tacan.tune_tac"]["path"].lower(),
        )
        self.assertTrue(
            self.executor.last_command_diagnostics["intent_model_requested"]
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radio.arc_182.tune_tac",
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["resolution_method"],
            "local_intent_model",
        )
        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_1", "SLOT_8"],
        )

    def test_local_intent_model_retrieves_drop_tank_for_semantic_paraphrase(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        self.executor.send_dcs_key = lambda _key: True
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": None}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch(
            "jester_actions.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as urlopen:
            self.executor.execute_command("Jester, drop the oil tank")

        payload = json.loads(urlopen.call_args.args[0].data)
        user_context = json.loads(payload["messages"][1]["content"])
        allowed_ids = {
            action["action_id"]
            for action in user_context["allowed_actions"]
        }
        self.assertIn("radar.wvr.jettison_drop_tanks", allowed_ids)
        self.assertNotIn("radar.wvr.jettison_drop_tanks.bvr_menu", allowed_ids)
        self.assertLess(
            len(allowed_ids),
            len(self.executor.menu_actions),
        )
        allowed_by_id = {
            action["action_id"]: action
            for action in user_context["allowed_actions"]
        }
        self.assertIn(
            "drop tank",
            allowed_by_id["radar.wvr.jettison_drop_tanks"]["intent_synonyms"],
        )
        system_prompt = payload["messages"][0]["content"]
        self.assertIn(
            "matches a synonym for exactly one retrieved action",
            system_prompt,
        )
        self.assertEqual(
            set(payload["format"]["properties"]),
            {"action_id"},
        )
        self.assertTrue(
            self.executor.last_command_diagnostics["intent_model_requested"]
        )

    def test_model_selection_rejects_unsupported_transcript_qualifiers(self):
        response_body = json.dumps({
            "message": {
                "content": json.dumps({"action_id": "radar.wvr.jettison_drop_tanks"})
            }
        }).encode("utf-8")
        for transcript, expected in (
            ("Jester, drop the oil tank", None),
            ("Jester, drop the fuel tank", "radar.wvr.jettison_drop_tanks"),
        ):
            verdict = "match" if expected else "mismatch"
            with self.subTest(transcript=transcript), patch(
                "jester_actions.urllib.request.urlopen",
                side_effect=[
                    io.BytesIO(response_body),
                    ollama_response({"verdict": verdict}),
                ],
            ):
                self.assertEqual(
                    self.executor._resolve_menu_intent_with_llm(transcript),
                    expected,
                )

    def test_model_verification_is_a_separate_check_of_the_selected_action(self):
        action_id = "navigation.select_destination.wpt1"
        transcript = "navigate to waypoint 1 please"
        self.executor.intent_model = "test-model"
        self.executor.last_command_diagnostics = {}
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": action_id}),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.assertEqual(
                self.executor._resolve_menu_intent_with_llm(transcript), action_id
            )

        self.assertEqual(urlopen.call_count, 2)
        first, second = (
            json.loads(call.args[0].data) for call in urlopen.call_args_list
        )
        self.assertEqual(first["model"], second["model"])
        self.assertEqual(second["model"], "test-model")
        self.assertEqual(first["options"], second["options"])
        self.assertNotEqual(first["messages"][0], second["messages"][0])
        verification_input = json.loads(second["messages"][1]["content"])
        self.assertEqual(verification_input["transcript"], transcript)
        self.assertIn("select destination", verification_input["action"]["path"])
        self.assertNotIn("allowed_actions", verification_input)
        self.assertTrue(
            self.executor.last_command_diagnostics["intent_verification_requested"]
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["intent_verification_verdict"],
            "match",
        )
        self.assertGreaterEqual(
            self.executor.last_command_diagnostics[
                "intent_verification_request_seconds"
            ],
            0,
        )

    def test_verifier_rejection_or_failure_never_sends_keys(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        action_id = "navigation.select_destination.wpt1"
        for verification in (
            {"verdict": "mismatch"},
            {"verdict": "ambiguous"},
            {"verdict": "match", "extra": True},
            {"verdict": ["match"]},
            {"action_id": action_id},
            TimeoutError("verification timed out"),
        ):
            with self.subTest(verification=verification):
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                result = (
                    verification if isinstance(verification, Exception)
                    else ollama_response(verification)
                )
                with patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[ollama_response({"action_id": action_id}), result],
                ):
                    self.executor.execute_command("navigate to waypoint 1")
                self.assertEqual(sent, [])
                self.assertIsNone(
                    self.executor.last_command_diagnostics["selected_action_id"]
                )
                self.assertTrue(
                    self.executor.last_command_diagnostics[
                        "intent_verification_requested"
                    ]
                )

    def test_verifier_receives_the_active_menu_context(self):
        self.executor.current_menu_route = [5, 1]
        action_id = "navigation.select_destination.wpt1"
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": action_id}),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.assertEqual(
                self.executor._resolve_menu_intent_with_llm("waypoint 1"),
                action_id,
            )
        request = json.loads(urlopen.call_args_list[1].args[0].data)
        context = json.loads(request["messages"][1]["content"])
        self.assertIn("select destination steerpoint", context["active_menu"])

    def test_verifier_receives_command_without_the_wake_word(self):
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": "radar.wvr.jettison_drop_tanks"}),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.assertEqual(
                self.executor._resolve_menu_intent_with_llm(
                    "Jester, drop the fuel tank now"
                ),
                "radar.wvr.jettison_drop_tanks",
            )
        request = json.loads(urlopen.call_args_list[1].args[0].data)
        context = json.loads(request["messages"][1]["content"])
        self.assertEqual(context["transcript"], "drop the fuel tank now")

    def test_verified_model_action_still_requires_key_bindings(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {"menu": "MENU", "close_menu": "CLOSE"}
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": "navigation.select_destination.wpt1"}),
                ollama_response({"verdict": "match"}),
            ],
        ):
            self.executor.execute_command("navigate to waypoint 1")
        self.assertEqual(sent, [])

    def test_verification_failure_is_logged(self):
        logs = []
        self.executor._log = logs.append
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": "navigation.select_destination.wpt1"}),
                TimeoutError("verification timed out"),
            ],
        ):
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm(
                    "navigate to waypoint 1"
                )
            )
        self.assertTrue(any("verification failed" in message for message in logs))

    def test_numeric_mismatch_is_rejected_before_verification(self):
        action_id = "navigation.select_destination.wpt1"
        action = self.executor.menu_actions[action_id]
        with patch.object(
            self.executor, "_retrieve_local_intent_candidates",
            return_value=[(action_id, action)],
        ), patch(
            "jester_actions.urllib.request.urlopen",
            return_value=ollama_response({"action_id": action_id}),
        ) as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm(
                    "navigate to waypoint 2"
                )
            )
        self.assertEqual(urlopen.call_count, 1)

    def test_unsupported_model_suggestion_sends_no_keys(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        response_body = json.dumps({
            "message": {
                "content": json.dumps({"action_id": "radar.wvr.jettison_drop_tanks"})
            }
        }).encode("utf-8")
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                io.BytesIO(response_body),
                ollama_response({"verdict": "mismatch"}),
            ],
        ):
            self.executor.execute_command("Jester, drop the oil tank")
        self.assertEqual(sent, [])
        self.assertIsNone(self.executor.last_command_diagnostics["selected_action_id"])

    def test_unmatched_phrase_does_not_send_irrelevant_full_menu_to_llm(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        self.executor.send_dcs_key = lambda _key: True
        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.executor.execute_command("unrelated phrase with no menu terms")

        urlopen.assert_not_called()
        self.assertFalse(
            self.executor.last_command_diagnostics["intent_model_requested"]
        )

    def test_local_intent_requires_action_specific_evidence(self):
        for transcript in (
            "Jester Toontuck Radio",
            "Jester, TWS radio",
        ):
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.executor._retrieve_local_intent_candidates(
                        transcript
                    ),
                    [],
                )

        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm(
                    "Jester Toontuck Radio"
                )
            )

        urlopen.assert_not_called()
        self.assertIsNone(
            self.executor._resolve_menu_action("Jester, TWS radio")
        )
        self.assertIsNone(
            self.executor._resolve_menu_action("Jester Toontuck Radio")
        )
        self.assertEqual(
            self.executor._resolve_menu_action("Jester radio tune TAC"),
            "radio.arc_182.tune_tac",
        )

        for transcript in (
            "Jester radio tune TAC",
            "Just a radio tuned TAC",
            "Jester radio TUNETAC",
            "Jester set Data Link host",
        ):
            with self.subTest(transcript=transcript):
                candidate_ids = {
                    action_id
                    for action_id, _action
                    in self.executor._retrieve_local_intent_candidates(
                        transcript
                    )
                }
                expected_action_id = (
                    "radio.datalink.set_host"
                    if "host" in transcript.lower()
                    else "radio.arc_182.tune_tac"
                )
                self.assertIn(expected_action_id, candidate_ids)

    def test_acronym_aliases_retrieve_specific_wheel_actions(self):
        for transcript, expected_id in (
            ("TWS auto", "radar.settings.tws_auto"),
            ("T W S manual", "radar.settings.tws_manual"),
            ("RWS mode", "radar.settings.range_while_search"),
            ("HRWS", "radar.wvr.hot_rws"),
            ("hot range while search", "radar.wvr.hot_rws"),
            ("tactical information display range 50", "radar.tid_range.50_nm"),
            ("expand tactical information display", "radar.tid.expand"),
            ("radar warning receiver display unknown", "defensive.rwr_display_type.unknown"),
            ("enable navigation grid", "navigation.grid.enable"),
            ("within visual range hot RWS", "radar.wvr.hot_rws"),
            ("beyond visual range first track while scan target", "radar.stt.first_tws_target"),
            ("identification friend or foe mode 4a", "radar.iff.interrogator_mode.4a"),
        ):
            with self.subTest(transcript=transcript):
                candidates = {
                    action_id for action_id, _ in
                    self.executor._retrieve_local_intent_candidates(transcript)
                }
                self.assertIn(expected_id, candidates)

    def test_single_countermeasure_quantity_reaches_verified_wheel_route(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        for transcript, action_id, slot in (
            ("Jester eject one chaff", "defensive.cms_control_order.chaff_single", 2),
            ("Jester eject 1 flare please", "defensive.cms_control_order.flare_single", 5),
        ):
            with self.subTest(transcript=transcript):
                candidates = dict(
                    self.executor._retrieve_local_intent_candidates(transcript)
                )
                self.assertIn(action_id, candidates)
                self.assertIsNone(self.executor._resolve_menu_action(transcript))
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                with patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[
                        ollama_response({"action_id": action_id}),
                        ollama_response({"verdict": "match"}),
                    ],
                ) as urlopen, patch("jester_actions.time.sleep"):
                    self.executor.execute_command(transcript)
                self.assertEqual(urlopen.call_count, 2)
                selector = json.loads(urlopen.call_args_list[0].args[0].data)
                verifier = json.loads(urlopen.call_args_list[1].args[0].data)
                self.assertEqual(
                    selector["format"]["properties"]["action_id"]["enum"],
                    [action_id, None],
                )
                selector_context = json.loads(selector["messages"][1]["content"])
                verifier_context = json.loads(verifier["messages"][1]["content"])
                self.assertIn(
                    "1",
                    selector_context["transcript"],
                )
                self.assertIn(
                    "1",
                    verifier_context["transcript"],
                )
                self.assertEqual(selector_context["recognized_quantity"], {"1": "single"})
                self.assertEqual(verifier_context["recognized_quantity"], {"1": "single"})
                self.assertEqual(sent, [
                    "CLOSE", "MENU", "MENU", "SLOT_4", "SLOT_5", f"SLOT_{slot}",
                ])
                self.assertEqual(
                    self.executor.last_command_diagnostics["resolution_method"],
                    "local_intent_model",
                )

    def test_single_countermeasure_quantity_does_not_authorize_other_values(self):
        for transcript in (
            "Jester eject two chaff",
            "Jester eject one chaff and one flare",
            "Jester do not eject one chaff",
        ):
            with self.subTest(transcript=transcript), patch(
                "jester_actions.urllib.request.urlopen",
                return_value=ollama_response({
                    "action_id": "defensive.cms_control_order.chaff_single",
                }),
            ):
                self.assertIsNone(
                    self.executor._resolve_menu_intent_with_llm(transcript)
                )
                self.assertIsNone(self.executor._resolve_menu_action(transcript))

        for wrong_action in (
            "defensive.cms_control_order.flare_single",
            "defensive.cms_control_order.chaff_program",
        ):
            with self.subTest(wrong_action=wrong_action), patch(
                "jester_actions.urllib.request.urlopen",
                return_value=ollama_response({"action_id": wrong_action}),
            ) as urlopen:
                self.assertIsNone(
                    self.executor._resolve_menu_intent_with_llm("Jester eject one chaff")
                )
                self.assertEqual(urlopen.call_count, 1)

        action_id = "defensive.cms_control_order.chaff_single"
        for transcript in ("eject two chaff", "eject one flare"):
            with self.subTest(transcript=transcript), patch.object(
                self.executor, "_retrieve_local_intent_candidates",
                return_value=[(action_id, self.executor.menu_actions[action_id])],
            ), patch(
                "jester_actions.urllib.request.urlopen",
                return_value=ollama_response({"action_id": action_id}),
            ) as urlopen:
                self.assertIsNone(
                    self.executor._resolve_menu_intent_with_llm(transcript)
                )
                self.assertEqual(urlopen.call_count, 1)
                if transcript == "eject two chaff":
                    selector = json.loads(urlopen.call_args.args[0].data)
                    context = json.loads(selector["messages"][1]["content"])
                    self.assertNotIn("recognized_quantity", context)

    def test_single_countermeasure_quantity_requires_verifier_approval(self):
        with patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({
                    "action_id": "defensive.cms_control_order.chaff_single",
                }),
                ollama_response({"verdict": "ambiguous"}),
            ],
        ) as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm("Jester eject one chaff")
            )
        self.assertEqual(urlopen.call_count, 2)

    def test_radar_mode_aliases_do_not_guess_or_drop_qualifiers(self):
        for transcript, forbidden_ids in (
            ("TWS auto", {"radar.settings.auto", "radar.settings.tws_manual"}),
            ("TWS manual", {"radar.settings.auto", "radar.settings.tws_auto"}),
            ("TWS", {"radar.settings.tws_manual"}),
            ("RWS", {"radar.wvr.hot_rws"}),
            ("HRWS", {"radar.settings.range_while_search"}),
            ("range while search auto", {
                "radar.settings.auto", "radar.settings.range_while_search",
                "radar.wvr.hot_rws",
            }),
        ):
            with self.subTest(transcript=transcript):
                candidates = {
                    action_id for action_id, _ in
                    self.executor._retrieve_local_intent_candidates(transcript)
                }
                self.assertFalse(candidates & forbidden_ids)
                self.assertNotIn(
                    self.executor._resolve_menu_action(transcript), forbidden_ids
                )

    def test_hrws_mode_does_not_open_an_unrelated_select_mode_menu(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            side_effect=[
                ollama_response({"action_id": "radar.wvr.hot_rws"}),
                ollama_response({"verdict": "match"}),
            ],
        ) as urlopen:
            self.executor.execute_command(
                "select HRWS mode", allow_intent_model=False
            )
            self.assertEqual(sent, [])
            self.executor.execute_command("select HRWS mode")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.wvr.hot_rws",
        )
        self.assertEqual(sent, [
            "CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_2", "SLOT_1",
        ])

        for transcript in ("select mode", "select HRWS TACAN mode"):
            with self.subTest(transcript=transcript):
                self.assertIsNone(self.executor._resolve_explicit_submenu(transcript))

        sent.clear()
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            self.executor.execute_command("select TACAN mode")
        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "navigation.tacan.select_mode",
        )

    def test_generic_on_off_options_require_specific_context(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        self.assertNotIn(
            "radar off", self.executor.menu_actions["radar.iff.master_mode.off"]["phrases"]
        )
        self.assertNotIn(
            "radio off", self.executor.menu_actions["radio.datalink.mode_off"]["phrases"]
        )
        for transcript in ("radar off", "Jester radar off", "radio off"):
            with self.subTest(transcript=transcript):
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                self.executor.current_menu_route = None
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[
                        ollama_response({"action_id": "radar.iff.master_mode.off"}),
                        ollama_response({"verdict": "match"}),
                    ],
                ):
                    self.executor.execute_command(transcript)
                self.assertEqual(sent, [])
                self.assertIsNone(
                    self.executor.last_command_diagnostics["selected_action_id"]
                )

        action_id = "radar.iff.master_mode.off"
        with patch.object(
            self.executor, "_retrieve_local_intent_candidates",
            return_value=[(action_id, self.executor.menu_actions[action_id])],
        ), patch(
            "jester_actions.urllib.request.urlopen",
            return_value=ollama_response({"action_id": action_id}),
        ) as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm("radar off")
            )
        self.assertEqual(urlopen.call_count, 1)

        for transcript in ("IFF off", "IFF master mode off"):
            with self.subTest(transcript=transcript):
                self.executor.current_menu_route = None
                self.assertEqual(self.executor._resolve_menu_action(transcript), action_id)
        self.executor.current_menu_route = [2, 1, 8, 2]
        self.assertEqual(self.executor._resolve_menu_action("radar off"), action_id)

    def test_tws_mode_defaults_to_auto_and_honors_explicit_modes(self):
        for transcript, slot, action_id in (
            ("Jester select TWS", 2, "radar.settings.tws_auto"),
            ("choose track while scan mode", 2, "radar.settings.tws_auto"),
            ("select T W S mode", 2, "radar.settings.tws_auto"),
            ("select TWS auto mode", 2, "radar.settings.tws_auto"),
            ("select TWS manual mode", 3, "radar.settings.tws_manual"),
            ("set track while scan manual", 3, "radar.settings.tws_manual"),
        ):
            with self.subTest(transcript=transcript):
                self.setUp()
                self.executor.wheel_mapping_supported = True
                self.executor.dcs_keys = {
                    "menu": "MENU",
                    "close_menu": "CLOSE",
                    **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
                }
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen"
                ) as urlopen:
                    self.executor.execute_command(transcript)
                urlopen.assert_not_called()
                self.assertEqual(
                    self.executor.last_command_diagnostics["selected_action_id"],
                    action_id,
                )
                self.assertEqual(sent, [
                    "CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_1",
                    "SLOT_5", f"SLOT_{slot}",
                ])

    def test_tws_default_respects_active_menu_and_jester_root_navigation(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor.current_menu_route = [2, 1, 5]
        with patch("jester_actions.time.sleep"):
            self.executor.execute_command("select TWS mode")
            self.assertEqual(sent, ["SLOT_2"])
            sent.clear()
            self.executor.current_menu_route = [2, 1, 5]
            self.executor.execute_command("Jester select TWS mode")
        self.assertEqual(sent, [
            "CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_1", "SLOT_5", "SLOT_2",
        ])

    def test_other_or_conflicting_tws_mode_does_not_navigate_or_infer(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor._log = logs.append
        for transcript in (
            "switch to the other TWS mode",
            "select other T W S mode",
            "change to a different track while scan mode",
            "switch to the other mode of TWS",
            "select TWS auto and manual mode",
        ):
            with self.subTest(transcript=transcript), patch(
                "jester_actions.urllib.request.urlopen"
            ) as urlopen:
                sent.clear()
                logs.clear()
                self.executor.execute_command(transcript)
                urlopen.assert_not_called()
                self.assertEqual(sent, [])
                self.assertIsNone(
                    self.executor.last_command_diagnostics["selected_action_id"]
                )
                self.assertTrue(any("suppressed" in log.lower() for log in logs))

    def test_unspecified_radar_auto_does_not_navigate_or_infer(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor._log = logs.append
        for transcript in ("Jester radar auto", "set radar auto mode"):
            with self.subTest(transcript=transcript):
                sent.clear()
                logs.clear()
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[
                        ollama_response({"action_id": "radar.settings.auto"}),
                        ollama_response({"verdict": "match"}),
                    ],
                ) as urlopen:
                    self.executor.execute_command(transcript)
                urlopen.assert_not_called()
                self.assertEqual(sent, [])
                self.assertIsNone(
                    self.executor.last_command_diagnostics["selected_action_id"]
                )
                self.assertTrue(any("suppressed" in log.lower() for log in logs))

    def test_radar_auto_can_use_unambiguous_active_menu_context(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {"1": "SLOT_1"}
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        for route, action_id in (
            ([2, 1, 4], "radar.tid_range.auto"),
            ([2, 1, 5], "radar.settings.auto"),
        ):
            with self.subTest(route=route):
                sent.clear()
                self.executor.current_menu_route = route
                with patch("jester_actions.urllib.request.urlopen") as urlopen:
                    self.executor.execute_command("radar auto")
                urlopen.assert_not_called()
                self.assertEqual(sent, ["SLOT_1"])
                self.assertEqual(
                    self.executor.last_command_diagnostics["selected_action_id"],
                    action_id,
                )

        sent.clear()
        self.executor.current_menu_route = [2, 1, 4]
        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.executor.execute_command("Jester radar auto")
        urlopen.assert_not_called()
        self.assertEqual(sent, [])
        self.assertEqual(self.executor.current_menu_route, [2, 1, 4])

    def test_model_cannot_select_an_excluded_radar_mode(self):
        for transcript, wrong_action in (
            ("TWS auto", "radar.settings.auto"),
            ("TWS auto", "radar.settings.tws_manual"),
            ("RWS", "radar.wvr.hot_rws"),
            ("HRWS", "radar.settings.range_while_search"),
        ):
            with self.subTest(transcript=transcript, wrong_action=wrong_action), patch(
                "jester_actions.urllib.request.urlopen",
                return_value=ollama_response({"action_id": wrong_action}),
            ) as urlopen:
                self.assertIsNone(
                    self.executor._resolve_menu_intent_with_llm(transcript)
                )
                self.assertEqual(urlopen.call_count, 1)

    def test_acronym_aliases_reach_both_model_passes(self):
        for transcript, action_id, acronym in (
            ("TWS auto", "radar.settings.tws_auto", "TWS"),
            ("RWS mode", "radar.settings.range_while_search", "RWS"),
            ("HRWS", "radar.wvr.hot_rws", "HRWS"),
            ("expand tactical information display", "radar.tid.expand", "TID"),
        ):
            with self.subTest(transcript=transcript), patch(
                "jester_actions.urllib.request.urlopen",
                side_effect=[
                    ollama_response({"action_id": action_id}),
                    ollama_response({"verdict": "match"}),
                ],
            ) as urlopen:
                self.assertEqual(
                    self.executor._resolve_menu_intent_with_llm(transcript),
                    action_id,
                )
                self.assertEqual(urlopen.call_count, 2)
                for call in urlopen.call_args_list:
                    payload = json.loads(call.args[0].data)
                    context = json.loads(payload["messages"][1]["content"])
                    self.assertIn(acronym, context["recognized_acronyms"])

    def test_acronym_commands_execute_only_the_selected_wheel_route(self):
        for transcript, action_id in (
            ("Jester TWS auto", "radar.settings.tws_auto"),
            ("Jester RWS mode", "radar.settings.range_while_search"),
            ("Jester HRWS", "radar.wvr.hot_rws"),
        ):
            with self.subTest(transcript=transcript):
                self.setUp()
                self.executor.wheel_mapping_supported = True
                self.executor.dcs_keys = {
                    "menu": "MENU",
                    "close_menu": "CLOSE",
                    **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
                }
                sent = []
                self.executor.send_dcs_key = lambda key: sent.append(key) or True
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen",
                    side_effect=[
                        ollama_response({"action_id": action_id}),
                        ollama_response({"verdict": "match"}),
                    ],
                ):
                    self.executor.execute_command(transcript)
                self.assertEqual(
                    self.executor.last_command_diagnostics["selected_action_id"],
                    action_id,
                )
                self.assertEqual(
                    sent,
                    ["CLOSE", "MENU", "MENU"] + [
                        f"SLOT_{slot}"
                        for slot in self.executor.menu_actions[action_id]["route"]
                    ],
                )

    def test_distinct_stt_modes_have_distinct_retrieval_tokens(self):
        normalize = self.executor._normalize_local_intent_acronyms
        self.assertEqual(normalize("single target track"), "stt")
        for transcript in ("P-STT", "pulse single target track", "P S T T"):
            self.assertEqual(normalize(transcript), "pstt")
        for transcript in (
            "PD-STT", "P D S T T", "pulse doppler single target track",
        ):
            self.assertEqual(normalize(transcript), "pdstt")

    def test_recognition_retry_requires_command_evidence(self):
        for transcript in (
            "Jester",
            "Jester, radio",
            "Jester, TWS radio",
            "Jester salute",
            "Jester Toontuck Radio",
        ):
            with self.subTest(transcript=transcript):
                self.assertFalse(
                    self.executor.has_recognition_retry_evidence(transcript)
                )

        for transcript in (
            "Jester radio tune TAC",
            "tatapo salute",
            "catapult salute to launch",
        ):
            with self.subTest(transcript=transcript):
                self.assertTrue(
                    self.executor.has_recognition_retry_evidence(transcript)
                )

    def test_disabling_llm_fallback_keeps_strict_phrase_matching(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        self.executor.update_llm_intent_fallback(False)

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            self.executor.execute_command("Jester, tune TAC radio")

        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radio.arc_182.tune_tac",
        )
        self.assertFalse(
            self.executor.last_command_diagnostics["intent_model_requested"]
        )
        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_1", "SLOT_8"],
        )

    def test_configured_model_is_used_for_menu_and_catapult_requests(self):
        self.executor.intent_model = "hf.co/example/jester-gguf:Q4_K_M"
        response_body = json.dumps(
            {"message": {"content": json.dumps({"action_id": None})}}
        ).encode("utf-8")
        for resolve, transcript in (
            (self.executor._resolve_menu_intent_with_llm, "Jester, set TAC radio"),
            (self.executor._resolve_catapult_command_with_llm, "catapult launch salute"),
        ):
            with self.subTest(transcript=transcript), patch(
                "jester_actions.urllib.request.urlopen",
                return_value=io.BytesIO(response_body),
            ) as urlopen:
                self.assertIsNone(resolve(transcript))
                payload = json.loads(urlopen.call_args.args[0].data)
                self.assertEqual(payload["model"], self.executor.intent_model)

    def test_model_selection_change_does_not_change_inflight_verifier(self):
        self.executor.intent_model = "first-model"
        action_id = "defensive.cms_control_order.chaff_single"
        models_used = []

        def respond(request, timeout):
            payload = json.loads(request.data)
            models_used.append(payload["model"])
            if len(models_used) == 1:
                self.executor.update_intent_model("second-model")
                return ollama_response({"action_id": action_id})
            return ollama_response({"verdict": "match"})

        with patch("jester_actions.urllib.request.urlopen", side_effect=respond):
            self.assertEqual(
                self.executor._resolve_menu_intent_with_llm("Jester eject one chaff"),
                action_id,
            )
        self.assertEqual(models_used, ["first-model", "first-model"])
        self.assertEqual(self.executor.intent_model, "second-model")

    def test_disabling_llm_fallback_blocks_ambiguous_intent_request(self):
        self.executor.update_llm_intent_fallback(False)

        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm(
                    "Jester, set TAC radio"
                )
            )

        urlopen.assert_not_called()

    def test_jester_drop_tank_selects_canonical_jettison_action(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            self.executor.execute_command("Jester Drop Tank")

        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.wvr.jettison_drop_tanks",
        )
        self.assertIn(
            self.executor.last_command_diagnostics["resolution_method"],
            {
                "exact_intent_synonym",
                "exact_unordered_menu_phrase",
            },
        )
        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_2", "SLOT_2"],
        )

    def test_within_visual_range_phrase_routes_to_wvr_menu(self):
        teleport = self.executor.menu_actions["radar.within_visual_range"]

        self.assertEqual(teleport["route"], [2, 1, 6])
        self.assertEqual(teleport["target_route"], [2, 2])
        self.assertNotIn(
            "radar.wvr.jettison_drop_tanks.bvr_menu",
            self.executor.menu_actions,
        )
        self.assertNotIn(
            "radar.wvr.hot_rws.bvr_menu",
            self.executor.menu_actions,
        )

        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen"
        ) as urlopen:
            self.executor.execute_command("Jester within visual range")

        urlopen.assert_not_called()
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.air_to_air.within_visual_range",
        )
        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_2"],
        )
        self.assertEqual(self.executor.current_menu_route, [2, 2])

    def test_ambiguous_tune_tac_is_left_unresolved_by_local_model(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": None}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch("jester_actions.time.sleep"), patch(
            "jester_actions.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as urlopen:
            self.executor.execute_command("Jester, tune TAC")

        allowed_ids = {
            action_id for action_id, _action
            in self.executor._retrieve_local_intent_candidates("Jester, tune TAC")
        }
        self.assertIn("radio.arc_182.tune_tac", allowed_ids)
        self.assertIn("navigation.tacan.tune_tac", allowed_ids)
        urlopen.assert_not_called()
        self.assertIsNone(
            self.executor.last_command_diagnostics["selected_action_id"]
        )
        self.assertEqual(sent_keys, [])

    def test_ambiguous_waypoint_at_root_is_not_guessed(self):
        with patch("jester_actions.urllib.request.urlopen") as urlopen:
            self.assertIsNone(
                self.executor._resolve_menu_intent_with_llm("waypoint 1")
            )
        urlopen.assert_not_called()

    def test_faster_whisper_jester_prefix_variants_are_corrected(self):
        for transcript in (
            "testa set data link host",
            "test a set data link host",
            "just a set data link host",
        ):
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    self.executor._apply_voice_vocabulary(transcript),
                    "jester set data link host",
                )

    def test_hot_lws_transcript_is_corrected_to_hot_rws(self):
        self.assertEqual(
            self.executor._apply_voice_vocabulary("Jester, hot LWS"),
            "jester hot rws",
        )

    def test_spelled_command_acronyms_are_normalized_without_joining_other_letters(self):
        for acronym in (
            "atc", "bvr", "cms", "cmp", "iff", "plt", "rio", "rwr",
            "rws", "stt", "tac", "tgt", "tid", "tws", "vid", "wcs",
            "wpt", "wvr",
        ):
            with self.subTest(acronym=acronym):
                spelled = " ".join(acronym)
                self.assertEqual(
                    self.executor._normalize_menu_phrase(f"Jester {spelled}"),
                    f"jester {acronym}",
                )
        self.assertEqual(
            self.executor._normalize_menu_phrase("Jester x y z"),
            "jester x y z",
        )
        self.assertEqual(
            self.executor._normalize_menu_phrase("Jester P S T T radar"),
            self.executor._normalize_menu_phrase("Jester P-STT radar"),
        )
        self.assertEqual(
            self.executor._normalize_menu_phrase("T A C A N and N A V G R I D"),
            "tacan and navgrid",
        )

    def test_spelled_acronyms_resolve_like_canonical_menu_commands(self):
        for spelled, canonical in (
            ("Jester hot R W S", "Jester hot RWS"),
            ("Jester first T W S target", "Jester first TWS target"),
            ("Jester expand T I D", "Jester expand TID"),
        ):
            with self.subTest(spelled=spelled):
                action = self.executor._resolve_menu_action(canonical)
                self.assertIsNotNone(action)
                self.assertEqual(self.executor._resolve_menu_action(spelled), action)

    def test_spelled_pilot_input_acronyms_keep_exact_name_and_category_checks(self):
        self.executor.aircraft_model = "F-14B-Upgrade"
        self.executor.wheel_mapping_supported = False
        self.executor.enabled_pilot_command_categories = {"AFCS Control Panel"}
        self.executor.pilot_command_definitions = {
            "afcs pitch stabilisation on": {
                "action_id": "pilot.keyboard.afcs_pitch_stabilisation_on",
                "display_name": "AFCS Pitch Stabilisation On",
                "category": "AFCS Control Panel",
                "key": "x",
            },
        }
        sent = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True

        self.executor.execute_command("A F C S pitch stabilisation on")
        self.assertEqual(sent, ["x"])
        self.executor.enabled_pilot_command_categories.clear()
        self.executor.execute_command("A F C S pitch stabilisation on")
        self.assertEqual(sent, ["x"])

    def test_full_transcript_voice_correction_does_not_match_near_miss(self):
        self.executor.voice_vocabulary = {
            "jester drop thanks": "jester drop tanks",
        }
        self.assertEqual(
            self.executor._apply_voice_vocabulary("Jester, drop thanks"),
            "jester drop tanks",
        )
        self.assertEqual(
            self.executor._apply_voice_vocabulary("Jester, drop thank"),
            "jester drop thank",
        )

    def test_voice_correction_editor_saves_updates_and_removes_immediately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice_exceptions.json"
            original = {
                "_comment": "Keep this metadata",
                "words": {"radar": ["read the", "reader"], "unused": []},
            }
            path.write_text(json.dumps(original), encoding="utf-8")
            self.executor.voice_exceptions_path = path
            self.executor.voice_vocabulary = self.executor._load_voice_vocabulary()

            self.executor.save_voice_correction("Seller autonounce", "select ordnance")
            self.assertEqual(
                self.executor._apply_voice_vocabulary("air to ground seller autonounce"),
                "air to ground select ordnance",
            )
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["_comment"], original["_comment"])
            self.assertEqual(data["words"]["radar"], ["read the", "reader"])
            self.assertEqual(data["words"]["unused"], [])
            self.assertIn(
                ("Seller autonounce", "select ordnance"),
                self.executor.list_voice_corrections(),
            )

            self.executor.save_voice_correction("seller autonounce", "select weapons")
            self.assertEqual(
                self.executor._apply_voice_vocabulary("seller autonounce"),
                "select weapons",
            )
            self.assertEqual(
                self.executor._load_voice_vocabulary()["seller autonounce"],
                "select weapons",
            )
            self.executor.delete_voice_correction("SELLER AUTONOUNCE")
            self.assertEqual(
                self.executor._apply_voice_vocabulary("seller autonounce"),
                "seller autonounce",
            )
            self.assertNotIn("select weapons", json.loads(
                path.read_text(encoding="utf-8")
            )["words"])

    def test_voice_correction_editor_rejects_bad_input_without_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice_exceptions.json"
            path.write_text('{"words": {"radar": ["read the"]}}', encoding="utf-8")
            self.executor.voice_exceptions_path = path
            self.executor.voice_vocabulary = self.executor._load_voice_vocabulary()
            before = path.read_text(encoding="utf-8")
            for recognized, intended in (("", "radar"), ("read the", ""), ("RADAR", "radar")):
                with self.subTest(recognized=recognized, intended=intended):
                    with self.assertRaises(ValueError):
                        self.executor.save_voice_correction(recognized, intended)
            with self.assertRaisesRegex(ValueError, "not found"):
                self.executor.delete_voice_correction("not present")
            self.assertEqual(path.read_text(encoding="utf-8"), before)
            self.assertEqual(self.executor._apply_voice_vocabulary("read the"), "radar")

            with patch("jester_actions.os.replace", side_effect=OSError("disk error")):
                with self.assertRaisesRegex(OSError, "disk error"):
                    self.executor.save_voice_correction("seller", "select")
            self.assertEqual(path.read_text(encoding="utf-8"), before)
            self.assertEqual(self.executor._apply_voice_vocabulary("seller"), "seller")
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_voice_correction_editor_never_overwrites_invalid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice_exceptions.json"
            self.executor.voice_exceptions_path = path
            for invalid in (
                "{not json",
                '{"words": {"radar": ["read the"], "jester": ["READ THE"]}}',
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(invalid, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.executor.save_voice_correction("seller", "select")
                    self.assertEqual(path.read_text(encoding="utf-8"), invalid)

    def test_ambiguous_t_t_transcript_does_not_select_tacan_mode(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": None}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        with patch(
            "jester_actions.urllib.request.urlopen",
            return_value=FakeResponse(),
        ):
            self.executor._execute_command_locked("T-T")

        self.assertEqual(sent_keys, [])
        self.assertIsNone(self.executor.current_menu_route)

    def test_relative_tid_range_is_suppressed_before_menu_or_model(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent = []
        logs = []
        self.executor.send_dcs_key = lambda key: sent.append(key) or True
        self.executor._log = logs.append
        for transcript, route in (
            ("select the next higher TID range", None),
            ("TID range next lower", None),
            ("increase TID range", None),
            ("next higher tactical information display range", None),
            ("Jester T I D range down one", None),
            ("next higher range", [2, 1, 4]),
        ):
            with self.subTest(transcript=transcript):
                sent.clear()
                logs.clear()
                self.executor.current_menu_route = route
                with patch("jester_actions.time.sleep"), patch(
                    "jester_actions.urllib.request.urlopen"
                ) as urlopen:
                    self.executor.execute_command(transcript)
                urlopen.assert_not_called()
                self.assertEqual(sent, [])
                self.assertEqual(self.executor.current_menu_route, route)
                self.assertIsNone(
                    self.executor.last_command_diagnostics["selected_action_id"]
                )
                self.assertTrue(any("suppressed" in log.lower() for log in logs))

    def test_relative_tid_range_is_suppressed_before_custom_commands(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {}
        with patch.object(
            self.executor, "_resolve_custom_command",
            return_value={"display_name": "increase TID range"},
        ) as resolve_custom, patch.object(
            self.executor, "_execute_custom_command"
        ) as execute_custom:
            self.executor.execute_command("increase TID range")
        resolve_custom.assert_not_called()
        execute_custom.assert_not_called()
        self.assertIsNone(
            self.executor.last_command_diagnostics["selected_action_id"]
        )

    def test_tid_range_number_uses_exact_pilot_range_binding(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {"tid_range_50": "TID_RANGE_50"}
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        for transcript in (
            "TID range 50",
            "TID range five zero",
            "TID range 5 0",
        ):
            with self.subTest(transcript=transcript):
                sent_keys.clear()
                self.executor.execute_command(transcript)

                self.assertEqual(sent_keys, ["TID_RANGE_50"])
                self.assertIsNone(self.executor.current_menu_route)
                self.assertEqual(
                    self.executor.last_command_diagnostics[
                        "selected_action_id"
                    ],
                    "radar.tid_range.50_nm",
                )
                self.assertEqual(
                    self.executor.last_command_diagnostics[
                        "resolution_method"
                    ],
                    "exact_tid_range_number",
                )

    def test_spelled_tid_range_uses_exact_binding_and_respects_safety(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {"tid_range_100": "TID_RANGE_100"}
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        self.executor.execute_command("Jester T I D range one hundred")
        self.assertEqual(sent_keys, ["TID_RANGE_100"])
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.tid_range.100_nm",
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["resolution_method"],
            "exact_tid_range_number",
        )

        self.executor.execute_command("Jester T I D range 40")
        self.executor.execute_command("Jester T I D range 50 100")
        self.executor.wheel_mapping_supported = False
        self.executor.execute_command("Jester T I D range one hundred")
        self.assertEqual(sent_keys, ["TID_RANGE_100"])

    def test_tid_range_auto_falls_back_to_wheel_when_binding_is_missing(self):
        self.executor.wheel_mapping_supported = True
        self.executor.dcs_keys = {
            "menu": "MENU",
            "close_menu": "CLOSE",
            **{str(slot): f"SLOT_{slot}" for slot in range(1, 9)},
        }
        sent_keys = []
        self.executor.send_dcs_key = lambda key: sent_keys.append(key) or True

        with patch("jester_actions.time.sleep"):
            self.executor.execute_command("TID Range Auto")

        self.assertEqual(
            sent_keys,
            ["CLOSE", "MENU", "MENU", "SLOT_2", "SLOT_1", "SLOT_4", "SLOT_1"],
        )
        self.assertEqual(
            self.executor.last_command_diagnostics["selected_action_id"],
            "radar.tid_range.auto",
        )

    def test_tid_range_phrase_variants_resolve_exact_numbered_action(self):
        for transcript in (
            "TID range 50",
            "set TID range to 50",
            "TID range 50 NM",
            "TID range fifty",
            "TID range five zero",
            "TID range 5 0",
            "TID range one zero zero",
        ):
            with self.subTest(transcript=transcript):
                expected_action_id = (
                    "radar.tid_range.100_nm"
                    if "one zero zero" in transcript
                    else "radar.tid_range.50_nm"
                )
                self.assertEqual(
                    self.executor._resolve_menu_action(transcript),
                    expected_action_id,
                )

        for transcript in ("TID range 5 0 0", "TID range 2 5 0"):
            with self.subTest(transcript=transcript):
                self.assertIsNone(
                    self.executor._resolve_menu_action(transcript)
                )

    def test_explicit_tacan_mode_phrase_still_selects_t_r(self):
        action_id = self.executor._resolve_menu_action("TACAN mode T/R")

        self.assertEqual(action_id, "navigation.tacan.mode_tr")

    def test_ollama_cpu_toggle_controls_request_gpu_setting(self):
        response_body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action_id": None}
                    )
                }
            }
        ).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return response_body

        for cpu_only in (True, False):
            with self.subTest(cpu_only=cpu_only):
                self.executor.update_ollama_cpu_only(cpu_only)
                self.executor.last_command_diagnostics = {}
                with patch(
                    "jester_actions.urllib.request.urlopen",
                    return_value=FakeResponse(),
                ) as urlopen:
                    self.executor._resolve_menu_intent_with_llm(
                        "radio tune TAC"
                    )

                payload = json.loads(urlopen.call_args.args[0].data)
                self.assertEqual(
                    "num_gpu" in payload["options"],
                    cpu_only,
                )
                if cpu_only:
                    self.assertEqual(payload["options"]["num_gpu"], 0)
                    self.assertEqual(payload["options"]["num_thread"], 4)
                else:
                    self.assertNotIn("num_thread", payload["options"])
                self.assertTrue(
                    self.executor.last_command_diagnostics[
                        "intent_model_requested"
                    ]
                )
                self.assertGreaterEqual(
                    self.executor.last_command_diagnostics[
                        "intent_model_request_seconds"
                    ],
                    0,
                )
                self.assertEqual(
                    self.executor.last_command_diagnostics["ollama_cpu_only"],
                    cpu_only,
                )
                self.assertEqual(
                    self.executor.last_command_diagnostics["ollama_cpu_threads"],
                    4 if cpu_only else None,
                )


if __name__ == "__main__":
    unittest.main()
