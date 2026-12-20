import unittest
from queue import Queue
from threading import Event, Lock, RLock
from unittest.mock import patch

import numpy as np

import jester_voice
from audio_devices import get_input_device_aliases
from jester_voice import JesterVoiceEngine


class VoiceResourceLimitTests(unittest.TestCase):
    def _make_engine(self):
        engine = JesterVoiceEngine.__new__(JesterVoiceEngine)
        engine.backend_lock = RLock()
        engine.recognition_inference_lock = RLock()
        engine.model = None
        engine.faster_whisper_model = None
        engine.faster_whisper_device = None
        engine._faster_whisper_cpu_threads = None
        engine._faster_whisper_model_name = None
        engine._torch_thread_count = None
        engine.model_name = "small.en"
        engine.cpu_inference_threads = 4
        engine._update_status = lambda *_args: None
        engine._load_vocabulary_prompt = lambda: ""
        engine.ptt_raw_input_binding = None
        engine.ptt_raw_input_error = None
        engine._microphone_change_event = Event()
        engine._microphone_error = None
        engine.microphone_device_index = None
        engine.microphone_device_name = None
        engine.microphone_device_host_api = None
        engine.microphone_boost_db = 0
        engine.is_recording = False
        engine.audio_frames = []
        engine._audio_capture_lock = Lock()
        engine.is_ptt_active = False
        engine._ptt_pressed_at = None
        engine._ptt_tail_deadline = None
        engine._last_ptt_duration_seconds = None
        engine.get_active_binding = lambda: ""
        engine.recognition_settings_lock = RLock()
        engine.recognition_backend = "whisper_small_en"
        engine.use_whisper_prompt = True
        engine.transcription_queue = Queue()
        engine.transcript_event_queue = Queue()
        engine._last_voice_activity_state = False
        return engine

    def test_existing_thread_limit_migrates_and_separate_values_persist(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "cpu_inference_threads": 6,
                "faster_whisper_cuda_migration_done": True,
                "other_setting": "preserved",
            }), encoding="utf-8")
            app = SimpleNamespace(
                entry_ics=Mock(),
                microphone_device_index=None,
                microphone_device_name=None,
                microphone_device_host_api=None,
            )
            app.entry_ics.get.return_value = ""
            with patch.object(main, "CONFIG_DIR", Path(directory)), patch.object(
                main, "CONFIG_FILE", config
            ):
                main.JesterAssistantApp.load_ics_config(app)
                self.assertEqual(app.cpu_inference_threads, 6)
                self.assertEqual(app.ollama_cpu_threads, 6)
                self.assertFalse(app.dcs_notification_enabled)
                app.dcs_notification_enabled = True
                app.cpu_inference_threads = 8
                app.ollama_cpu_threads = 2
                main.JesterAssistantApp.save_ics_config(app)
                saved = json.loads(config.read_text(encoding="utf-8"))
                self.assertEqual(saved["cpu_inference_threads"], 8)
                self.assertEqual(saved["ollama_cpu_threads"], 2)
                self.assertEqual(saved["other_setting"], "preserved")
                self.assertTrue(saved["dcs_notification_enabled"])
                app.cpu_inference_threads = 4
                app.ollama_cpu_threads = 4
                main.JesterAssistantApp.load_ics_config(app)
                self.assertEqual((app.cpu_inference_threads, app.ollama_cpu_threads), (8, 2))
                self.assertTrue(app.dcs_notification_enabled)

    def test_invalid_ollama_thread_limit_falls_back_to_saved_asr_limit(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "cpu_inference_threads": 6,
                "ollama_cpu_threads": True,
                "faster_whisper_cuda_migration_done": True,
            }), encoding="utf-8")
            app = SimpleNamespace(entry_ics=Mock())
            with patch.object(main, "CONFIG_FILE", config), patch("builtins.print") as log:
                main.JesterAssistantApp.load_ics_config(app)
            self.assertEqual(app.ollama_cpu_threads, 6)
            self.assertTrue(any("Invalid Ollama CPU thread" in str(call) for call in log.call_args_list))

    def test_external_intent_model_is_loaded_and_used_by_ollama_manager(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            model = "hf.co/example/jester-gguf:Q4_K_M"
            config.write_text(json.dumps({
                "ollama_intent_model": model,
                "faster_whisper_cuda_migration_done": True,
            }), encoding="utf-8")
            app = SimpleNamespace(
                entry_ics=Mock(),
                ollama_manager=Mock(),
                _ollama_runtime_settings=None,
                microphone_device_index=None,
                microphone_device_name=None,
                microphone_device_host_api=None,
            )
            app.entry_ics.get.return_value = ""
            with patch.object(main, "CONFIG_DIR", Path(directory)), patch.object(
                main, "CONFIG_FILE", config
            ):
                main.JesterAssistantApp.load_ics_config(app)
                main.JesterAssistantApp.save_ics_config(app)
            saved = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual(saved["ollama_intent_model"], model)
            self.assertIn("ics_binding", saved)
            main.JesterAssistantApp._apply_ollama_runtime_settings(app)
            self.assertEqual(app.ollama_intent_model, model)
            self.assertEqual(app.ollama_manager.update_settings.call_args.args[2], model)

    def test_selecting_intent_model_persists_and_updates_runtime(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "ollama_intent_model": "old:trial",
                "faster_whisper_cuda_migration_done": True,
                "other_setting": "preserved",
            }), encoding="utf-8")
            app = SimpleNamespace(
                entry_ics=Mock(),
                action_executor=Mock(),
                ollama_manager=Mock(),
                ollama_model_menu=Mock(),
                ollama_model_status=Mock(),
                _ollama_runtime_settings=None,
                microphone_device_index=None,
                microphone_device_name=None,
                microphone_device_host_api=None,
            )
            app.entry_ics.get.return_value = ""
            app.save_ics_config = lambda: main.JesterAssistantApp.save_ics_config(app)
            app._apply_ollama_runtime_settings = (
                lambda: main.JesterAssistantApp._apply_ollama_runtime_settings(app)
            )
            with patch.object(main, "CONFIG_DIR", Path(directory)), patch.object(
                main, "CONFIG_FILE", config
            ):
                main.JesterAssistantApp.load_ics_config(app)
                main.JesterAssistantApp.on_ollama_intent_model_changed(
                    app, "new:trial"
                )
                saved = json.loads(config.read_text(encoding="utf-8"))
                self.assertEqual(saved["ollama_intent_model"], "new:trial")
                self.assertEqual(saved["other_setting"], "preserved")
                app.ollama_intent_model = "different"
                main.JesterAssistantApp.load_ics_config(app)
                self.assertEqual(app.ollama_intent_model, "new:trial")
            app.action_executor.update_intent_model.assert_called_once_with("new:trial")
            self.assertEqual(app.ollama_manager.update_settings.call_args.args[2], "new:trial")

    def test_model_selection_does_not_change_runtime_when_save_fails(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        app = SimpleNamespace(
            ollama_intent_model="old:trial",
            save_ics_config=Mock(return_value=False),
            _last_config_save_error="permission denied",
            action_executor=Mock(),
            _apply_ollama_runtime_settings=Mock(),
            ollama_model_menu=Mock(),
            ollama_model_status=Mock(),
        )
        main.JesterAssistantApp.on_ollama_intent_model_changed(app, "new:trial")
        self.assertEqual(app.ollama_intent_model, "old:trial")
        app.ollama_model_menu.set.assert_called_once_with("old:trial")
        app.action_executor.update_intent_model.assert_not_called()
        app._apply_ollama_runtime_settings.assert_not_called()
        self.assertIn(
            "permission denied", app.ollama_model_status.configure.call_args.kwargs["text"]
        )

    def test_model_dropdown_preserves_current_model_when_refreshing(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from app_gui import F14JesterGUI

        gui = SimpleNamespace(ollama_model_menu=Mock())
        F14JesterGUI.set_ollama_model_options(gui, ["a:latest", "b:trial"], "saved:trial")
        gui.ollama_model_menu.configure.assert_called_once_with(
            values=["saved:trial", "a:latest", "b:trial"],
            state="normal",
        )
        gui.ollama_model_menu.set.assert_called_once_with("saved:trial")

    def test_refreshing_models_preserves_selection_and_reports_errors(self):
        from http.client import IncompleteRead
        from queue import Queue
        from threading import Event
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        app = SimpleNamespace(
            _ollama_model_refreshing=False,
            _ollama_model_results=Queue(),
            _ollama_shutting_down=Event(),
            ollama_intent_model="old:trial",
            ollama_manager=Mock(),
            ollama_model_refresh_button=Mock(),
            ollama_model_status=Mock(),
            set_ollama_model_options=Mock(),
            after=Mock(),
            log_state=Mock(),
        )
        app._load_ollama_models = lambda: main.JesterAssistantApp._load_ollama_models(app)
        app._poll_ollama_models = lambda: main.JesterAssistantApp._poll_ollama_models(app)
        app.ollama_manager.list_installed_models.return_value = ["new:trial"]
        with patch("main.threading.Thread") as thread:
            main.JesterAssistantApp.on_refresh_ollama_models(app)
            thread.call_args.kwargs["target"]()
        app.ollama_intent_model = "new:trial"
        app._poll_ollama_models()
        app.set_ollama_model_options.assert_called_once_with(["new:trial"], "new:trial")
        self.assertFalse(app._ollama_model_refreshing)

        for error, expected in (
            (ConnectionError("offline"), "offline"),
            (IncompleteRead(b""), "IncompleteRead"),
        ):
            with self.subTest(error=error):
                app.set_ollama_model_options.reset_mock()
                app.ollama_manager.list_installed_models.side_effect = error
                with patch("main.threading.Thread") as thread:
                    main.JesterAssistantApp.on_refresh_ollama_models(app)
                    thread.call_args.kwargs["target"]()
                app._poll_ollama_models()
                app.set_ollama_model_options.assert_not_called()
                self.assertIn(
                    expected, app.ollama_model_status.configure.call_args.kwargs["text"]
                )
                self.assertEqual(app.ollama_intent_model, "new:trial")
                app.ollama_model_refresh_button.configure.assert_called_with(state="normal")

    def test_thread_settings_update_asr_and_ollama_independently(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import main

        app = SimpleNamespace(
            save_ics_config=Mock(),
            voice_engine=Mock(),
            action_executor=Mock(),
            ollama_manager=Mock(),
            _ollama_runtime_settings=None,
        )
        app._apply_ollama_runtime_settings = (
            lambda: main.JesterAssistantApp._apply_ollama_runtime_settings(app)
        )
        update = main.JesterAssistantApp.on_recognition_settings_changed
        update(app, "faster_whisper_small_en", True, True, True, False, 6, True, False, 2)
        app.voice_engine.update_recognition_settings.assert_called_with(
            "faster_whisper_small_en", True, 6
        )
        app.action_executor.update_ollama_cpu_only.assert_called_with(True, 2)
        self.assertEqual(app.ollama_manager.update_settings.call_args.args[-1], 2)
        update(app, "faster_whisper_small_en", True, True, True, False, 8, True, False, 2)
        app.voice_engine.update_recognition_settings.assert_called_with(
            "faster_whisper_small_en", True, 8
        )
        self.assertEqual(app.ollama_manager.update_settings.call_count, 1)
        update(app, "faster_whisper_small_en", True, True, True, False, 8, True, False, 4)
        app.action_executor.update_ollama_cpu_only.assert_called_with(True, 4)
        self.assertEqual(app.ollama_manager.update_settings.call_args.args[-1], 4)
        self.assertEqual(app.ollama_manager.update_settings.call_count, 2)

    def test_gui_restores_and_sends_separate_thread_limits(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from app_gui import F14JesterGUI

        gui = SimpleNamespace(
            recognition_backend_labels={"whisper_small_en": "Whisper small.en"},
            recognition_backend_menu=Mock(),
            faster_whisper_switch=Mock(),
            whisper_prompt_switch=Mock(),
            ollama_cpu_only_switch=Mock(),
            start_ollama_switch=Mock(),
            download_ollama_model_switch=Mock(),
            cpu_inference_threads_menu=Mock(),
            ollama_cpu_threads_menu=Mock(),
            ollama_llm_fallback_switch=Mock(),
            training_recordings_switch=Mock(),
            _selected_recognition_backend=Mock(return_value="faster_whisper_small_en"),
            on_recognition_settings_changed=Mock(),
        )
        F14JesterGUI.set_recognition_settings(
            gui, "faster_whisper_small_en", True, True, False, False,
            6, True, False, 2,
        )
        gui.cpu_inference_threads_menu.set.assert_called_once_with("6")
        gui.ollama_cpu_threads_menu.set.assert_called_once_with("2")
        gui.cpu_inference_threads_menu.get.return_value = "6"
        gui.ollama_cpu_threads_menu.get.return_value = "2"
        gui.whisper_prompt_switch.get.return_value = 1
        gui.ollama_cpu_only_switch.get.return_value = 1
        gui.start_ollama_switch.get.return_value = 0
        gui.download_ollama_model_switch.get.return_value = 0
        gui.ollama_llm_fallback_switch.get.return_value = 1
        gui.training_recordings_switch.get.return_value = 0
        F14JesterGUI._notify_recognition_settings_changed(gui)
        gui.on_recognition_settings_changed.assert_called_once_with(
            "faster_whisper_small_en", True, True, False, False, 6, True, False, 2
        )

    def test_whisper_always_uses_cpu_and_configured_thread_limit(self):
        engine = self._make_engine()
        model = type("FakeWhisperModel", (), {"is_multilingual": False})()

        with (
            patch(
                "torch.cuda.is_available",
                side_effect=AssertionError("ASR must not query CUDA."),
            ) as cuda_available,
            patch("torch.set_num_threads") as set_num_threads,
            patch("whisper.load_model", return_value=model),
            patch("jester_voice.get_tokenizer", return_value=object()),
        ):
            engine._ensure_backend("whisper_small_en")

        set_num_threads.assert_called_once_with(4)
        cuda_available.assert_not_called()

    def test_whisper_thread_limit_updates_on_next_backend_use(self):
        engine = self._make_engine()
        engine.model = type("FakeWhisperModel", (), {"is_multilingual": False})()
        engine._torch_thread_count = 4

        with patch("torch.set_num_threads") as set_num_threads:
            engine.update_recognition_settings(
                "whisper_small_en",
                True,
                cpu_inference_threads=6,
            )
            engine._ensure_backend("whisper_small_en")

        set_num_threads.assert_called_once_with(6)

    def test_controller_ptt_reads_named_raw_input_binding(self):
        engine = self._make_engine()
        listener = unittest.mock.Mock()
        listener.is_button_pressed.return_value = True

        with patch(
            "jester_voice.get_raw_input_listener",
            return_value=listener,
        ) as get_listener:
            self.assertTrue(
                engine._check_binding_pressed(
                    "WINWING Orion Throttle Base II + F15EX HANDLE L "
                    "+ F15EX HANDLE R - button 55"
                )
            )

        get_listener.assert_called_once_with()
        listener.is_button_pressed.assert_called_once_with(
            "WINWING Orion Throttle Base II + F15EX HANDLE L "
            "+ F15EX HANDLE R",
            55,
        )

    def test_click_to_bind_status_text_is_not_parsed_as_a_binding(self):
        engine = self._make_engine()

        with patch("jester_voice.get_raw_input_listener") as get_listener:
            self.assertFalse(
                engine._check_binding_pressed(
                    "Listening (Press button or key)..."
                )
            )
            self.assertFalse(engine._check_binding_pressed("Timeout"))

        self.assertIsNone(engine.ptt_raw_input_error)
        get_listener.assert_not_called()

    def test_keyboard_ptt_input_is_rejected(self):
        engine = self._make_engine()

        with patch("jester_voice.get_raw_input_listener") as get_listener:
            self.assertFalse(engine._check_binding_pressed("Key_RAlt"))

        get_listener.assert_not_called()
        self.assertIn("Keyboard PTT input is disabled", engine.ptt_raw_input_error)

    def test_audio_stream_uses_selected_microphone_device(self):
        engine = self._make_engine()
        engine.microphone_device_index = 7
        engine.sample_rate = 16000
        engine.is_running = False
        input_stream = unittest.mock.MagicMock()

        with (
            patch.object(
                engine,
                "_select_input_sample_rate",
                return_value=16000,
            ),
            patch(
                "jester_voice.sd.InputStream",
                return_value=input_stream,
            ) as input_stream_factory,
        ):
            engine._run_audio_input_loop(0.05)

        input_stream_factory.assert_called_once_with(
            samplerate=16000,
            channels=1,
            device=7,
            callback=engine._audio_callback,
        )
        input_stream.__enter__.assert_called_once()
        input_stream.__exit__.assert_called_once()

    def test_microphone_input_loop_retries_after_device_error(self):
        engine = self._make_engine()
        engine.is_running = True
        attempts = []

        def run_audio_loop(_interval):
            attempts.append(True)
            if len(attempts) == 1:
                raise OSError("device disconnected")
            engine.is_running = False

        with (
            patch.object(engine, "_run_audio_input_loop", side_effect=run_audio_loop),
            patch.object(engine._microphone_change_event, "wait", return_value=False),
            patch.object(engine, "_update_status") as update_status,
            patch("builtins.print"),
        ):
            engine._ptt_listener_loop()

        self.assertEqual(len(attempts), 2)
        update_status.assert_called_once()
        self.assertIn("reconnect", update_status.call_args.args[0])

    def test_microphone_change_closes_stream_for_reopen(self):
        engine = self._make_engine()
        engine.sample_rate = 16000
        engine.is_running = True
        input_stream = unittest.mock.MagicMock()

        def change_microphone(_binding):
            engine.set_microphone_device(7, "New Mic", "DirectSound")
            return False

        with (
            patch.object(engine, "_select_input_sample_rate", return_value=16000),
            patch.object(
                engine,
                "_check_binding_pressed",
                side_effect=change_microphone,
            ),
            patch("jester_voice.sd.InputStream", return_value=input_stream),
        ):
            engine._run_audio_input_loop(0.05)

        input_stream.__exit__.assert_called_once()
        self.assertEqual(engine.microphone_device_index, 7)
        self.assertTrue(engine._microphone_change_event.is_set())

    def test_microphone_boost_amplifies_captured_audio_without_clipping(self):
        engine = self._make_engine()
        engine.is_recording = True
        engine.input_sample_rate = 16000
        engine.sample_rate = 16000
        engine.audio_frames = []
        engine.microphone_boost_db = 20
        audio = np.array([[0.05], [-0.05], [0.2]], dtype=np.float32)

        engine._audio_callback(audio, len(audio), None, None)

        np.testing.assert_allclose(
            engine.audio_frames[0].flatten(),
            [0.5, -0.5, 1.0],
        )

    def test_voice_activity_stays_active_until_transcript_dispatch_drains(self):
        engine = self._make_engine()
        activity_states = []
        engine.on_voice_activity = activity_states.append
        engine.transcription_queue.put(object())

        engine._notify_voice_activity()
        self.assertEqual(activity_states, [True])

        engine.transcription_queue.task_done()
        engine.transcript_event_queue.put(object())
        engine._notify_voice_activity()
        self.assertEqual(activity_states, [True])

        engine.transcript_event_queue.task_done()
        engine._notify_voice_activity()
        self.assertEqual(activity_states, [True, False])

    def test_ptt_release_records_microphone_tail_before_transcription(self):
        engine = self._make_engine()
        engine.sample_rate = engine.input_sample_rate = 16000
        engine.on_transcription = lambda _message: None
        activity_states = []
        engine.on_voice_activity = activity_states.append
        engine._handle_ptt_state(True, 10.0)
        engine._audio_callback(np.array([[0.1]], dtype=np.float32), 1, None, None)

        engine._handle_ptt_state(False, 11.0)
        engine._audio_callback(np.array([[0.2]], dtype=np.float32), 1, None, None)
        engine._handle_ptt_state(False, 12.99)

        self.assertTrue(engine.is_recording)
        self.assertTrue(engine.transcription_queue.empty())
        self.assertEqual(activity_states, [True])

        engine._handle_ptt_state(False, 13.0)
        audio, _ = engine.transcription_queue.get_nowait()
        np.testing.assert_allclose(audio, [0.1, 0.2])
        self.assertFalse(engine.is_recording)
        self.assertEqual(engine._last_ptt_duration_seconds, 1.0)
        self.assertEqual(activity_states, [True])
        engine.transcription_queue.task_done()
        engine._notify_voice_activity()
        self.assertEqual(activity_states, [True, False])

    def test_faster_whisper_release_enqueues_without_tail(self):
        for backend in ("faster_whisper_small_en", "faster_whisper_medium_en"):
            with self.subTest(backend=backend):
                engine = self._make_engine()
                engine.recognition_backend = backend
                engine.sample_rate = engine.input_sample_rate = 16000
                engine.on_transcription = lambda _message: None
                engine.on_voice_activity = lambda _active: None
                engine._handle_ptt_state(True, 10.0)
                engine._audio_callback(
                    np.array([[0.1]], dtype=np.float32), 1, None, None
                )
                engine._handle_ptt_state(False, 11.0)

                audio, _ = engine.transcription_queue.get_nowait()
                np.testing.assert_allclose(audio, [0.1])
                self.assertFalse(engine.is_recording)
                self.assertIsNone(engine._ptt_tail_deadline)
                self.assertEqual(engine._last_ptt_duration_seconds, 1.0)

    def test_sherpa_release_keeps_two_second_tail(self):
        engine = self._make_engine()
        engine.recognition_backend = "sherpa_onnx_jester_synthetic"
        engine.on_transcription = lambda _message: None
        engine.on_voice_activity = lambda _active: None
        engine._handle_ptt_state(True, 10.0)
        engine._handle_ptt_state(False, 11.0)

        self.assertTrue(engine.is_recording)
        self.assertEqual(engine._ptt_tail_deadline, 13.0)
        self.assertTrue(engine.transcription_queue.empty())

    def test_parakeet_release_records_one_second_tail(self):
        engine = self._make_engine()
        engine.recognition_backend = "sherpa_parakeet_v2_int8"
        engine.sample_rate = engine.input_sample_rate = 16000
        messages = []
        engine.on_transcription = messages.append
        engine.on_voice_activity = lambda _active: None
        engine._handle_ptt_state(True, 10.0)
        engine._audio_callback(np.array([[0.1]], dtype=np.float32), 1, None, None)
        engine._handle_ptt_state(False, 11.0)
        engine._audio_callback(np.array([[0.2]], dtype=np.float32), 1, None, None)
        engine._handle_ptt_state(False, 11.99)

        self.assertTrue(engine.is_recording)
        self.assertTrue(engine.transcription_queue.empty())
        self.assertIn("1-second microphone tail", messages[-1])

        engine._handle_ptt_state(False, 12.0)
        audio, _ = engine.transcription_queue.get_nowait()
        np.testing.assert_allclose(audio, [0.1, 0.2])
        self.assertFalse(engine.is_recording)
        self.assertIsNone(engine._ptt_tail_deadline)
        self.assertEqual(engine._last_ptt_duration_seconds, 1.0)

    def test_repress_during_tail_keeps_commands_separate(self):
        for backend, tail_seconds in (
            ("whisper_small_en", 2.0),
            ("sherpa_parakeet_v2_int8", 1.0),
        ):
            with self.subTest(backend=backend):
                engine = self._make_engine()
                engine.recognition_backend = backend
                engine.sample_rate = engine.input_sample_rate = 16000
                engine.on_transcription = lambda _message: None
                engine.on_voice_activity = lambda _active: None
                engine._handle_ptt_state(True, 10.0)
                engine._audio_callback(np.array([[0.1]], dtype=np.float32), 1, None, None)
                engine._handle_ptt_state(False, 11.0)
                engine._audio_callback(np.array([[0.2]], dtype=np.float32), 1, None, None)
                engine._handle_ptt_state(False, 11.7)
                self.assertTrue(engine.is_recording)
                self.assertTrue(engine.transcription_queue.empty())
                engine._handle_ptt_state(True, 11.75)
                first_audio, _ = engine.transcription_queue.get_nowait()
                np.testing.assert_allclose(first_audio, [0.1, 0.2])

                engine._audio_callback(np.array([[0.3]], dtype=np.float32), 1, None, None)
                engine._handle_ptt_state(False, 14.0)
                engine._handle_ptt_state(False, 14.0 + tail_seconds)
                second_audio, _ = engine.transcription_queue.get_nowait()
                np.testing.assert_allclose(second_audio, [0.3])

    def test_reset_discards_pending_ptt_tail(self):
        engine = self._make_engine()
        engine.on_transcription = lambda _message: None
        engine.on_voice_activity = lambda _active: None
        engine._handle_ptt_state(True, 10.0)
        engine._handle_ptt_state(False, 11.0)
        engine._reset_audio_capture()
        engine._handle_ptt_state(False, 13.0)
        self.assertFalse(engine.is_recording)
        self.assertIsNone(engine._ptt_tail_deadline)
        self.assertTrue(engine.transcription_queue.empty())


    def test_audio_stream_resolves_stable_identity_before_opening(self):
        engine = self._make_engine()
        engine.microphone_device_index = 48
        engine.microphone_device_name = "Selected Mic"
        engine.microphone_device_host_api = "Windows WASAPI"
        engine.sample_rate = 16000
        engine.is_running = False
        devices = [
            {
                "name": "Other Mic",
                "hostapi": 3,
                "max_input_channels": 2,
                "default_samplerate": 48000,
            },
            {
                "name": "Selected Mic",
                "hostapi": 1,
                "max_input_channels": 2,
                "default_samplerate": 48000,
            },
            {
                "name": "Selected Mic",
                "hostapi": 2,
                "max_input_channels": 2,
                "default_samplerate": 48000,
            },
        ]
        input_stream = unittest.mock.MagicMock()

        with (
            patch("jester_voice.sd.query_devices", return_value=devices),
            patch(
                "jester_voice.sd.query_hostapis",
                return_value=[
                    {"name": "MME"},
                    {"name": "Windows DirectSound"},
                    {"name": "Windows WASAPI"},
                    {"name": "Windows WDM-KS"},
                ],
            ),
            patch.object(engine, "_select_input_sample_rate", return_value=16000),
            patch(
                "jester_voice.sd.InputStream",
                return_value=input_stream,
            ) as input_stream_factory,
            patch("builtins.print") as print_message,
        ):
            engine._run_audio_input_loop(0.05)

        input_stream_factory.assert_called_once_with(
            samplerate=16000,
            channels=1,
            device=1,
            callback=engine._audio_callback,
        )
        self.assertEqual(print_message.call_count, 2)

    def test_audio_stream_uses_non_wasapi_backend_for_same_microphone(self):
        engine = self._make_engine()
        engine.microphone_device_index = 0
        engine.microphone_device_name = "Selected Mic"
        engine.microphone_device_host_api = "Windows DirectSound"
        engine.sample_rate = 48000
        devices = [
            {"name": "Selected Mic", "hostapi": 1, "max_input_channels": 1},
            {"name": "Selected Mic", "hostapi": 2, "max_input_channels": 1},
        ]
        host_apis = [
            {"name": "MME"},
            {"name": "Windows DirectSound"},
            {"name": "Windows WASAPI"},
        ]
        stream = unittest.mock.MagicMock()

        with (
            patch("jester_voice.sd.query_devices", return_value=devices),
            patch("jester_voice.sd.query_hostapis", return_value=host_apis),
            patch.object(engine, "_select_input_sample_rate", return_value=48000),
            patch(
                "jester_voice.sd.InputStream",
                return_value=stream,
            ) as input_stream_factory,
        ):
            with engine._open_microphone_stream() as opened_stream:
                self.assertIs(opened_stream, stream)

        self.assertEqual(engine.microphone_device_index, 0)
        input_stream_factory.assert_called_once()
        self.assertEqual(input_stream_factory.call_args.kwargs["device"], 0)
        stream.__exit__.assert_called_once()

    def test_microphone_with_different_rate_uses_device_default(self):
        engine = self._make_engine()
        engine.microphone_device_index = 7
        engine.sample_rate = 16000

        with (
            patch(
                "jester_voice.sd.check_input_settings",
                side_effect=[
                    jester_voice.sd.PortAudioError("invalid sample rate"),
                    None,
                ],
            ) as check_settings,
            patch(
                "jester_voice.sd.query_devices",
                return_value={"default_samplerate": 48000},
            ) as query_devices,
            patch("builtins.print") as print_message,
        ):
            self.assertEqual(engine._select_input_sample_rate(), 48000)

        self.assertEqual(check_settings.call_count, 2)
        query_devices.assert_called_once_with(device=7, kind="input")
        print_message.assert_called_once()

    def test_audio_callback_resamples_capture_to_whisper_rate(self):
        engine = self._make_engine()
        engine.sample_rate = 16000
        engine.input_sample_rate = 48000
        engine.is_recording = True
        engine.audio_frames = []
        import numpy as np

        engine._audio_callback(
            np.ones((480, 1), dtype=np.float32),
            480,
            None,
            None,
        )

        self.assertEqual(engine.audio_frames[0].shape, (160, 1))
        self.assertEqual(engine.audio_frames[0].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
