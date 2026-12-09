import unittest
from queue import Queue
from threading import Event, RLock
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
        engine.parakeet_backend = None
        engine._faster_whisper_cpu_threads = None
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
        engine.is_ptt_active = False
        engine.get_active_binding = lambda: ""
        engine.recognition_settings_lock = RLock()
        engine.recognition_backend = "whisper_small_en"
        engine.use_whisper_prompt = True
        engine.transcription_queue = Queue()
        engine.transcript_event_queue = Queue()
        engine._last_voice_activity_state = False
        return engine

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
