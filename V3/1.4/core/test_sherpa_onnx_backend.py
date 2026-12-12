import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sherpa_onnx_backend import (
    EXPERIMENTAL_MODEL_DIRECTORY_NAME,
    SYNTHETIC_MODEL_DIRECTORY_NAME,
    SherpaOnnxBackend,
)


class SherpaOnnxBackendTests(unittest.TestCase):
    def test_console_free_startup_allows_huggingface_model_download(self):
        script = """
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

stdout, stderr = sys.stdout, sys.stderr
try:
    sys.stdout = sys.stderr = None
    runpy.run_path("main.py", run_name="vox_runtime_test")
    import huggingface_hub._snapshot_download as snapshot
    with (
        patch.object(snapshot, "read_tree_cache", return_value={
            "encoder.int8.onnx": SimpleNamespace(size=10),
        }),
        patch.object(snapshot, "_cache_commit_hash_for_specific_revision"),
        patch.object(snapshot, "hf_hub_download", return_value="cached") as download,
        patch.object(snapshot.HfApi, "list_repo_tree", side_effect=AssertionError("network")),
    ):
        snapshot.snapshot_download(
            "test/example", revision="a" * 40,
            allow_patterns=["encoder.int8.onnx"],
        )
        assert download.call_count == 1
finally:
    sys.stdout, sys.stderr = stdout, stderr
"""
        env = os.environ.copy()
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_hotwords_use_supported_score_syntax(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp_dir:
            backend = SherpaOnnxBackend()
            backend.cache_dir = Path(temp_dir)
            backend._write_hotwords(
                [
                    "Current Jester menu: Radar",
                    "Target Size Small",
                    "Track While Scan",
                ]
            )

            lines = backend.hotwords_file.read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertIn("JESTER :3.0", lines)
            self.assertIn("TACAN :3.0", lines)
            self.assertIn("TID :3.0", lines)
            self.assertIn("WAYPOINT :3.0", lines)
            self.assertIn("WAY POINT :3.0", lines)
            self.assertIn("BRAKE LOCK :3.0", lines)
            self.assertIn("RADAR :3.0", lines)
            self.assertNotIn("CURRENT JESTER MENU: RADAR :3.0", lines)
            self.assertIn("TARGET SIZE SMALL :3.0", lines)
            self.assertFalse(any(";" in line or "/" in line for line in lines))

    def test_missing_package_has_actionable_error(self):
        backend = SherpaOnnxBackend()
        with patch.dict(sys.modules, {"sherpa_onnx": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-sherpa-onnx"):
                backend.start()

    def test_experimental_hotwords_do_not_replace_standard_hotwords(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            normal = SherpaOnnxBackend()
            experimental = SherpaOnnxBackend(experimental=True)
            synthetic = SherpaOnnxBackend(synthetic=True)
            normal.cache_dir = experimental.cache_dir = Path(temp_dir)
            synthetic.cache_dir = Path(temp_dir)
            normal._write_hotwords(["Radar"])
            original = normal.hotwords_file.read_text(encoding="utf-8")
            experimental._write_hotwords(["Navigation"])

            self.assertNotEqual(normal.hotwords_file, experimental.hotwords_file)
            self.assertEqual(normal.hotwords_file.read_text(encoding="utf-8"), original)
            self.assertIn("NAVIGATION :3.0", experimental.hotwords_file.read_text(
                encoding="utf-8"
            ))
            synthetic._write_hotwords(["TACAN"])
            self.assertNotEqual(synthetic.hotwords_file, experimental.hotwords_file)
            self.assertEqual(normal.hotwords_file.read_text(encoding="utf-8"), original)
            self.assertIn("NAVIGATION :3.0", experimental.hotwords_file.read_text(
                encoding="utf-8"
            ))

    def test_experimental_model_missing_never_downloads_standard_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            backend = SherpaOnnxBackend(experimental=True)
            backend.cache_dir = Path(temp_dir)
            with (
                patch.dict(sys.modules, {"sherpa_onnx": ModuleType("sherpa_onnx")}),
                patch.object(backend, "_download_model") as download,
                self.assertRaisesRegex(FileNotFoundError, EXPERIMENTAL_MODEL_DIRECTORY_NAME),
            ):
                backend.start()
            download.assert_not_called()

    def test_experimental_model_uses_its_own_complete_file_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            backend = SherpaOnnxBackend(experimental=True)
            backend.cache_dir = Path(temp_dir)
            model_dir = backend.cache_dir / EXPERIMENTAL_MODEL_DIRECTORY_NAME
            model_dir.mkdir()
            for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
                (model_dir / name).touch()
            self.assertIsNone(backend._find_model_files())
            (model_dir / "bpe.model").touch()
            files = backend._find_model_files()
            self.assertEqual(files["encoder"], model_dir / "encoder.onnx")
            self.assertEqual(files["bpe_model"], model_dir / "bpe.model")

    def test_synthetic_model_requires_its_own_complete_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            backend = SherpaOnnxBackend(synthetic=True)
            backend.cache_dir = Path(temp_dir)
            other_model = backend.cache_dir / EXPERIMENTAL_MODEL_DIRECTORY_NAME
            other_model.mkdir()
            for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt", "bpe.model"):
                (other_model / name).touch()
            with (
                patch.dict(sys.modules, {"sherpa_onnx": ModuleType("sherpa_onnx")}),
                patch.object(backend, "_download_model") as download,
                self.assertRaisesRegex(FileNotFoundError, SYNTHETIC_MODEL_DIRECTORY_NAME),
            ):
                backend.start()
            download.assert_not_called()

            model_dir = backend.cache_dir / SYNTHETIC_MODEL_DIRECTORY_NAME
            model_dir.mkdir()
            for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
                (model_dir / name).touch()
            self.assertIsNone(backend._find_model_files())
            (model_dir / "bpe.model").touch()
            files = backend._find_model_files()
            self.assertEqual(files["encoder"], model_dir / "encoder.onnx")
            self.assertEqual(files["bpe_model"], model_dir / "bpe.model")

    def test_removed_selections_migrate_to_faster_whisper_small(self):
        import json
        import main

        for backend in (
            "sherpa_onnx_sense_voice",
            "sherpa_onnx_jester_experimental",
        ):
            for existing_migration in (True, False):
                with self.subTest(backend=backend, migrated=existing_migration):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        config = Path(temp_dir) / "config.json"
                        config.write_text(json.dumps({
                            "recognition_backend": backend,
                            "faster_whisper_cuda_migration_done": existing_migration,
                            "cpu_inference_threads": 8,
                        }), encoding="utf-8")
                        app = SimpleNamespace(entry_ics=Mock())
                        with patch.object(main, "CONFIG_FILE", config):
                            main.JesterAssistantApp.load_ics_config(app)
                        self.assertEqual(app.recognition_backend, "faster_whisper_small_en")
                        self.assertIn(backend, app.recognition_backend_migration_notice)
                        saved = json.loads(config.read_text(encoding="utf-8"))
                        self.assertEqual(saved["recognition_backend"], "faster_whisper_small_en")
                        self.assertEqual(saved["cpu_inference_threads"], 8)
                        self.assertTrue(saved["faster_whisper_cuda_migration_done"])

    def test_synthetic_selection_is_restored_from_config(self):
        import json
        import main

        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "config.json"
            config.write_text(json.dumps({
                "recognition_backend": "sherpa_onnx_jester_synthetic",
                "faster_whisper_cuda_migration_done": True,
            }))
            app = SimpleNamespace(entry_ics=Mock())
            with patch.object(main, "CONFIG_FILE", config):
                main.JesterAssistantApp.load_ics_config(app)
            self.assertEqual(app.recognition_backend, "sherpa_onnx_jester_synthetic")

    def test_parakeet_selection_restores_from_config_and_gui(self):
        import json
        import main
        from app_gui import F14JesterGUI

        backend = "sherpa_parakeet_v2_int8"
        label = "Parakeet TDT V2 INT8 (experimental)"
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "config.json"
            config.write_text(json.dumps({
                "recognition_backend": backend,
                "faster_whisper_cuda_migration_done": True,
            }), encoding="utf-8")
            app = SimpleNamespace(entry_ics=Mock())
            with patch.object(main, "CONFIG_FILE", config):
                main.JesterAssistantApp.load_ics_config(app)
            self.assertEqual(app.recognition_backend, backend)

        gui = SimpleNamespace(
            recognition_backend_labels={backend: label},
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
        )
        F14JesterGUI.set_recognition_settings(gui, backend, True, True, False, False)
        gui.recognition_backend_menu.set.assert_called_once_with(label)
        gui.recognition_backend_menu.get.return_value = label
        self.assertEqual(F14JesterGUI._selected_recognition_backend(gui), backend)
        gui.whisper_prompt_switch.configure.assert_called_with(state="disabled")
        gui.faster_whisper_switch.configure.assert_called_with(state="disabled")

    def test_parakeet_routes_audio_and_records_backend_metadata(self):
        from test_faster_whisper_backend import FasterWhisperBackendTests

        engine = FasterWhisperBackendTests()._make_engine()
        engine.recognition_backend = "sherpa_parakeet_v2_int8"
        engine.sherpa_parakeet_backend = SimpleNamespace(
            transcribe=Mock(return_value="Tacan radio"),
            device="cpu",
        )
        engine._ensure_backend = Mock()
        audio = np.full(16000, 0.1, dtype=np.float32)
        engine._transcribe_audio(audio, 0.0)

        engine.sherpa_parakeet_backend.transcribe.assert_called_once_with(audio, 16000)
        engine.transcript_event_queue.get_nowait()
        _, _, metadata = engine.transcript_event_queue.get_nowait()
        self.assertEqual(metadata["model"], "sherpa-onnx/nemo-parakeet-tdt-0.6b-v2-int8")
        self.assertIsNone(metadata["whisper_prompt_enabled"])
        self.assertEqual(metadata["inference_device"], "cpu")
        self.assertIsNone(engine.retranscribe_audio(audio, "radio", "Tacan radio"))

    def test_parakeet_initialization_uses_current_thread_limit(self):
        from test_faster_whisper_backend import FasterWhisperBackendTests

        engine = FasterWhisperBackendTests()._make_engine()
        engine.sherpa_parakeet_backend = None
        engine.update_recognition_settings("sherpa_parakeet_v2_int8", True, 6)
        with patch("sherpa_parakeet_backend.SherpaParakeetBackend") as factory:
            engine._ensure_backend("sherpa_parakeet_v2_int8")
            factory.assert_called_once_with(
                on_log=engine._log_parakeet_status, cpu_inference_threads=6
            )
            factory.return_value.start.assert_called_once_with()
            engine.update_recognition_settings("sherpa_parakeet_v2_int8", True, 8)
            engine._ensure_backend("sherpa_parakeet_v2_int8")
            factory.return_value.set_cpu_inference_threads.assert_called_once_with(8)

    def test_gui_restores_synthetic_selection(self):
        from app_gui import F14JesterGUI

        label = "Sherpa-ONNX Jester Synthetic (experimental)"
        gui = SimpleNamespace(
            recognition_backend_labels={
                "whisper_small_en": "Whisper small.en",
                "sherpa_onnx_jester_synthetic": label,
            },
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
        )
        F14JesterGUI.set_recognition_settings(
            gui, "sherpa_onnx_jester_synthetic", True, True, False, False
        )
        gui.recognition_backend_menu.set.assert_called_once_with(label)
        gui.recognition_backend_menu.get.return_value = label
        self.assertEqual(
            F14JesterGUI._selected_recognition_backend(gui),
            "sherpa_onnx_jester_synthetic",
        )
        gui.whisper_prompt_switch.configure.assert_called_once_with(state="disabled")
        gui.faster_whisper_switch.configure.assert_called_once_with(state="disabled")

    def test_voice_correction_editor_saves_and_refreshes(self):
        from app_gui import VoiceCorrectionsEditor

        editor = SimpleNamespace(
            recognized_entry=Mock(),
            intended_entry=Mock(),
            save_correction=Mock(),
            _refresh=Mock(),
            _clear=Mock(),
            status=Mock(),
        )
        editor.recognized_entry.get.return_value = "seller autonounce"
        editor.intended_entry.get.return_value = "select ordnance"

        VoiceCorrectionsEditor._save(editor)

        editor.save_correction.assert_called_once_with("seller autonounce", "select ordnance")
        editor._refresh.assert_called_once_with()
        editor._clear.assert_called_once_with()
        editor.status.configure.assert_called_once_with(
            text="Saved. Corrections apply immediately."
        )

    def test_voice_correction_editor_reports_save_errors(self):
        from app_gui import VoiceCorrectionsEditor

        editor = SimpleNamespace(
            recognized_entry=Mock(),
            intended_entry=Mock(),
            save_correction=Mock(side_effect=ValueError("Invalid correction")),
            _refresh=Mock(),
            _clear=Mock(),
            status=Mock(),
        )
        with patch("app_gui.messagebox.showerror") as showerror:
            VoiceCorrectionsEditor._save(editor)

        showerror.assert_called_once_with("Voice corrections", "Invalid correction", parent=editor)
        editor._refresh.assert_not_called()
        editor._clear.assert_not_called()
        editor.status.configure.assert_not_called()

    def test_voice_correction_editor_edits_existing_phrase(self):
        from app_gui import VoiceCorrectionsEditor

        editor = SimpleNamespace(
            recognized_entry=Mock(), intended_entry=Mock(), status=Mock()
        )
        VoiceCorrectionsEditor._edit(editor, "seller autonounce", "select ordnance")

        editor.recognized_entry.insert.assert_called_once_with(0, "seller autonounce")
        editor.recognized_entry.configure.assert_called_with(state="disabled")
        editor.intended_entry.insert.assert_called_once_with(0, "select ordnance")

    def test_voice_correction_editor_requires_remove_confirmation(self):
        from app_gui import VoiceCorrectionsEditor

        editor = SimpleNamespace(
            delete_correction=Mock(), _refresh=Mock(), _clear=Mock(), status=Mock()
        )
        with patch("app_gui.messagebox.askyesno", return_value=False):
            VoiceCorrectionsEditor._remove(editor, "seller autonounce")
        editor.delete_correction.assert_not_called()

        with patch("app_gui.messagebox.askyesno", return_value=True):
            VoiceCorrectionsEditor._remove(editor, "seller autonounce")
        editor.delete_correction.assert_called_once_with("seller autonounce")
        editor._refresh.assert_called_once_with()
        editor._clear.assert_called_once_with()

    def test_transcribe_decodes_one_16khz_buffer(self):
        calls = []

        class FakeStream:
            def accept_waveform(self, sample_rate, samples):
                calls.append(("accept", sample_rate, len(samples)))

            def input_finished(self):
                calls.append(("finished",))

        class FakeRecognizer:
            def create_stream(self):
                calls.append(("create",))
                return FakeStream()

            def is_ready(self, stream):
                return False

            def decode_stream(self, stream):
                calls.append(("decode",))

            def get_result(self, stream):
                calls.append(("result",))
                return " Jester master arm "

        backend = SherpaOnnxBackend()
        backend.recognizer = FakeRecognizer()
        with patch.object(backend, "_write_hotwords"):
            text = backend.transcribe(
                np.zeros(16000, dtype=np.float32),
                16000,
            )

        self.assertEqual(text, "Jester master arm")
        self.assertEqual(calls[0], ("create",))
        self.assertEqual(calls[1], ("accept", 16000, 16000))
        self.assertEqual(calls[2], ("finished",))

    def test_parakeet_uses_pinned_model_cpu_hotwords_and_reloads_threads(self):
        from sherpa_parakeet_backend import (
            MODEL_REPOSITORY,
            MODEL_REVISION,
            SherpaParakeetBackend,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tokens = ["<unk> 0"] + [f"word{i} {i}" for i in range(1, 1024)]
            (root / "tokens.txt").write_text(
                "\n".join(tokens + ["<blk> 1024"]) + "\n", encoding="utf-8"
            )
            backend = SherpaParakeetBackend(cpu_inference_threads=4)
            backend.cache_dir = root / "parakeet"
            stream = SimpleNamespace(
                accept_waveform=Mock(),
                result=SimpleNamespace(text=" Jester radio "),
            )
            recognizer = SimpleNamespace(create_stream=Mock(return_value=stream),
                                         decode_stream=Mock())
            fake_sherpa = SimpleNamespace(
                OfflineRecognizer=SimpleNamespace(
                    from_transducer=Mock(return_value=recognizer)
                )
            )
            with (
                patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
                patch("huggingface_hub.snapshot_download", return_value=str(root)) as download,
            ):
                audio = np.zeros(16000, dtype=np.float32)
                self.assertEqual(backend.transcribe(audio, 16000), "Jester radio")
                backend.transcribe(audio, 16000)
                self.assertEqual(download.call_count, 1)
                download.assert_called_with(
                    MODEL_REPOSITORY, revision=MODEL_REVISION,
                    allow_patterns=[
                        "encoder.int8.onnx", "decoder.int8.onnx",
                        "joiner.int8.onnx", "tokens.txt",
                    ],
                )
                kwargs = fake_sherpa.OfflineRecognizer.from_transducer.call_args.kwargs
                self.assertEqual(kwargs["provider"], "cpu")
                self.assertEqual(kwargs["num_threads"], 4)
                self.assertEqual(kwargs["hotwords_score"], 1.5)
                self.assertEqual(kwargs["model_type"], "nemo_transducer")
                self.assertEqual(kwargs["decoding_method"], "modified_beam_search")
                self.assertIn("jester", Path(kwargs["hotwords_file"]).read_text(
                    encoding="utf-8"
                ).splitlines())
                vocab = Path(kwargs["bpe_vocab"]).read_text(encoding="utf-8").splitlines()
                self.assertEqual(vocab[:3], ["<unk>\t0", "word1\t0", "word2\t-1"])
                self.assertEqual(len(vocab), 1024)
                stream.accept_waveform.assert_called_with(16000, audio)
                backend.set_cpu_inference_threads(6)
                backend.start()
                self.assertEqual(
                    fake_sherpa.OfflineRecognizer.from_transducer.call_args.kwargs["num_threads"],
                    6,
                )

    def test_parakeet_rejects_wrong_audio_rate_and_incorrect_token_layout(self):
        from sherpa_parakeet_backend import SherpaParakeetBackend

        backend = SherpaParakeetBackend()
        with self.assertRaisesRegex(ValueError, "16000"):
            backend.transcribe(np.zeros(10), 44100)
        with tempfile.TemporaryDirectory() as temp_dir:
            tokens = Path(temp_dir) / "tokens.txt"
            tokens.write_text("<unk> 0\n<blk> 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected Parakeet token list"):
                backend._write_bpe_vocab(tokens)


if __name__ == "__main__":
    unittest.main()
