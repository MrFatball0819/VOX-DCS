import json
import subprocess
import unittest
from threading import Event, RLock
from unittest.mock import Mock, patch

from ollama_manager import OllamaManager


class FakeResponse:
    def __init__(self, body=b"", lines=()):
        self.body = body
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body

    def __iter__(self):
        return iter(self.lines)


class OllamaManagerTests(unittest.TestCase):
    MODEL = "hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"

    def make_manager(self):
        manager = OllamaManager()
        manager._process_lock = RLock()
        return manager

    def test_lists_installed_models_and_reports_unavailable_server(self):
        manager = self.make_manager()
        with patch.object(manager, "_get_models", return_value=[
            {"name": "z-model:latest"},
            {"model": "a-model:trial"},
            {"name": "z-model:latest"},
        ]):
            self.assertEqual(
                manager.list_installed_models(),
                ["a-model:trial", "z-model:latest"],
            )
        with patch.object(manager, "_get_models", return_value=None):
            with self.assertRaisesRegex(ConnectionError, "Ollama"):
                manager.list_installed_models()
        with patch.object(manager, "_get_models", return_value=[{}]):
            with self.assertRaisesRegex(ValueError, "model"):
                manager.list_installed_models()

    def test_warms_installed_model_on_existing_server(self):
        manager = self.make_manager()
        installed = json.dumps(
            {"models": [{"name": self.MODEL, "model": self.MODEL}]}
        ).encode("utf-8")

        with patch(
            "ollama_manager.urllib.request.urlopen",
            side_effect=(
                FakeResponse(installed),
                FakeResponse(json.dumps({"message": {}}).encode("utf-8")),
            ),
        ), patch("ollama_manager.subprocess.Popen") as popen:
            manager.prepare(True, True, self.MODEL)
            manager.stop()

        popen.assert_not_called()

    def test_downloads_missing_model_from_running_server(self):
        manager = self.make_manager()
        installed = json.dumps({"models": []}).encode("utf-8")
        download_updates = (b'{"status":"success"}\n',)

        with patch(
            "ollama_manager.urllib.request.urlopen",
            side_effect=(
                FakeResponse(installed),
                FakeResponse(lines=download_updates),
                FakeResponse(json.dumps({"message": {}}).encode("utf-8")),
            ),
        ) as urlopen:
            manager.prepare(False, True, self.MODEL)

        request = urlopen.call_args_list[1].args[0]
        self.assertEqual(request.full_url, f"{manager.API_ROOT}/api/pull")
        self.assertEqual(json.loads(request.data), {"name": self.MODEL, "stream": True})
        warmup_payload = json.loads(urlopen.call_args_list[2].args[0].data)
        self.assertEqual(warmup_payload["keep_alive"], -1)
        self.assertEqual(warmup_payload["options"]["num_gpu"], 0)

    def test_stops_only_server_process_started_by_manager(self):
        manager = self.make_manager()
        process = Mock()
        process.pid = 12345
        process.poll.return_value = None
        manager._owned_process = process

        with (
            patch("ollama_manager.os.name", "nt"),
            patch("ollama_manager.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            manager.stop()

        run.assert_called_once_with(
            ["taskkill", "/PID", "12345", "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )
        process.terminate.assert_not_called()
        process.wait.assert_called_once_with(timeout=5)

    def test_falls_back_to_parent_termination_if_tree_kill_fails(self):
        manager = self.make_manager()
        process = Mock()
        process.pid = 12345
        process.poll.return_value = None
        manager._owned_process = process

        with (
            patch("ollama_manager.os.name", "nt"),
            patch("ollama_manager.subprocess.run") as run,
        ):
            run.return_value.returncode = 1
            run.return_value.stderr = "access denied"
            manager.stop()

        run.assert_called_once()
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=5)

    def test_starts_and_owns_server_when_auto_start_is_enabled(self):
        manager = self.make_manager()
        process = Mock()
        process.poll.return_value = None
        manager._find_executable = Mock(return_value="ollama")
        manager._get_models = Mock(
            side_effect=(
                None,
                [{"name": self.MODEL, "model": self.MODEL}],
            )
        )

        with patch("ollama_manager.subprocess.Popen", return_value=process) as popen:
            with patch(
                "ollama_manager.urllib.request.urlopen",
                return_value=FakeResponse(json.dumps({"message": {}}).encode("utf-8")),
            ):
                with patch("ollama_manager.time.sleep"):
                    manager.prepare(True, False, self.MODEL)

        popen.assert_called_once()
        self.assertIs(manager._owned_process, process)
        with (
            patch("ollama_manager.os.name", "nt"),
            patch("ollama_manager.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            manager.stop()
        process.terminate.assert_not_called()
        run.assert_called_once()

    def test_reports_missing_server_when_auto_start_is_disabled(self):
        manager = self.make_manager()

        with patch(
            "ollama_manager.urllib.request.urlopen",
            side_effect=ConnectionError("connection refused"),
        ):
            with self.assertRaisesRegex(ConnectionError, "Enable"):
                manager.prepare(False, True, self.MODEL)

    def test_missing_model_without_download_setting_is_reported(self):
        manager = self.make_manager()

        with patch(
            "ollama_manager.urllib.request.urlopen",
            return_value=FakeResponse(b'{"models": []}'),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "Download intent model"):
                manager.prepare(True, False, self.MODEL)

    def test_runtime_settings_reconfigure_without_restarting_the_app(self):
        manager = self.make_manager()
        first_completed = Event()
        second_completed = Event()
        calls = []

        def fake_prepare(*settings):
            calls.append(settings)
            if len(calls) == 1:
                first_completed.set()
            elif len(calls) == 2:
                second_completed.set()

        with patch.object(manager, "prepare", side_effect=fake_prepare):
            manager.update_settings(True, False, self.MODEL, True, 4)
            self.assertTrue(first_completed.wait(2))
            manager.update_settings(False, False, self.MODEL, True, 6)
            self.assertTrue(second_completed.wait(2))
            manager.stop()
            if manager._startup_thread is not None:
                manager._startup_thread.join(timeout=2)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][-1], 4)
        self.assertEqual(calls[1][-1], 6)


if __name__ == "__main__":
    unittest.main()
