import contextlib
import io
import json
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class ParakeetCpuOnlyTests(unittest.TestCase):
    def test_worker_pins_model_to_cpu_without_cuda_detection(self):
        model_devices = []
        thread_limits = []

        class FakeASRModel:
            @classmethod
            def from_pretrained(cls, model_name):
                self.assertEqual(model_name, "nvidia/parakeet-tdt-0.6b-v2")
                return cls()

            def to(self, device):
                model_devices.append(device)
                return self

        fake_torch = ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(
            is_available=Mock(
                side_effect=AssertionError("ASR must not query CUDA.")
            )
        )
        fake_torch.device = lambda name: name
        fake_torch.set_num_threads = thread_limits.append

        fake_nemo = ModuleType("nemo")
        fake_nemo.__path__ = []
        fake_collections = ModuleType("nemo.collections")
        fake_collections.__path__ = []
        fake_asr = ModuleType("nemo.collections.asr")
        fake_asr.models = SimpleNamespace(ASRModel=FakeASRModel)
        fake_collections.asr = fake_asr

        output = io.StringIO()
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "nemo": fake_nemo,
                    "nemo.collections": fake_collections,
                    "nemo.collections.asr": fake_asr,
                },
            ),
            patch.dict(os.environ, {"VOX_DCS_CPU_INFERENCE_THREADS": "6"}),
            patch("sys.stdin", io.StringIO("")),
            contextlib.redirect_stdout(output),
        ):
            with self.assertRaises(SystemExit) as exit_context:
                runpy.run_path(
                    str(Path(__file__).with_name("parakeet_worker.py")),
                    run_name="__main__",
                )

        self.assertEqual(exit_context.exception.code, 0)
        response = json.loads(output.getvalue())
        self.assertEqual(response, {"type": "ready", "device": "cpu"})
        self.assertEqual(model_devices, ["cpu"])
        self.assertEqual(thread_limits, [6])
        fake_torch.cuda.is_available.assert_not_called()


if __name__ == "__main__":
    unittest.main()
