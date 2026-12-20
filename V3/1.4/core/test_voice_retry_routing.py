import unittest
from unittest.mock import patch

from main import JesterAssistantApp


class FakeActionExecutor:
    def __init__(self, successful_attempt=None, retry_qualified=True):
        self.successful_attempt = successful_attempt
        self.retry_qualified = retry_qualified
        self.calls = []
        self.retry_qualification_calls = []
        self.unresolved_records = []
        self.last_command_diagnostics = {}

    def execute_command(
        self,
        transcript,
        audio_samples,
        *,
        allow_intent_model,
        record_unresolved,
    ):
        self.calls.append(
            {
                "transcript": transcript,
                "allow_intent_model": allow_intent_model,
                "record_unresolved": record_unresolved,
            }
        )
        if len(self.calls) == self.successful_attempt:
            self.last_command_diagnostics = {
                "selected_action_id": "radar.settings.target_size.small",
                "resolution_method": "local_intent_model",
            }
            return ["[ACTION] -> Selected target size."]
        self.last_command_diagnostics = {
            "selected_action_id": None,
            "resolution_method": "unresolved",
        }
        return ['[ACTION] -> No matching keystroke found for: "unknown".']

    @staticmethod
    def get_recognition_domain(transcript):
        return "radar" if transcript.lower().startswith("radar") else None

    def has_recognition_retry_evidence(self, transcript):
        self.retry_qualification_calls.append(transcript)
        return self.retry_qualified

    @staticmethod
    def _apply_voice_vocabulary(transcript):
        return transcript

    def record_unresolved_command(self, transcript, audio_samples, parser_text):
        self.unresolved_records.append((transcript, audio_samples, parser_text))


class FakeVoiceEngine:
    def __init__(self, transcript):
        self.transcript = transcript
        self.calls = []

    def retranscribe_audio(self, audio_samples, domain, transcript):
        self.calls.append((audio_samples, domain, transcript))
        return {
            "transcript": self.transcript,
            "domain": domain,
            "hotwords": "test vocabulary",
            "prompt": "DCS F-14:",
            "inference_device": "cpu",
            "duration_seconds": 0.1,
        }


class VoiceRetryRoutingTests(unittest.TestCase):
    def _make_app(
        self,
        retry_transcript,
        successful_attempt=None,
        retry_qualified=True,
    ):
        app = JesterAssistantApp.__new__(JesterAssistantApp)
        app.action_executor = FakeActionExecutor(
            successful_attempt,
            retry_qualified,
        )
        app.voice_engine = FakeVoiceEngine(retry_transcript)
        app.log_state = lambda _message: None
        app.record_training_audio = False
        app.dcs_notification_enabled = False
        app.recognition_results = []
        app._record_recognition_result = (
            lambda *args: app.recognition_results.append(args)
        )
        return app

    def test_category_prefix_selects_targeted_retry_before_ollama(self):
        app = self._make_app(
            "Radar target size small",
            successful_attempt=3,
        )
        audio = [0.0, 0.1]
        metadata = {
            "transcription_status": "ok",
            "transcript": "Radar target size sml",
        }

        app.handle_voice_transcript(
            '[Jester Voice] You said: "Radar target size sml"',
            audio,
            metadata,
        )

        self.assertEqual(
            app.voice_engine.calls,
            [(audio, "radar", "Radar target size sml")],
        )
        self.assertEqual(
            [call["allow_intent_model"] for call in app.action_executor.calls],
            [False, False, True],
        )
        self.assertEqual(
            [call["record_unresolved"] for call in app.action_executor.calls],
            [False, False, False],
        )
        self.assertEqual(app.action_executor.unresolved_records, [])
        self.assertEqual(
            app.recognition_results[0][1],
            "Radar target size small",
        )

    def test_unqualified_transcript_skips_retry_and_intent_model(self):
        app = self._make_app(
            "unused retry",
            retry_qualified=False,
        )
        audio = [0.0, 0.1]
        metadata = {
            "transcription_status": "ok",
            "transcript": "Jester, Radio",
        }

        app.handle_voice_transcript(
            '[Jester Voice] You said: "Jester, Radio"',
            audio,
            metadata,
        )

        self.assertEqual(
            app.action_executor.retry_qualification_calls,
            ["Jester, Radio"],
        )
        self.assertEqual(len(app.action_executor.calls), 1)
        self.assertFalse(app.action_executor.calls[0]["allow_intent_model"])
        self.assertEqual(app.voice_engine.calls, [])
        self.assertEqual(app.action_executor.unresolved_records, [])
        self.assertEqual(
            metadata["retry"],
            {
                "attempted": False,
                "domain": None,
                "reason": "unqualified_transcript",
            },
        )

    def test_generic_retry_then_ollama_records_only_final_failure(self):
        app = self._make_app("tatapo salute")
        audio = [0.0, 0.1]
        metadata = {
            "transcription_status": "ok",
            "transcript": "tatapo salute",
        }

        app.handle_voice_transcript(
            '[Jester Voice] You said: "tatapo salute"',
            audio,
            metadata,
        )

        self.assertEqual(app.voice_engine.calls[0][1], None)
        self.assertEqual(
            [call["allow_intent_model"] for call in app.action_executor.calls],
            [False, False, True],
        )
        self.assertEqual(
            app.action_executor.unresolved_records,
            [("tatapo salute", audio, "tatapo salute")],
        )

    def test_notice_only_after_final_unmatched_attempt_when_enabled(self):
        app = self._make_app("unknown")
        app.dcs_notification_enabled = True
        metadata = {"transcription_status": "ok", "transcript": "unknown"}
        with patch("main.notify_unmatched_command") as notify:
            app.handle_voice_transcript("test", [0.1], metadata)
        self.assertEqual(len(app.action_executor.calls), 3)
        notify.assert_called_once_with()

    def test_notice_is_off_by_default_and_skipped_after_successful_retry(self):
        for enabled, successful_attempt in ((False, None), (True, 2), (True, 3)):
            with self.subTest(enabled=enabled, attempt=successful_attempt):
                app = self._make_app("unknown", successful_attempt)
                app.dcs_notification_enabled = enabled
                metadata = {"transcription_status": "ok", "transcript": "unknown"}
                with patch("main.notify_unmatched_command") as notify:
                    app.handle_voice_transcript("test", [0.1], metadata)
                notify.assert_not_called()

    def test_notice_is_not_sent_for_suppressed_or_transcription_errors(self):
        app = self._make_app("unused")
        app.dcs_notification_enabled = True
        app.action_executor.execute_command = lambda *args, **kwargs: [
            "[ACTION] Keystroke suppressed."
        ]
        app.action_executor.last_command_diagnostics = {"selected_action_id": None}
        with patch("main.notify_unmatched_command") as notify:
            app.handle_voice_transcript(
                "test", [0.1], {"transcription_status": "ok", "transcript": "test"}
            )
            app.handle_voice_transcript(
                "test", [0.1], {"transcription_status": "error", "transcript": ""}
            )
        notify.assert_not_called()

    def test_notice_transport_error_is_logged_without_losing_result(self):
        app = self._make_app("unknown", retry_qualified=False)
        app.dcs_notification_enabled = True
        messages = []
        app.log_state = messages.append
        with patch("main.notify_unmatched_command", side_effect=OSError("offline")):
            app.handle_voice_transcript(
                "test", [0.1], {"transcription_status": "ok", "transcript": "unknown"}
            )
        self.assertTrue(any("DCS NOTIFICATION ERROR" in line for line in messages))
        self.assertEqual(app.recognition_results[0][3], "suppressed_or_unresolved")


if __name__ == "__main__":
    unittest.main()
