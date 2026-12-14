import json
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

import app


def valid_ai_output() -> dict[str, list[str]]:
    return {
        "pattern_summary": ["Pattern one.", "Pattern two.", "Pattern three."],
        "sms_templates": ["Reminder one.", "Reminder two.", "Reminder three."],
        "operational_changes": ["Change one.", "Change two.", "Change three."],
    }


def csv_for_days(days: list[int]) -> StringIO:
    rows = pd.DataFrame(
        {
            "appointment_id": [f"TEST-{index}" for index in range(len(days))],
            "department": ["General"] * len(days),
            "weekday": ["Monday"] * len(days),
            "time_slot": ["Morning"] * len(days),
            "days_booked_ahead": days,
            "sms_sent": ["Yes"] * len(days),
            "no_show": ["No"] * len(days),
        }
    )
    return StringIO(rows.to_csv(index=False))


class ApiKeyTests(TestCase):
    def test_example_placeholder_is_not_used_as_a_credential(self) -> None:
        self.assertEqual(app.normalize_api_key("your_groq_api_key_here"), "")

    def test_api_key_whitespace_is_trimmed(self) -> None:
        self.assertEqual(app.normalize_api_key("  gsk_test_only  "), "gsk_test_only")

    def test_configured_groq_model_selects_default_or_safe_fallback(self) -> None:
        with patch.dict("os.environ", {"GROQ_MODEL": "openai/gpt-oss-20b"}):
            self.assertEqual(app.get_default_model_index(), 1)
        with patch.dict("os.environ", {"GROQ_MODEL": "unknown-model"}):
            self.assertEqual(app.get_default_model_index(), 0)


class CsvValidationTests(TestCase):
    def test_bundled_dataset_loads(self) -> None:
        frame = app.read_csv(app.DATA_PATH)
        self.assertEqual(len(frame), 150)
        self.assertEqual(frame.columns.tolist(), app.REQUIRED_COLUMNS + ["is_no_show"])

    def test_empty_csv_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            app.read_csv(StringIO(""))

    def test_header_only_csv_is_rejected(self) -> None:
        headers = ",".join(app.REQUIRED_COLUMNS)
        with self.assertRaisesRegex(ValueError, "no appointment records"):
            app.read_csv(StringIO(headers))

    def test_missing_columns_are_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "sms_sent, no_show"):
            app.read_csv(
                StringIO(
                    "appointment_id,department,weekday,time_slot,days_booked_ahead\n"
                    "TEST-1,General,Monday,Morning,2\n"
                )
            )

    def test_malformed_csv_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid CSV"):
            app.read_csv(StringIO('first,second\n"unterminated,2'))

    def test_text_values_are_trimmed_and_normalized(self) -> None:
        frame = app.read_csv(
            StringIO(
                "appointment_id,department,weekday,time_slot,days_booked_ahead,"
                "sms_sent,no_show\n"
                "TEST-1, General , monday , morning ,0, yes , no\n"
            )
        )
        self.assertEqual(frame.loc[0, "department"], "General")
        self.assertEqual(frame.loc[0, "weekday"], "Monday")
        self.assertEqual(frame.loc[0, "time_slot"], "Morning")
        self.assertEqual(frame.loc[0, "sms_sent"], "Yes")


class AnalyticsTests(TestCase):
    def setUp(self) -> None:
        self.frame = app.read_csv(app.DATA_PATH)

    def test_zero_appointment_time_slot_is_safe_and_labeled(self) -> None:
        frame = self.frame.loc[self.frame["time_slot"] != "Evening"]
        metrics = app.calculate_metrics(frame)
        self.assertEqual(metrics["time_slot"].loc["Evening", "appointments"], 0)
        self.assertTrue(pd.isna(metrics["time_slot"].loc["Evening", "no_show_rate_%"]))
        figure = app.draw_heatmap(metrics["heatmap_rates"], metrics["heatmap_counts"])
        labels = [text.get_text() for text in figure.axes[0].texts]
        self.assertIn("No appts\n(n=0)", labels)

    def test_lead_time_bucket_boundaries(self) -> None:
        metrics = app.calculate_metrics(app.read_csv(csv_for_days([0, 1, 3, 4, 7, 8, 14, 15])))
        self.assertEqual(
            metrics["lead_time"]["appointments"].tolist(),
            [1, 2, 2, 2, 1],
        )

    def test_average_lead_times_by_attendance(self) -> None:
        data = pd.DataFrame(
            {
                "appointment_id": ["TEST-1", "TEST-2"],
                "department": ["General", "General"],
                "weekday": ["Monday", "Tuesday"],
                "time_slot": ["Morning", "Morning"],
                "days_booked_ahead": [2, 6],
                "sms_sent": ["Yes", "No"],
                "no_show": ["Yes", "No"],
            }
        )
        metrics = app.calculate_metrics(
            app.read_csv(StringIO(data.to_csv(index=False)))
        )
        self.assertEqual(metrics["average_lead_no_show"], 2.0)
        self.assertEqual(metrics["average_lead_attended"], 6.0)

    def test_aggregate_summary_contains_no_appointment_ids(self) -> None:
        summary = app.build_aggregated_summary(app.calculate_metrics(self.frame))
        self.assertNotIn("APT-", summary)
        self.assertNotIn("appointment_id", summary)
        self.assertIn("Overall no-show rate:", summary)


class AiOutputTests(TestCase):
    def test_valid_structured_output_is_accepted(self) -> None:
        self.assertEqual(app.validate_ai_output(valid_ai_output()), valid_ai_output())

    def test_medical_terms_in_each_output_section_are_blocked(self) -> None:
        for section in (
            "pattern_summary",
            "sms_templates",
            "operational_changes",
        ):
            with self.subTest(section=section):
                output = valid_ai_output()
                output[section][0] = "Ask about a diagnosis."
                with self.assertRaisesRegex(ValueError, "Responsible AI guardrail"):
                    app.validate_ai_output(output)

    def test_wrong_output_shape_is_rejected(self) -> None:
        output = valid_ai_output()
        output["sms_templates"].pop()
        with self.assertRaisesRegex(ValueError, "exactly 3 non-empty strings"):
            app.validate_ai_output(output)

    @patch("app.Groq")
    def test_empty_and_malformed_json_responses_are_rejected(
        self, groq_class: Mock
    ) -> None:
        client = Mock()
        groq_class.return_value = client
        for content, message in (
            (None, "empty response"),
            ("{invalid", "malformed JSON"),
        ):
            with self.subTest(content=content):
                client.chat.completions.create.return_value = SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=content)
                        )
                    ]
                )
                with self.assertRaisesRegex(ValueError, message):
                    app.generate_insights(
                        "test-key",
                        "Total appointments: 1",
                        "openai/gpt-oss-120b",
                        "analysis_prompt_v2.txt",
                    )

    def test_over_limit_template_is_returned_for_ui_warning(self) -> None:
        output = valid_ai_output()
        output["sms_templates"][0] = "x" * 161
        accepted = app.validate_ai_output(output)
        self.assertGreater(len(accepted["sms_templates"][0]), app.SMS_LIMIT)

    def test_sms_character_status_at_and_over_limit(self) -> None:
        self.assertEqual(
            app.sms_character_status("x" * 160),
            ("160 / 160 characters", False),
        )
        self.assertEqual(
            app.sms_character_status("x" * 161),
            ("161 / 160 characters", True),
        )

    @patch("app.Groq")
    def test_groq_receives_only_aggregate_payload_and_json_mode(
        self, groq_class: Mock
    ) -> None:
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(valid_ai_output()))
                )
            ]
        )
        client = Mock()
        client.chat.completions.create.return_value = response
        groq_class.return_value = client

        app.generate_insights(
            "test-key",
            "Total appointments: 1\nNo-show rate: 0%",
            "openai/gpt-oss-120b",
            "analysis_prompt_v2.txt",
        )

        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-120b")
        self.assertEqual(request["max_completion_tokens"], 2048)
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertNotIn("max_tokens", request)
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("APT-", request["messages"][1]["content"])

    @patch("app.Groq")
    def test_bad_request_error_detail_is_preserved(
        self, groq_class: Mock
    ) -> None:
        response = Mock(status_code=400, request=Mock())
        error = APIStatusError(
            "unsupported request parameter",
            response=response,
            body={"error": {"message": "unsupported request parameter"}},
        )
        client = Mock()
        client.chat.completions.create.side_effect = error
        groq_class.return_value = client
        with self.assertRaisesRegex(RuntimeError, "unsupported request parameter"):
            app.generate_insights(
                "test-key",
                "Total appointments: 1",
                "openai/gpt-oss-20b",
                "analysis_prompt_v2.txt",
            )

    @patch("app.Groq")
    def test_groq_api_errors_are_converted_to_clear_messages(
        self, groq_class: Mock
    ) -> None:
        response = Mock(status_code=401, request=Mock())
        errors = [
            (
                AuthenticationError(
                    "invalid key", response=response, body=None
                ),
                "Groq rejected the API key",
            ),
            (
                RateLimitError("limited", response=response, body=None),
                "Groq rate limit reached",
            ),
            (
                APIConnectionError(message="offline", request=Mock()),
                "Could not connect to Groq",
            ),
        ]
        client = Mock()
        groq_class.return_value = client

        for error, message in errors:
            with self.subTest(error=type(error).__name__):
                client.chat.completions.create.side_effect = error
                with self.assertRaisesRegex(RuntimeError, message):
                    app.generate_insights(
                        "test-key",
                        "Total appointments: 1",
                        "openai/gpt-oss-120b",
                        "analysis_prompt_v2.txt",
                    )
