# Test Log — Clinic Appointment No-Show Analyzer

## Execution summary

- **22 automated unit tests passed** using the project virtual environment.
- **Streamlit AppTest smoke check passed:** the bundled dataset rendered with three metrics and six dataframes and no app exceptions.
- **Missing-key UI check passed:** clicking Generate AI insights without a key displayed the expected error and no app exception.
- No live Groq requests or v1/v2 A/B runs were performed.
- Groq model selection uses `openai/gpt-oss-120b` and `openai/gpt-oss-20b`; the assignment's original Llama IDs were shut down by Groq on 2026-08-16.
- The app honors `GROQ_MODEL` for the initial sidebar selection, uses `max_completion_tokens`, and sets GPT-OSS reasoning effort to low to leave more of the completion budget for the required JSON output.

| ID | Input / scenario | Expected result | Actual result | Status |
|---|---|---|---|---|
| TC-01 | Bundled `data/appointments.csv` | Preview loads and metrics/tables/heatmap render. | AppTest loaded 150 records, showed 3 metrics and 6 dataframes, with no app exceptions. | **PASS** |
| TC-02 | Zero-byte CSV | Clear empty-file error; no traceback. | `read_csv` raises a clear empty-file validation error. | **PASS** |
| TC-03 | Header-only CSV | Clear no-records error. | `read_csv` rejects CSV with no appointment records. | **PASS** |
| TC-04 | Malformed CSV with unterminated quoted field | Clear CSV-read error. | Parser error is converted to a clear validation message. | **PASS** |
| TC-05 | CSV missing `sms_sent` and `no_show` | Error names the missing columns. | Validation error names both columns. | **PASS** |
| TC-06 | Dataset with no appointments in the Evening slot | No division by zero; heatmap labels empty cells `No appts (n=0)`. | Empty rates remain NaN in the table; heatmap labels zero-count cells. | **PASS** |
| TC-07 | One no-show and one attended visit | Average lead times are separately computed. | Averages matched the fixture values (2 and 6 days). | **PASS** |
| TC-08 | Lead-time values 0, 1, 3, 4, 7, 8, 14, and 15 | Values land in the five required buckets. | Bucket counts matched `[1, 2, 2, 2, 1]`. | **PASS** |
| TC-09 | SMS template exactly 160 characters | Count is exactly `160 / 160` with no over-limit warning. | Shared UI status helper returned `160 / 160 characters` and no warning flag. | **PASS** |
| TC-10 | SMS template with 161 characters | UI shows exact count and an over-limit warning. | Shared UI status helper returned `161 / 160 characters` and an over-limit warning flag. | **PASS** |
| TC-11 | Whitespace and lowercase category values | Valid values normalize without being dropped. | Whitespace trimmed and labels normalized in unit test. | **PASS** |
| TC-12 | AI output includes `diagnosis` in each output section | Response rejected before generated text is rendered. | Validator blocked the prohibited term in pattern, SMS, and recommendation arrays. | **PASS** |
| TC-13 | Empty or malformed JSON / incorrect AI item count | Invalid response is rejected with a clear error. | Empty and malformed JSON responses and a section with fewer than three strings were rejected. | **PASS** |
| TC-14 | Missing Groq key or unchanged example placeholder | Clear UI error; no traceback. | AppTest showed the missing `GROQ_API_KEY` message with no app exceptions. | **PASS** |
| TC-15 | Groq request payload and JSON mode | No appointment IDs/raw rows; request uses JSON-object response format. | Mocked Groq call contained only the supplied aggregate summary and requested JSON-object output. | **PASS** |
| TC-16 | Rate limit, invalid key, and connection failures | Clear actionable error without exposing secrets. | Mocked `RateLimitError`, `AuthenticationError`, and `APIConnectionError` returned clear errors. | **PASS** |
| TC-17 | Compare prompt v1 and v2 on repeated requests | Record actual length and prohibited-term results for both prompts. | No A/B runs performed; impact remains unverified. | **Not run** |
| TC-18 | Example placeholder supplied as API key | Treat as missing rather than sending it to Groq. | Placeholder normalization returned an empty key; Streamlit displayed the missing-key message. | **PASS** |
| TC-19 | API key with surrounding whitespace | Trim whitespace before using the configured value. | Normalization test returned a trimmed dummy test string. | **PASS** |
| TC-20 | `.env` sets `GROQ_MODEL=openai/gpt-oss-20b` | Sidebar selects the configured supported model; invalid model falls back safely. | Unit test selected the configured model and defaulted on an unknown model. | **PASS** |
| TC-21 | GPT-OSS completion budget and reasoning effort | Use `max_completion_tokens` with low reasoning effort to leave room for JSON output. | Mocked request used `max_completion_tokens=2048`, `reasoning_effort=low`, and omitted deprecated `max_tokens`. | **PASS** |
| TC-22 | Groq returns HTTP 400 | Preserve the provider's error detail for diagnosis without logging credentials. | Mocked API error message appeared in the surfaced error. | **PASS** |

## Prompt change and honest assessment

Version 1 asks for SMS templates under 160 characters. Version 2 changes the target to a maximum of 145 characters and adds an explicit list of prohibited clinical terms. This is a prompt-design improvement intended to leave a 15-character buffer and reduce disallowed phrasing. It has **not** been empirically validated here; measure both versions over repeated runs before claiming better compliance. The application still checks actual generated output and warns when a message exceeds 160 characters.
