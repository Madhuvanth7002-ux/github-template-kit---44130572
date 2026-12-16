# Clinic Appointment No-Show Analyzer

A Streamlit application for reviewing appointment attendance patterns and drafting short, general-purpose reminder messages. Counts, rates, averages, and lead-time buckets are calculated locally with Pandas.

## Problem and dataset

The app helps clinic administrators compare no-show rates by weekday, time slot, booking lead time, SMS reminder status, and department. It visualizes weekday-by-time-slot rates and can request administrative suggestions based on those aggregates.

The bundled `data/appointments.csv` is the appointment sample supplied with this workspace. The assignment describes synthetic or public data; its provenance has not been independently verified. Do not upload real patient records, personal data, or confidential data.

Required columns: `appointment_id`, `department`, `weekday`, `time_slot`, `days_booked_ahead`, `sms_sent`, and `no_show`.

## Features

- Upload a CSV or load the bundled sample; invalid, empty, and missing-column files produce a UI error.
- Preview the data and inspect Pandas-computed summary tables and averages.
- Display a weekday-by-time-slot no-show heatmap. Empty cells are labeled `No appts (n=0)`.
- Preview the grouped statistics prepared for the AI. Raw rows and appointment IDs are not included in that payload.
- Request a plain-language pattern summary, three SMS templates with character counts, and three operational recommendations.

## AI workflow and prompts

The optional AI request uses the official Groq Python SDK and structured JSON output. The default model is `openai/gpt-oss-120b`; `openai/gpt-oss-20b` is also available in the sidebar. Set `GROQ_MODEL` in `.env` to choose either as the initial sidebar selection. Groq receives aggregated category counts, averages, and percentages only. Pandas computes the metrics; the model is instructed not to calculate them.

The original assignment's Llama model IDs were shut down by Groq on August 16, 2026. The app uses Groq's documented GPT-OSS replacements so the model selector remains usable.

Prompt files are in `prompts/`:

- `system_prompt.txt` defines the administrative-only role and output shape.
- `analysis_prompt_v1.txt` is the initial reminder prompt, asking for messages under 160 characters.
- `analysis_prompt_v2.txt` requests a maximum of 145 characters and lists prohibited clinical terms. The UI lets you select either version.

The application validates the response structure, blocks output containing prohibited clinical or medical language, and flags any SMS template over 160 characters. Prompt instructions are not a guarantee of model behavior; the validator remains enabled for either version.

## Responsible AI and privacy

- No medical advice or patient health details are permitted in generated content. The app scans all returned text and rejects prohibited terms before display.
- Individual appointment IDs and raw CSV rows are excluded from the Groq prompt. An expandable preview shows the exact aggregate text sent.
- Use synthetic, non-identifying data only. Do not upload real or confidential records.
- The AI output is intended for operational planning, not as evidence of causation.

## Setup

Python 3.10 or later is required.

From the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your own `GROQ_API_KEY` in `.env`, or configure it in Streamlit secrets. Never commit `.env` or `.streamlit/secrets.toml`.

Run the app:

```powershell
streamlit run app.py
```

The bundled dataset is selected by default when available. Groq features require a valid API key and an internet connection; the local Pandas analysis does not.

## Test results and prompt iteration

See [`test-log.md`](test-log.md) for the test matrix and execution status. Twenty-two automated unit tests and Streamlit smoke checks passed; Groq failure cases were mocked, and no live Groq requests or prompt A/B results are claimed. Run the tests with `py -m unittest discover -s tests -v`. The v2 change has a stricter 145-character target and a larger explicit banned-word list, but its effect on generated outputs still needs to be measured with real test runs.

**Live app:** See [Streamlit Community Cloud deployment](#streamlit-community-cloud) below.
## Streamlit Community Cloud

Live app: [Clinic Appointment No-Show Analyzer](https://madhuvanth7002-ux-github-template-kit---44-streamlit-app-fcggbk.streamlit.app/).

The deployment uses the repository-root `streamlit_app.py` launcher and root `requirements.txt`. This avoids dependency resolution issues with the app's nested folder name, which contains spaces.

The Cloud app is deployed without a Groq API key. The local Pandas analysis works without it; to enable AI insights, add a rotated key privately in the app's Streamlit Secrets settings. Never commit `.env` or `secrets.toml`.
