import json
import os
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from streamlit.errors import StreamlitSecretNotFoundError


load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "appointments.csv"
PROMPTS_PATH = ROOT / "prompts"
REQUIRED_COLUMNS = [
    "appointment_id",
    "department",
    "weekday",
    "time_slot",
    "days_booked_ahead",
    "sms_sent",
    "no_show",
]
WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
TIME_SLOTS = ["Morning", "Afternoon", "Evening"]
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
LEAD_TIME_BUCKETS = [
    "Same-day (0d)",
    "1-3 days",
    "4-7 days",
    "8-14 days",
    "15+ days",
]
SMS_LIMIT = 160
MEDICAL_TERM_PATTERN = re.compile(
    r"\b(?:"
    r"diagnos(?:is|es|e|ed|ing)|treatments?|symptoms?|prescriptions?|"
    r"medications?|medicines?|diseases?|illnesses?|therap(?:y|ies)|"
    r"prognos(?:is|es)|infections?|disorders?|syndromes?|"
    r"medical advice|medical|clinical|health condition|health conditions|"
    r"checkups?|wellness"
    r")\b",
    flags=re.IGNORECASE,
)


def get_groq_api_key() -> str:
    """Prefer Streamlit secrets, then fall back to the local environment."""
    try:
        secret_key = normalize_api_key(st.secrets.get("GROQ_API_KEY", ""))
    except StreamlitSecretNotFoundError:
        secret_key = ""
    if secret_key:
        return secret_key
    return normalize_api_key(os.getenv("GROQ_API_KEY", ""))


def normalize_api_key(value: Any) -> str:
    key = str(value or "").strip()
    if key.lower() == "your_groq_api_key_here":
        return ""
    return key


def get_default_model_index() -> int:
    configured_model = os.getenv("GROQ_MODEL", "").strip()
    return GROQ_MODELS.index(configured_model) if configured_model in GROQ_MODELS else 0


def read_csv(source: Any) -> pd.DataFrame:
    """Read and validate the uploaded or bundled CSV."""
    try:
        frame = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty. Add a header and appointment rows.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        raise ValueError(f"The CSV could not be read. Check that it is a valid CSV file. Details: {exc}") from exc

    if frame.empty:
        raise ValueError("The CSV contains no appointment records.")

    frame.columns = [str(column).strip() for column in frame.columns]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {', '.join(missing_columns)}.")

    frame = frame[REQUIRED_COLUMNS].copy()
    text_columns = [
        "appointment_id",
        "department",
        "weekday",
        "time_slot",
        "sms_sent",
        "no_show",
    ]
    for column in text_columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    frame["weekday"] = frame["weekday"].str.title()
    frame["time_slot"] = frame["time_slot"].str.title()
    frame["sms_sent"] = frame["sms_sent"].str.title()
    frame["no_show"] = frame["no_show"].str.title()
    frame["days_booked_ahead"] = pd.to_numeric(
        frame["days_booked_ahead"], errors="coerce"
    )

    valid_rows = (
        frame["appointment_id"].ne("")
        & frame["department"].ne("")
        & frame["weekday"].isin(WEEKDAYS)
        & frame["time_slot"].isin(TIME_SLOTS)
        & frame["sms_sent"].isin(["Yes", "No"])
        & frame["no_show"].isin(["Yes", "No"])
        & frame["days_booked_ahead"].notna()
        & frame["days_booked_ahead"].ge(0)
    )
    invalid_count = int((~valid_rows).sum())
    if invalid_count:
        st.warning(
            f"Skipped {invalid_count} row(s) with missing or invalid values."
        )
    frame = frame.loc[valid_rows].copy()
    if frame.empty:
        raise ValueError("No valid appointment records remain after checking the data.")

    frame["days_booked_ahead"] = frame["days_booked_ahead"].astype(int)
    frame["is_no_show"] = frame["no_show"].eq("Yes").astype(int)
    return frame


def grouped_metrics(
    frame: pd.DataFrame, column: str, categories: list[str] | None = None
) -> pd.DataFrame:
    grouped = frame.groupby(column)["is_no_show"].agg(
        appointments="count", no_shows="sum"
    )
    if categories is not None:
        grouped = grouped.reindex(categories, fill_value=0)
    grouped["no_show_rate_%"] = np.where(
        grouped["appointments"].gt(0),
        (grouped["no_shows"] / grouped["appointments"] * 100).round(1),
        np.nan,
    )
    return grouped


def calculate_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute all reported counts, rates, averages, and buckets with pandas."""
    total_appointments = int(len(frame))
    total_no_shows = int(frame["is_no_show"].sum())
    overall_rate = round(total_no_shows / total_appointments * 100, 1)

    lead_frame = frame.copy()
    lead_frame["lead_time_bucket"] = pd.cut(
        lead_frame["days_booked_ahead"],
        bins=[-1, 0, 3, 7, 14, np.inf],
        labels=LEAD_TIME_BUCKETS,
    )
    lead_metrics = grouped_metrics(lead_frame, "lead_time_bucket", LEAD_TIME_BUCKETS)

    no_show_lead = frame.loc[frame["is_no_show"].eq(1), "days_booked_ahead"]
    attended_lead = frame.loc[frame["is_no_show"].eq(0), "days_booked_ahead"]

    weekday_counts = pd.crosstab(frame["weekday"], frame["time_slot"]).reindex(
        index=WEEKDAYS, columns=TIME_SLOTS, fill_value=0
    )
    weekday_no_shows = pd.crosstab(
        frame["weekday"],
        frame["time_slot"],
        values=frame["is_no_show"],
        aggfunc="sum",
    ).reindex(index=WEEKDAYS, columns=TIME_SLOTS, fill_value=0)
    heatmap_rates = weekday_no_shows.divide(weekday_counts.where(weekday_counts.ne(0))).mul(100)

    return {
        "total_appointments": total_appointments,
        "total_no_shows": total_no_shows,
        "overall_rate": overall_rate,
        "weekday": grouped_metrics(frame, "weekday", WEEKDAYS),
        "time_slot": grouped_metrics(frame, "time_slot", TIME_SLOTS),
        "lead_time": lead_metrics,
        "sms_sent": grouped_metrics(frame, "sms_sent", ["Yes", "No"]),
        "department": grouped_metrics(frame, "department").sort_values(
            "appointments", ascending=False
        ),
        "average_lead_no_show": (
            float(no_show_lead.mean()) if not no_show_lead.empty else None
        ),
        "average_lead_attended": (
            float(attended_lead.mean()) if not attended_lead.empty else None
        ),
        "heatmap_rates": heatmap_rates,
        "heatmap_counts": weekday_counts,
    }


def _rate_text(rate: Any) -> str:
    return f"{rate:.1f}%" if pd.notna(rate) else "No appointments"


def build_aggregated_summary(metrics: dict[str, Any]) -> str:
    """Build a non-identifying payload with grouped statistics only."""
    lines = [
        f"Total appointments: {metrics['total_appointments']}",
        f"Total no-shows: {metrics['total_no_shows']}",
        f"Overall no-show rate: {metrics['overall_rate']:.1f}%",
        "Average days booked ahead for no-shows: "
        + (
            f"{metrics['average_lead_no_show']:.1f}"
            if metrics["average_lead_no_show"] is not None
            else "not available"
        ),
        "Average days booked ahead for attended appointments: "
        + (
            f"{metrics['average_lead_attended']:.1f}"
            if metrics["average_lead_attended"] is not None
            else "not available"
        ),
    ]
    for label, key in [
        ("Weekday", "weekday"),
        ("Time slot", "time_slot"),
        ("Lead-time bucket", "lead_time"),
        ("SMS sent", "sms_sent"),
        ("Department", "department"),
    ]:
        lines.append(f"\nNo-show rates by {label.lower()}:")
        for category, row in metrics[key].iterrows():
            lines.append(
                f"- {category}: {_rate_text(row['no_show_rate_%'])}; "
                f"{int(row['no_shows'])} no-shows / {int(row['appointments'])} appointments"
            )
    return "\n".join(lines)


def draw_heatmap(rates: pd.DataFrame, counts: pd.DataFrame) -> plt.Figure:
    annotations = rates.copy().astype(object)
    for weekday in rates.index:
        for slot in rates.columns:
            count = int(counts.loc[weekday, slot])
            rate = rates.loc[weekday, slot]
            annotations.loc[weekday, slot] = (
                f"{rate:.1f}%\n(n={count})" if count else "No appts\n(n=0)"
            )

    values = rates.to_numpy(dtype=float)
    finite_values = values[np.isfinite(values)]
    vmax = max(60.0, float(finite_values.max())) if finite_values.size else 60.0
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        rates.fillna(0),
        annot=annotations,
        fmt="",
        cmap=sns.color_palette("YlOrRd", as_cmap=True),
        vmin=0,
        vmax=vmax,
        cbar_kws={"label": "No-show rate (%)"},
        linewidths=1,
        linecolor="white",
        ax=axis,
    )
    axis.set_title("No-Show Rate (%) by Weekday and Time Slot")
    axis.set_xlabel("Time slot")
    axis.set_ylabel("Weekday")
    figure.tight_layout()
    return figure


def _strings_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in _strings_in(item)]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings_in(item)]
    return []


def sms_character_status(text: str) -> tuple[str, bool]:
    character_count = len(text)
    return (
        f"{character_count} / {SMS_LIMIT} characters",
        character_count > SMS_LIMIT,
    )


def validate_ai_output(output: Any) -> dict[str, list[str]]:
    """Validate response shape and reject any prohibited clinical language."""
    expected_keys = {"pattern_summary", "sms_templates", "operational_changes"}
    if not isinstance(output, dict) or set(output) != expected_keys:
        raise ValueError("Groq returned invalid JSON: expected exactly the three required sections.")

    for key in expected_keys:
        items = output[key]
        if (
            not isinstance(items, list)
            or len(items) != 3
            or any(not isinstance(item, str) or not item.strip() for item in items)
        ):
            raise ValueError(
                f"Groq returned invalid JSON: '{key}' must contain exactly 3 non-empty strings."
            )

    prohibited_match = MEDICAL_TERM_PATTERN.search(" ".join(_strings_in(output)))
    if prohibited_match:
        raise ValueError(
            "Responsible AI guardrail triggered: prohibited clinical or medical "
            f"language was detected ('{prohibited_match.group(0)}'). The output was blocked."
        )
    return output


def generate_insights(
    api_key: str, summary: str, model: str, prompt_version: str
) -> dict[str, list[str]]:
    system_prompt = (PROMPTS_PATH / "system_prompt.txt").read_text(encoding="utf-8")
    analysis_prompt = (PROMPTS_PATH / prompt_version).read_text(encoding="utf-8")
    user_prompt = analysis_prompt.format(metrics_summary=summary)

    client = Groq(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_completion_tokens=2048,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq rejected the API key. Check GROQ_API_KEY in Streamlit secrets or .env."
        ) from exc
    except RateLimitError as exc:
        raise RuntimeError("Groq rate limit reached. Wait briefly, then try again.") from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Groq. Check the network connection and retry."
        ) from exc
    except APIStatusError as exc:
        detail = str(exc).strip()
        if not detail:
            detail = "Check the selected model and request parameters."
        raise RuntimeError(
            f"Groq API error (HTTP {exc.status_code}): {detail[:500]}"
        ) from exc

    content = (
        response.choices[0].message.content
        if response.choices and response.choices[0].message
        else None
    )
    if not content or not content.strip():
        raise ValueError("Groq returned an empty response.")
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Groq returned malformed JSON. Try again.") from exc
    return validate_ai_output(decoded)


def main() -> None:
    st.set_page_config(
        page_title="Clinic Appointment No-Show Analyzer",
        page_icon="📅",
        layout="wide",
    )
    st.title("Clinic Appointment No-Show Analyzer")
    st.caption(
        "Explore appointment attendance patterns using Pandas and request "
        "privacy-preserving operational suggestions."
    )

    with st.sidebar:
        st.header("Analysis settings")
        model_choice = st.selectbox(
            "Groq model",
            GROQ_MODELS,
            index=get_default_model_index(),
        )
        prompt_version = st.selectbox(
            "Prompt version",
            ["analysis_prompt_v2.txt", "analysis_prompt_v1.txt"],
            format_func=lambda value: value.replace("analysis_prompt_", "").replace(
                ".txt", ""
            ),
        )
        st.caption(
            "Only aggregated counts, averages, percentages, and category labels "
            "are sent to Groq. Appointment IDs and raw rows are not sent."
        )

    upload_column, sample_column = st.columns([3, 1])
    with upload_column:
        uploaded_file = st.file_uploader("Upload an appointments CSV", type=["csv"])
    with sample_column:
        use_sample = st.checkbox(
            "Use bundled dataset",
            value=uploaded_file is None and DATA_PATH.is_file(),
        )

    if uploaded_file is not None:
        data_source = uploaded_file
    elif use_sample and DATA_PATH.is_file():
        data_source = DATA_PATH
    else:
        st.info("Upload a CSV file or select the bundled dataset to begin.")
        st.stop()

    try:
        appointments = read_csv(data_source)
    except ValueError as exc:
        st.error(f"CSV validation error: {exc}")
        st.stop()

    st.subheader("Dataset preview")
    st.dataframe(appointments[REQUIRED_COLUMNS].head(15), width="stretch")

    metrics = calculate_metrics(appointments)
    st.subheader("Pandas-computed overview")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Appointments", metrics["total_appointments"])
    metric_columns[1].metric("No-shows", metrics["total_no_shows"])
    metric_columns[2].metric("Overall no-show rate", f"{metrics['overall_rate']:.1f}%")

    def format_average(value: float | None) -> str:
        return f"{value:.1f} days" if value is not None else "N/A"

    st.caption(
        "Average booking lead time — no-shows: "
        f"{format_average(metrics['average_lead_no_show'])}; attended: "
        f"{format_average(metrics['average_lead_attended'])}"
    )

    tabs = st.tabs(["Weekday", "Time slot", "Lead time", "SMS status", "Department"])
    for tab, key in zip(
        tabs, ["weekday", "time_slot", "lead_time", "sms_sent", "department"]
    ):
        with tab:
            st.dataframe(metrics[key], width="stretch")

    st.subheader("No-show rate heatmap")
    heatmap = draw_heatmap(metrics["heatmap_rates"], metrics["heatmap_counts"])
    st.pyplot(heatmap, width="stretch")
    plt.close(heatmap)

    aggregated_summary = build_aggregated_summary(metrics)
    with st.expander("Preview the aggregated information sent to Groq"):
        st.code(aggregated_summary, language="text")
        st.caption(
            "This preview contains grouped statistics only; individual appointment "
            "rows and appointment IDs are excluded."
        )

    st.subheader("AI summary, SMS templates, and operational recommendations")
    if st.button("Generate AI insights", type="primary"):
        api_key = get_groq_api_key()
        if not api_key:
            st.error(
                "GROQ_API_KEY is missing. Add it to your local .env file or "
                "Streamlit app secrets."
            )
        else:
            try:
                with st.spinner("Generating insights from aggregated statistics..."):
                    insights = generate_insights(
                        api_key,
                        aggregated_summary,
                        model_choice,
                        prompt_version,
                    )
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(str(exc))
            else:
                st.markdown("#### Top patterns")
                for pattern in insights["pattern_summary"]:
                    st.markdown(f"- {pattern}")

                st.markdown("#### SMS reminder templates")
                sms_columns = st.columns(3)
                for index, template in enumerate(insights["sms_templates"]):
                    text = template.strip()
                    count_label, exceeds_limit = sms_character_status(text)
                    with sms_columns[index]:
                        st.info(text)
                        if exceeds_limit:
                            st.warning(
                                f"{count_label} — exceeds the limit."
                            )
                        else:
                            st.caption(count_label)

                st.markdown("#### Operational recommendations")
                for recommendation in insights["operational_changes"]:
                    st.markdown(f"- {recommendation}")


if __name__ == "__main__":
    main()
