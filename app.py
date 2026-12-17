"""Streamlit interface for the DataCo supply chain analyst."""
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from langchain_groq import ChatGroq

from analyst_engine import (
    DB_FILE, MAX_ROWS, init_database, analyze_question, explain_results,
)

st.set_page_config(page_title="AI Supply Chain Analyst", layout="wide")
st.title("AI-Powered Supply Chain Analyst")
st.caption("Explore DataCo supply chain performance using AI, SQL and charts.")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_groq_models(api_key: str) -> list[str]:
    response = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10,
    )
    response.raise_for_status()
    excluded = ("whisper", "guard", "tts", "playai", "embed")
    return sorted(
        model["id"] for model in response.json().get("data", [])
        if model.get("active", True)
        and not any(tag in model["id"].lower() for tag in excluded)
    )


@st.cache_resource
def get_database(modified_ns):
    return init_database()


with st.sidebar:
    st.header("Configuration")

    api_key = st.text_input(
        "Groq API Key", value=os.getenv("GROQ_API_KEY", ""),
        type="password", help="Create a key at https://console.groq.com/keys",
    ).strip()

    selected_model = ""
    if api_key:
        try:
            models = fetch_groq_models(api_key)
            if models:
                preferred = next(
                    (m for m in ["llama-3.3-70b-versatile", "openai/gpt-oss-120b",
                                 "openai/gpt-oss-20b"] if m in models),
                    models[0]
                )
                selected_model = st.selectbox(
                    "Active Groq Model", models, index=models.index(preferred)
                )
            else:
                st.warning("No chat models found. Check your Groq account.")
        except requests.RequestException as exc:
            st.error(f"Could not load Groq models: {exc}")
            selected_model = st.text_input("Model ID (manual override)")
    else:
        st.info("Enter your Groq key to enable analysis.")

    st.markdown("**Database:** `supply_chain.db`")
    st.caption("Table: supply_chain · read-only connection")

try:
    engine, db = get_database(DB_FILE.stat().st_mtime_ns)
    schema_info = db.get_table_info()
except Exception as exc:
    st.error(f"Database connection failed: {exc}")
    st.info("Put the CSV in the data folder, then run python setup_db.py.")
    st.stop()

with st.sidebar.expander("View Connected Database Schema"):
    st.code(schema_info, language="sql")


def render_chart(df: pd.DataFrame):
    if len(df) <= 1 or df.shape[1] < 2:
        return

    numeric = df.select_dtypes(include="number").columns.tolist()
    dimensions = [c for c in df.columns if c not in numeric]
    if not numeric or not dimensions:
        return

    # Show both comparable shipping-duration metrics together.
    duration_cols = ["avg_actual_shipping_days", "avg_scheduled_shipping_days"]
    if "order_region" in df.columns and all(c in df.columns for c in duration_cols):
        chart_df = df.melt(
            id_vars="order_region", value_vars=duration_cols,
            var_name="duration", value_name="average_days"
        )
        chart_df["duration"] = chart_df["duration"].map({
            "avg_actual_shipping_days": "Actual",
            "avg_scheduled_shipping_days": "Scheduled",
        })
        fig = px.bar(
            chart_df, x="order_region", y="average_days", color="duration",
            barmode="group", title="Actual vs scheduled shipping by region",
            labels={"order_region": "Order region", "average_days": "Average days",
                    "duration": "Shipping duration"}
        )
        st.plotly_chart(fig, use_container_width=True)
        return

    # Keep metric choice separate from the query button so results persist.
    metric = st.selectbox("Chart metric", numeric, key="result_metric")
    time_cols = [
        c for c in dimensions
        if any(t in c.lower() for t in ("date", "month", "day", "year"))
    ]
    x = time_cols[0] if time_cols else dimensions[0]
    other = [c for c in dimensions if c != x]
    color = other[0] if other else None
    if time_cols:
        fig = px.line(
            df.sort_values(x), x=x, y=metric, color=color,
            markers=True, title=f"{metric} over {x}"
        )
    else:
        fig = px.bar(
            df, x=x, y=metric, color=color, barmode="group",
            title=f"{metric} by {x}"
        )
    st.plotly_chart(fig, use_container_width=True)


sample_questions = [
    "What are the total sales by market?",
    "Which shipping mode has the highest late delivery rate for unique orders?",
    "Which product categories generate the highest total sales?",
    "Compare average actual and scheduled shipping duration by region for unique orders.",
    "Show monthly sales trends.",
    "How many unique orders are there in each market?",
]

selected_sample = st.selectbox(
    "Choose a sample question", [""] + sample_questions
)
custom_question = st.text_input(
    "Or type your own question", placeholder="Ask a question about the data"
)
question = custom_question.strip() or selected_sample

if st.button("Analyze Data", type="primary"):
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("result_metric", None)

    if not question:
        st.warning("Choose or enter a question.")
    elif not api_key or not selected_model:
        st.warning("Enter a valid Groq API key and choose a model.")
    else:
        try:
            llm = ChatGroq(model=selected_model, temperature=0, api_key=api_key)
            with st.spinner("Preparing, validating and executing SQL…"):
                sql_query, df, retries = analyze_question(
                    llm, engine, schema_info, question
                )

            summary, summary_error = "", ""
            if not df.empty:
                try:
                    with st.spinner("Summarizing results…"):
                        summary = explain_results(llm, question, sql_query, df)
                except Exception:
                    summary_error = (
                        "The query succeeded, but the AI summary failed. "
                        "You can still inspect the SQL and results."
                    )

            st.session_state["analysis_result"] = {
                "question": question, "sql": sql_query, "df": df,
                "summary": summary, "summary_error": summary_error,
                "retries": retries,
            }
        except Exception as exc:
            st.error(f"Analysis stopped: {exc}")

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    df = result["df"]
    st.subheader("Analysis results")
    st.caption(result["question"])
    st.caption("Query source: " + df.attrs.get("query_source", "AI-generated SQL"))
    if result["retries"]:
        st.info("The first generated SQL failed and was corrected on retry.")
    if df.empty:
        st.warning("The query returned no matching records.")
    else:
        if result["summary_error"]:
            st.warning(result["summary_error"])
        if result["summary"]:
            st.markdown("**Key insights**")
            st.write(result["summary"])
        if df.attrs.get("truncated"):
            st.warning(f"Only the first {MAX_ROWS:,} result rows are displayed.")
        if len(df) > 40:
            st.caption("The AI summary uses a preview of the first 40 rows.")
        render_chart(df)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download results CSV", df.to_csv(index=False),
            file_name="supply_chain_results.csv", mime="text/csv"
        )

    with st.expander("View Validated SQL Query"):
        st.code(result["sql"], language="sql")
