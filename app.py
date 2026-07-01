"""
app.py
------
Streamlit front-end for the Research Agent.

Run with:
    uv run streamlit run src/research_agent/app.py
"""

import sys
from pathlib import Path

# Make sure "research_agent" is importable when Streamlit runs this file directly.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.config import get_llm, settings
from src.graph import build_graph

# ---------------------------------------------------------------- PAGE SETUP
st.set_page_config(
    page_title="Research Agent",
    page_icon="🔎",
    layout="centered",
)

st.markdown(
    """
    <style>
        .main .block-container {padding-top: 2rem; max-width: 780px;}
        .report-card {
            background-color: rgba(120, 120, 120, 0.06);
            border-radius: 12px;
            padding: 1.5rem 1.75rem;
            border: 1px solid rgba(120, 120, 120, 0.15);
        }
        .step-done {color: #2e7d32; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔎 Research Agent")
st.caption("Collects information from the web and summarizes it into a report — powered by LangGraph, Groq & Google Gemini.")

# -------------------------------------------------------------- SIDEBAR
with st.sidebar:
    st.header("⚙️ Settings")

    provider = st.selectbox(
        "LLM Provider",
        options=["groq", "google"],
        format_func=lambda p: "Groq (Llama 3.3 — fast)" if p == "groq" else "Google (Gemini 2.0 Flash)",
    )

    st.markdown("**API Key**")
    st.caption(
        "Leave blank to use the key from your `.env` file. "
        "Or paste one here to use it just for this session."
    )
    manual_key = st.text_input(
        f"{provider.upper()} API key (optional)",
        type="password",
        placeholder="Paste key here if not set in .env",
    )

    max_results = st.slider("Search results per query", min_value=3, max_value=10, value=5)

    st.divider()
    st.caption("Get free keys:")
    st.markdown("- [Groq Console](https://console.groq.com/keys)")
    st.markdown("- [Google AI Studio](https://aistudio.google.com/app/apikey)")

# -------------------------------------------------------------- MAIN INPUT
topic = st.text_area(
    "What do you want researched?",
    placeholder="e.g. Latest advances in solid-state batteries for EVs",
    height=90,
)

run_clicked = st.button("Run Research", type="primary", use_container_width=True)

# -------------------------------------------------------------- EXECUTION
if run_clicked:
    if not topic.strip():
        st.warning("Please enter a topic first.")
        st.stop()

    try:
        llm = get_llm(provider, api_key=manual_key or None)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Patch the search tool's default result count from the sidebar slider.
    import src.tools as tools_module
    original_search = tools_module.search_web
    tools_module.search_web = lambda query, max_results=max_results: original_search(query, max_results)

    app = build_graph(llm)
    state = {"topic": topic, "queries": [], "raw_results": [], "report": "", "log": []}

    status_box = st.status("Starting research...", expanded=True)
    report_text = ""

    try:
        # .stream() yields incremental state updates, one per graph node,
        # which lets us show live progress instead of one long blank wait.
        for update in app.stream(state):
            for node_name, node_output in update.items():
                for line in node_output.get("log", []):
                    status_box.write(f"✅ {line}")
                if "queries" in node_output:
                    status_box.write("**Planned queries:** " + ", ".join(node_output["queries"]))
                if "report" in node_output and node_output["report"]:
                    report_text = node_output["report"]

        status_box.update(label="Research complete!", state="complete", expanded=False)

    except Exception as e:
        status_box.update(label="Something went wrong", state="error")
        st.error(f"Error while running the agent: {e}")
        st.stop()
    finally:
        tools_module.search_web = original_search  # restore original

    if report_text:
        st.subheader("📄 Report")
        st.markdown(f'<div class="report-card">{report_text}</div>', unsafe_allow_html=True)

        st.download_button(
            "⬇️ Download report as Markdown",
            data=report_text,
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.warning("No report was generated. Try a different topic or check your API key.")

# -------------------------------------------------------------- FOOTER
st.divider()
st.caption("Built with Streamlit, LangGraph, LangChain, Groq & Google Gemini.")