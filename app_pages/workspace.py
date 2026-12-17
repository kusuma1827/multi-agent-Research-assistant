from datetime import datetime
import re

import streamlit as st

import run_pipeline
import ui_helpers

EXAMPLE_TOPICS = [
    "TCP congestion control in computer networks",
    "Agentic AI multi-agent architectures",
    "Post-quantum cryptography standards",
    "Zero trust network security",
]


def _apply_example_topic() -> None:
    """Copy a clicked example pill into the research topic text input."""
    chosen = st.session_state.get("example_topic_pill")
    if chosen:
        st.session_state["research_topic"] = chosen


def _slugify_filename(topic: str) -> str:
    """Create a safe filename slug from the research topic."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", topic.strip().lower()).strip("-")
    return slug[:60] or "research-report"


user = ui_helpers.get_active_user()
cfg = ui_helpers.get_runtime_api_config()

st.title("AI research agent", icon=":material/science:")
st.caption(
    "Searches live web sources, extracts full-page articles, drafts a structured report, and evaluates it with a critic agent."
)

st.pills(
    "Example research topics",
    EXAMPLE_TOPICS,
    key="example_topic_pill",
    on_change=_apply_example_topic,
)

topic = st.text_input(
    "Research topic",
    placeholder="Enter a topic (for example, TCP in computer networks)",
    key="research_topic",
)

ctrl_depth, ctrl_sources, ctrl_submit = st.columns([1.5, 1.0, 1.1], vertical_alignment="bottom")
with ctrl_depth:
    depth = st.segmented_control(
        "Report depth",
        ["Executive Brief", "Standard", "Deep Dive"],
        default="Standard",
        key="research_depth",
        width="stretch",
    )
with ctrl_sources:
    max_sources = st.number_input(
        "Max web sources",
        min_value=3,
        max_value=8,
        value=5,
        step=1,
        key="research_max_sources",
    )
with ctrl_submit:
    generate_clicked = st.button(
        "Generate report",
        type="primary",
        icon=":material/search:",
        key="generate_report_btn",
        width="stretch",
    )

selected_depth = depth or "Standard"

if generate_clicked:
    if not topic.strip():
        st.warning("Please enter a research topic before generating a report.")
    else:
        try:
            with st.status("Running multi-agent research pipeline...", expanded=True) as status:
                st.write(f"Starting research on **{topic.strip()}** ({selected_depth})...")

                def _on_progress(stage: str, msg: str) -> None:
                    st.write(f"• {msg}")
                    if stage == "done":
                        status.update(label=msg, state="complete", expanded=False)
                    else:
                        status.update(label=msg, state="running", expanded=True)

                result = run_pipeline.run_research_pipeline(
                    topic.strip(),
                    provider=cfg["provider_code"],
                    llm_api_key=cfg["effective_llm_key"],
                    tavily_api_key=cfg["effective_tavily_key"],
                    fallback_llm_keys=cfg["fallback_llm_keys"],
                    depth=selected_depth,
                    max_sources=int(max_sources),
                    progress_callback=_on_progress,
                )
                status.update(
                    label=f"Research complete ({result.get('duration_seconds', 0)}s)",
                    state="complete",
                    expanded=False,
                )

            result["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            result["depth"] = selected_depth
            result["requested_by"] = user.display_name if user else "Researcher"

            st.session_state["latest_result"] = result
            history = list(st.session_state.get("research_history", []))
            history.insert(0, result)
            st.session_state["research_history"] = history[:20]
        except Exception as exc:
            st.error(f"Pipeline error: {exc}", title="Research failed")

latest = st.session_state.get("latest_result")
if isinstance(latest, dict):
    if latest.get("search_warning"):
        st.warning(latest["search_warning"], title="Search fallback active")

    if latest.get("llm_warning"):
        st.info(latest["llm_warning"], icon=":material/info:", title="LLM mode notice")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sources found", str(latest.get("source_count", 0)), border=True, height="stretch")
    m2.metric("Pages scraped", str(latest.get("scraped_count", 0)), border=True, height="stretch")
    m3.metric("Critic score", str(latest.get("critic_score", "N/A")), border=True, height="stretch")
    m4.metric("Duration", f"{latest.get('duration_seconds', 0)}s", border=True, height="stretch")

    slug = _slugify_filename(latest.get("topic", "report"))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(
            "Download report (.md)",
            data=str(latest.get("report", "")),
            file_name=f"{slug}-report.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            key="download_report_md_btn",
        )
        st.download_button(
            "Download full package (.md)",
            data=ui_helpers.format_full_package_markdown(latest),
            file_name=f"{slug}-full-package.md",
            mime="text/markdown",
            icon=":material/folder_zip:",
            on_click="ignore",
            key="download_full_package_btn",
        )
        st.caption(
            f"Engine: **{latest.get('provider_used', 'N/A')}** · Search: **{latest.get('search_backend', 'N/A')}**"
        )

    tab_report, tab_critic, tab_sources, tab_scraped = st.tabs(
        ["Final report", "Critic review", "Sources & search", "Scraped content"]
    )
    with tab_report:
        st.markdown(latest.get("report", ""))
        st.feedback("thumbs", key="workspace_report_feedback")

    with tab_critic:
        st.markdown(latest.get("feedback", ""))

    with tab_sources:
        sources_df = ui_helpers.build_sources_dataframe(latest.get("sources", []))
        if not sources_df.empty:
            st.dataframe(
                sources_df,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", width="small"),
                    "URL": st.column_config.LinkColumn("Source URL"),
                },
                alt="Live web search sources retrieved for the current research report",
            )
        with st.expander("Raw search snippets", icon=":material/travel_explore:"):
            st.text(latest.get("search_results", ""))

    with tab_scraped:
        st.markdown(latest.get("scraped_content", ""))
