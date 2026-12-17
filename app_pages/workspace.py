from datetime import datetime
import inspect
import json
import re

import streamlit as st

import memory_store
import run_pipeline
import ui_helpers

EXAMPLE_TOPICS = [
    "TCP congestion control in computer networks",
    "Agentic AI multi-agent architectures",
    "Post-quantum cryptography standards",
    "Zero trust network security",
]


def _apply_example_topic() -> None:
    """Copy a clicked example pill into the research topic search bar."""
    chosen = st.session_state.get("example_topic_pill")
    if chosen:
        st.session_state["research_topic"] = chosen


def _apply_recent_search_pill() -> None:
    """Copy a clicked recent search pill into the research topic search bar."""
    chosen = st.session_state.get("recent_search_pill")
    if chosen:
        st.session_state["research_topic"] = chosen


def _apply_history_picker() -> None:
    """Populate the research topic search bar from the saved search history dropdown."""
    chosen = st.session_state.get("search_history_picker")
    if chosen:
        st.session_state["research_topic"] = chosen


def _slugify_filename(topic: str) -> str:
    """Create a safe filename slug from the research topic."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", topic.strip().lower()).strip("-")
    return slug[:60] or "research-report"


user = ui_helpers.get_active_user()
user_id = user.identifier if user else "default"
cfg = ui_helpers.get_runtime_api_config()

try:
    saved_searches = memory_store.list_search_history(user_id=user_id, limit=20)
except Exception:
    saved_searches = list(st.session_state.get("search_history", []))
st.session_state["search_history"] = saved_searches

st.title("AI research agent", icon=":material/science:")
st.caption(
    "LangGraph multi-agent orchestration: Query Router → Parallel Search (Web + arXiv) → Concurrent Reader → Writer → Critic Rubric → Conditional Refinement."
)

search_col, hist_col, clear_col = st.columns([2.1, 1.3, 0.35], vertical_alignment="bottom")
with search_col:
    topic = st.text_input(
        "Research topic",
        type="search",
        placeholder="Enter a research topic or pick from search history...",
        key="research_topic",
        persist_state="session",
    )
with hist_col:
    st.selectbox(
        "Search bar history",
        options=saved_searches,
        index=None,
        placeholder="Saved search history..." if saved_searches else "No saved searches yet",
        key="search_history_picker",
        on_change=_apply_history_picker,
    )
with clear_col:
    if st.button(
        "",
        icon=":material/delete:",
        help="Clear saved search bar history",
        key="clear_search_history_btn",
        disabled=not saved_searches,
        width="stretch",
    ):
        try:
            memory_store.clear_search_history(user_id=user_id)
        except Exception:
            pass
        st.session_state["search_history"] = []
        st.session_state.pop("search_history_picker", None)
        st.rerun()

if saved_searches:
    st.pills(
        "Recent searches",
        saved_searches[:6],
        key="recent_search_pill",
        on_change=_apply_recent_search_pill,
    )
else:
    st.pills(
        "Example research topics",
        EXAMPLE_TOPICS,
        key="example_topic_pill",
        on_change=_apply_example_topic,
    )

if topic and topic.strip():
    try:
        related = memory_store.find_related_reports(topic.strip(), user_id=user_id, limit=2)
        if related:
            related_titles = ", ".join(f"'{r.get('topic')}'" for r in related)
            st.caption(f":material/memory: Related prior research in memory: {related_titles}")
    except Exception:
        pass

ctrl_depth, ctrl_sources, ctrl_arxiv = st.columns(
    [1.8, 0.9, 1.1],
    vertical_alignment="bottom",
)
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
        "Max sources",
        min_value=3,
        max_value=8,
        value=5,
        step=1,
        key="research_max_sources",
    )
with ctrl_arxiv:
    include_arxiv = st.toggle(
        "Include arXiv papers",
        value=False,
        key="research_include_arxiv",
        help="Search arXiv preprints in parallel alongside web sources (auto-enabled for technical topics).",
    )

action_col, hint_col = st.columns([1.2, 2.6], vertical_alignment="center")
with action_col:
    generate_clicked = st.button(
        "Generate report",
        type="primary",
        icon=":material/search:",
        key="generate_report_btn",
        width="stretch",
    )
with hint_col:
    if saved_searches:
        st.caption(
            f":material/history: **{len(saved_searches)}** saved query(s) in your search bar history."
        )
    else:
        st.caption("Your searches will be saved automatically in search bar history.")

selected_depth = depth or "Standard"
clean_topic = (topic or "").strip()

if generate_clicked:
    if not clean_topic:
        st.warning("Please enter a research topic before generating a report.")
    else:
        try:
            st.session_state["search_history"] = memory_store.record_search_query(
                clean_topic,
                user_id=user_id,
                limit=20,
            )
        except Exception:
            existing = [q for q in st.session_state.get("search_history", []) if q != clean_topic]
            st.session_state["search_history"] = [clean_topic, *existing][:20]

        try:
            with st.status("Running LangGraph multi-agent pipeline...", expanded=True) as status:
                st.write(f"Starting research on **{clean_topic}** ({selected_depth})...")

                def _on_progress(stage: str, msg: str) -> None:
                    st.write(f"• {msg}")
                    if stage == "done":
                        status.update(label=msg, state="complete", expanded=False)
                    else:
                        status.update(label=msg, state="running", expanded=True)

                pipeline_kwargs = {
                    "provider": cfg["provider_code"],
                    "llm_api_key": cfg["effective_llm_key"],
                    "tavily_api_key": cfg["effective_tavily_key"],
                    "fallback_llm_keys": cfg["fallback_llm_keys"],
                    "depth": selected_depth,
                    "max_sources": int(max_sources),
                    "include_arxiv": bool(include_arxiv),
                    "progress_callback": _on_progress,
                }
                supported_params = inspect.signature(run_pipeline.run_research_pipeline).parameters
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in supported_params.values()):
                    pipeline_kwargs = {k: v for k, v in pipeline_kwargs.items() if k in supported_params}

                result = run_pipeline.run_research_pipeline(
                    clean_topic,
                    **pipeline_kwargs,
                )
                status.update(
                    label=f"Research complete ({result.get('duration_seconds', 0)}s)",
                    state="complete",
                    expanded=False,
                )

            if result.get("search_warning") and cfg["effective_tavily_key"]:
                ui_helpers.record_key_health(
                    "tavily",
                    cfg["effective_tavily_key"],
                    False,
                    str(result["search_warning"]),
                )
            elif cfg["effective_tavily_key"] and "Tavily Search" in str(result.get("search_backend", "")):
                ui_helpers.record_key_health("tavily", cfg["effective_tavily_key"], True, "Tavily Search active.")

            if result.get("llm_warning") and cfg["effective_llm_key"]:
                ui_helpers.record_key_health(
                    cfg["provider_code"],
                    cfg["effective_llm_key"],
                    False,
                    str(result["llm_warning"]),
                )
            elif cfg["effective_llm_key"] and "Extractive" not in str(result.get("provider_used", "")):
                ui_helpers.record_key_health(
                    cfg["provider_code"],
                    cfg["effective_llm_key"],
                    True,
                    f"{result.get('provider_used', 'LLM')} active.",
                )

            result["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            result["depth"] = selected_depth
            result["requested_by"] = user.display_name if user else "Researcher"
            try:
                result["id"] = memory_store.save_report(result, user_id=user_id)
            except Exception:
                pass

            st.session_state["latest_result"] = result
            history = list(st.session_state.get("research_history", []))
            history.insert(0, result)
            st.session_state["research_history"] = history[:30]
            st.rerun()
        except Exception as exc:
            st.error(f"Pipeline error: {exc}", title="Research failed")

latest = st.session_state.get("latest_result")
if isinstance(latest, dict):
    search_backend = str(latest.get("search_backend") or "Web Search")
    provider_used = str(latest.get("provider_used") or "Synthesis Engine")
    st.markdown(
        f":green-badge[:material/check_circle: Report ready] "
        f":blue-badge[:material/travel_explore: Search: {search_backend}] "
        f":violet-badge[:material/psychology: Engine: {provider_used}]"
    )

    if latest.get("search_warning") or latest.get("llm_warning"):
        with st.expander("API & mode diagnostics", icon=":material/info:", expanded=False):
            if latest.get("search_warning"):
                st.caption(f"**Search note:** {latest['search_warning']}")
            if latest.get("llm_warning"):
                st.caption(f"**Synthesis note:** {latest['llm_warning']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sources found", str(latest.get("source_count", 0)), border=True, height="stretch")
    m2.metric("Pages scraped", str(latest.get("scraped_count", 0)), border=True, height="stretch")
    m3.metric("Critic score", str(latest.get("critic_score", "N/A")), border=True, height="stretch")
    m4.metric("Duration", f"{latest.get('duration_seconds', 0)}s", border=True, height="stretch")

    report_text = str(latest.get("report", ""))
    word_count = len(report_text.split())
    read_mins = max(1, (word_count + 199) // 200)
    slug = _slugify_filename(latest.get("topic", "report"))

    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(
            "Download report (.md)",
            data=report_text,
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
        st.download_button(
            "Export trace (.json)",
            data=json.dumps(
                {
                    "topic": latest.get("topic"),
                    "domain": latest.get("domain"),
                    "sub_queries": latest.get("sub_queries"),
                    "rubric": latest.get("rubric"),
                    "execution_trace": latest.get("execution_trace"),
                },
                indent=2,
            ),
            file_name=f"{slug}-trace.json",
            mime="application/json",
            icon=":material/timeline:",
            on_click="ignore",
            key="download_trace_json_btn",
        )
        st.caption(
            f"Domain: **{latest.get('domain', 'General')}** · "
            f"{word_count} words (~{read_mins} min read)"
        )

    tab_report, tab_critic, tab_sources, tab_scraped, tab_trace = st.tabs(
        [
            "Final report",
            "Critic & rubric",
            "Sources & citations",
            "Scraped content",
            "Agent trace & observability",
        ]
    )
    with tab_report:
        st.markdown(report_text)
        st.feedback("thumbs", key="workspace_report_feedback")

    with tab_critic:
        rubric = latest.get("rubric") or {}
        if rubric:
            rubric_cols = st.columns(len(rubric))
            for col, (crit, val) in zip(rubric_cols, rubric.items()):
                col.metric(crit, f"{val}/10", border=True, height="stretch")
            rubric_df = ui_helpers.build_rubric_dataframe(rubric)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": rubric_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 10},
                    "series": [{"type": "bar", "name": "Score (/10)"}],
                },
                height=260,
                alt="Critic rubric scores across Accuracy, Depth, Citations, and Clarity",
            )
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
                alt="Live web and academic sources retrieved for the current research report",
            )
        with st.expander("Raw search snippets", icon=":material/travel_explore:"):
            st.text(latest.get("search_results", ""))

    with tab_scraped:
        st.markdown(latest.get("scraped_content", ""))

    with tab_trace:
        sub_queries = latest.get("sub_queries") or []
        if sub_queries:
            st.markdown("**Decomposed sub-queries:** " + " · ".join(f"`{q}`" for q in sub_queries))
        trace_df = ui_helpers.build_trace_dataframe(latest.get("execution_trace", []))
        if not trace_df.empty:
            chart_df = trace_df.assign(
                Stage=trace_df["Step"].astype(str) + ". " + trace_df["Agent"]
            )[["Stage", "Latency (ms)"]]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ms"},
                    "series": [{"type": "bar", "name": "Latency (ms)"}],
                },
                height=250,
                alt="Execution latency in milliseconds per multi-agent pipeline stage",
            )
            st.dataframe(
                trace_df,
                hide_index=True,
                column_config={
                    "Step": st.column_config.NumberColumn("Step", width="small"),
                    "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.1f ms"),
                },
                alt="Step-by-step LangGraph execution trace with backends and latency",
            )
        else:
            st.caption("No execution trace available for this run.")
