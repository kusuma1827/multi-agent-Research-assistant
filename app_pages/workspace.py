from datetime import datetime
import inspect
import re
import uuid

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

STARTER_PROMPTS = {
    ":blue[:material/lan:] TCP congestion control": "TCP congestion control in computer networks",
    ":violet[:material/psychology:] Multi-agent AI": "Agentic AI multi-agent architectures",
    ":green[:material/lock:] Post-quantum crypto": "Post-quantum cryptography standards",
    ":orange[:material/security:] Zero trust security": "Zero trust network security",
}


def _apply_example_topic() -> None:
    """Copy a clicked example pill into the research topic search bar."""
    chosen = st.session_state.pop("example_topic_pill", None)
    if chosen:
        st.session_state["research_topic"] = chosen


def _apply_recent_search_pill() -> None:
    """Copy a clicked recent search pill into the research topic search bar."""
    chosen = st.session_state.pop("recent_search_pill", None)
    if chosen:
        st.session_state["research_topic"] = chosen


def _retry_chat_turn() -> None:
    """Mark an interrupted chat turn to retry on the next rerun."""
    st.session_state["_retry_interrupted_chat"] = True


def _apply_history_picker() -> None:
    """Populate the research topic search bar from the saved search history dropdown."""
    chosen = st.session_state.get("search_history_picker")
    if chosen:
        st.session_state["research_topic"] = chosen


def _run_pipeline_with_compat(
    topic: str,
    cfg: dict,
    depth: str,
    max_sources: int,
    include_arxiv: bool,
    progress_callback,
) -> dict:
    """Invoke run_research_pipeline while guarding legacy parameter signatures."""
    pipeline_kwargs = {
        "provider": cfg["provider_code"],
        "llm_api_key": cfg["effective_llm_key"],
        "tavily_api_key": cfg["effective_tavily_key"],
        "fallback_llm_keys": cfg["fallback_llm_keys"],
        "depth": depth,
        "max_sources": int(max_sources),
        "include_arxiv": bool(include_arxiv),
        "progress_callback": progress_callback,
    }
    supported_params = inspect.signature(run_pipeline.run_research_pipeline).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in supported_params.values()):
        pipeline_kwargs = {k: v for k, v in pipeline_kwargs.items() if k in supported_params}
    return run_pipeline.run_research_pipeline(topic, **pipeline_kwargs)


def _record_pipeline_key_health(cfg: dict, result: dict) -> None:
    """Persist observed key verification status from pipeline execution."""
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


def _persist_completed_report(
    result: dict,
    topic: str,
    depth: str,
    user,
    user_id: str,
) -> dict:
    """Record timestamps, save to persistent memory, and refresh session history."""
    result["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    result["depth"] = depth
    result["requested_by"] = user.display_name if user else "Researcher"
    try:
        st.session_state["search_history"] = memory_store.record_search_query(
            topic,
            user_id=user_id,
            limit=20,
        )
    except Exception:
        existing = [q for q in st.session_state.get("search_history", []) if q != topic]
        st.session_state["search_history"] = [topic, *existing][:20]
    try:
        result["id"] = memory_store.save_report(result, user_id=user_id)
    except Exception:
        pass
    st.session_state["latest_result"] = result
    history = list(st.session_state.get("research_history", []))
    history.insert(0, result)
    st.session_state["research_history"] = history[:30]
    return result


def _render_result_badges(result: dict) -> None:
    """Render concise search, engine, and quality badges above a generated report."""
    search_backend = str(result.get("search_backend") or "Web Search")
    provider_used = str(result.get("provider_used") or "Synthesis Engine")
    critic_score = str(result.get("critic_score") or "N/A")
    st.markdown(
        f":green-badge[:material/check_circle: Report ready] "
        f":blue-badge[:material/travel_explore: Search: {search_backend}] "
        f":violet-badge[:material/psychology: Engine: {provider_used}] "
        f":orange-badge[:material/verified: Critic: {critic_score}]"
    )
    if result.get("search_warning") or result.get("llm_warning"):
        with st.expander("API & mode diagnostics", icon=":material/info:", expanded=False):
            if result.get("search_warning"):
                st.caption(f"**Search note:** {result['search_warning']}")
            if result.get("llm_warning"):
                st.caption(f"**Synthesis note:** {result['llm_warning']}")


user = ui_helpers.get_active_user()
user_id = user.identifier if user else "default"
cfg = ui_helpers.get_runtime_api_config()

st.session_state.setdefault("workspace_mode", "Chat assistant")

title_col, mode_col = st.columns([2.3, 1.3], vertical_alignment="center")
with title_col:
    st.title("AI research assistant", icon=":material/science:")
with mode_col:
    workspace_mode = st.segmented_control(
        "Workspace view",
        ["Chat assistant", "Report studio"],
        key="workspace_mode",
        label_visibility="collapsed",
        width="stretch",
    )

active_mode = workspace_mode or "Chat assistant"

if active_mode == "Chat assistant":
    threads = ui_helpers.ensure_chat_threads_loaded(user_id)
    thread_id = st.session_state["active_thread_id"]
    thread = threads[thread_id]
    messages: list[dict] = thread["messages"]
    latest_context: dict | None = thread.get("latest_result")

    if st.session_state.pop("_reset_fresh_search", False):
        st.session_state["chat_force_fresh_search"] = False

    if latest_context:
        opt_depth, opt_sources, opt_arxiv, opt_fresh = st.columns(
            [1.6, 0.8, 1.0, 1.0],
            vertical_alignment="bottom",
        )
    else:
        opt_depth, opt_sources, opt_arxiv = st.columns(
            [1.8, 0.9, 1.1],
            vertical_alignment="bottom",
        )
        opt_fresh = None

    with opt_depth:
        chat_depth = st.segmented_control(
            "Report depth",
            ["Executive Brief", "Standard", "Deep Dive"],
            default="Standard",
            key="chat_research_depth",
            width="stretch",
        )
    with opt_sources:
        chat_max_sources = st.number_input(
            "Max sources",
            min_value=3,
            max_value=8,
            value=5,
            step=1,
            key="chat_max_sources",
        )
    with opt_arxiv:
        chat_include_arxiv = st.toggle(
            "Include arXiv papers",
            value=False,
            key="chat_include_arxiv",
            help="Search arXiv preprints alongside live web sources.",
        )
    force_fresh_search = False
    if opt_fresh is not None:
        with opt_fresh:
            force_fresh_search = st.toggle(
                "New web search",
                value=False,
                key="chat_force_fresh_search",
                help="Run a fresh multi-agent web search instead of answering from the current report.",
            )

    suggestions_slot = st.empty()
    picked_starter = None
    if not messages:
        st.caption(
            "Ask any topic like ChatGPT or Perplexity: LangGraph routes sub-queries, searches Web + arXiv, "
            "extracts primary sources, writes a cited report, and answers follow-up questions."
        )
        picked_starter = suggestions_slot.pills(
            "Try a research topic",
            list(STARTER_PROMPTS.keys()),
            label_visibility="collapsed",
            key=f"starter_pills_{thread_id}",
        )

    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                steps = msg.get("steps") or []
                if steps:
                    with st.status(
                        str(msg.get("step_summary") or "Research pipeline complete"),
                        type="compact",
                        state="complete",
                    ):
                        for step in steps:
                            with st.status(step["label"], type="step", state="complete"):
                                st.caption(step.get("detail", ""))
                st.markdown(str(msg.get("content") or ""))
                res = msg.get("result")
                if isinstance(res, dict):
                    _render_result_badges(res)
                    ui_helpers.render_research_downloads(res, key_prefix=f"msg_{msg['id']}")
                    details_exp = st.expander(
                        "Sources, critic rubric & agent trace",
                        icon=":material/analytics:",
                        on_change="rerun",
                    )
                    if details_exp.open:
                        with details_exp:
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Sources found", str(res.get("source_count", 0)), border=True, height="stretch")
                            m2.metric("Pages scraped", str(res.get("scraped_count", 0)), border=True, height="stretch")
                            m3.metric("Critic score", str(res.get("critic_score", "N/A")), border=True, height="stretch")
                            m4.metric("Duration", f"{res.get('duration_seconds', 0)}s", border=True, height="stretch")
                            ui_helpers.render_research_details_tabs(
                                res,
                                key_prefix=f"msg_{msg['id']}",
                                include_report_tab=False,
                            )
                elif msg.get("provider_used"):
                    st.caption(f"Answered via {msg['provider_used']}")
                if msg.get("llm_warning") and not isinstance(res, dict):
                    with st.expander("API & mode diagnostics", icon=":material/info:", expanded=False):
                        st.caption(f"**Synthesis note:** {msg['llm_warning']}")
                st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")
            else:
                st.markdown(str(msg.get("content") or ""))

    stopped_turn = bool(messages) and messages[-1].get("role") == "user"
    retrying_turn = False

    followup_slot = st.bottom.empty()
    chat_prompt = st.chat_input(
        "Ask a research topic or follow-up question...",
        submit_mode="stop",
        key="chat_prompt_input",
    )

    if not chat_prompt and stopped_turn and st.session_state.pop("_retry_interrupted_chat", False):
        retrying_turn = True
    elif not chat_prompt and stopped_turn:
        with st.chat_message("assistant"):
            st.caption("This response was interrupted.")
            st.button(
                "Try again",
                icon=":material/refresh:",
                type="tertiary",
                key=f"retry_chat_{messages[-1]['id']}",
                on_click=_retry_chat_turn,
            )

    last_followups = {}
    if messages and messages[-1].get("role") == "assistant":
        last_followups = dict(messages[-1].get("followups") or {})
    picked_followup = None
    if not chat_prompt and not retrying_turn and last_followups:
        followup_key = f"followup_{messages[-1]['id']}"
        picked_label = st.session_state.get(followup_key)
        if picked_label and picked_label in last_followups:
            picked_followup = last_followups[picked_label]
        else:
            with followup_slot.container():
                st.pills(
                    "Follow up",
                    list(last_followups.keys()),
                    label_visibility="collapsed",
                    wrap=False,
                    key=followup_key,
                )

    active_prompt = (
        (chat_prompt.strip() if isinstance(chat_prompt, str) else "")
        or (str(messages[-1].get("content") or "").strip() if retrying_turn else "")
        or (STARTER_PROMPTS.get(picked_starter, "") if picked_starter else "")
        or (picked_followup or "")
    ).strip()

    if active_prompt:
        suggestions_slot.empty()
        followup_slot.empty()
        has_user_key = bool(cfg["typed_llm_key"] or cfg["typed_tavily_key"])
        allowed, limit_msg = ui_helpers.check_and_record_rate_limit(user, has_user_key=has_user_key)
        if not allowed:
            st.warning(limit_msg, icon=":material/hourglass_top:")
        else:
            if not retrying_turn:
                user_msg = {"id": uuid.uuid4().hex[:10], "role": "user", "content": active_prompt}
                messages.append(user_msg)
                with st.chat_message("user"):
                    st.markdown(active_prompt)

            selected_depth = chat_depth or "Standard"
            run_full_research = latest_context is None or force_fresh_search

            with st.chat_message("assistant"):
                if run_full_research:
                    live_steps: list[dict] = []
                    with st.status(":shimmer[Running multi-agent research pipeline...]", type="compact") as status:
                        def _on_chat_progress(stage: str, msg: str) -> None:
                            live_steps.append({"label": msg, "detail": f"Stage: {stage}"})
                            if stage != "done":
                                status.status(msg, type="step", state="complete")
                            status.update(
                                label=msg if stage == "done" else f":shimmer[{msg}]",
                                state="complete" if stage == "done" else "running",
                            )

                        try:
                            result = _run_pipeline_with_compat(
                                topic=active_prompt,
                                cfg=cfg,
                                depth=selected_depth,
                                max_sources=int(chat_max_sources),
                                include_arxiv=bool(chat_include_arxiv),
                                progress_callback=_on_chat_progress,
                            )
                            status.update(
                                label=f"Researched {result.get('source_count', 0)} sources in {result.get('duration_seconds', 0)}s",
                                state="complete",
                            )
                        except Exception as exc:
                            status.update(label="Research failed", state="error")
                            st.error(f"Pipeline error: {exc}", title="Research failed")
                            messages.pop()
                            st.stop()

                    _record_pipeline_key_health(cfg, result)
                    result = _persist_completed_report(result, active_prompt, selected_depth, user, user_id)
                    report_text = str(result.get("report", ""))
                    st.write_stream(ui_helpers.stream_markdown_chunks(report_text))

                    followups = run_pipeline.suggest_followup_prompts(
                        active_prompt,
                        str(result.get("domain") or "General Research"),
                    )
                    assistant_msg = {
                        "id": uuid.uuid4().hex[:10],
                        "role": "assistant",
                        "content": report_text,
                        "result": result,
                        "steps": live_steps,
                        "step_summary": f"Researched {result.get('source_count', 0)} sources in {result.get('duration_seconds', 0)}s",
                        "followups": followups,
                    }
                    messages.append(assistant_msg)
                    if thread.get("title") in ("", "New chat"):
                        thread["title"] = active_prompt[:80]
                    thread["latest_result"] = result
                    threads[thread_id] = threads.pop(thread_id)
                    st.session_state["_reset_fresh_search"] = True
                    try:
                        memory_store.save_chat_thread(
                            thread_id=thread_id,
                            user_id=user_id,
                            title=thread["title"],
                            messages=messages,
                            latest_result=result,
                        )
                    except Exception:
                        pass
                    st.rerun()
                else:
                    with st.status(":shimmer[Thinking]", type="compact") as status:
                        try:
                            reply = run_pipeline.answer_followup_question(
                                question=active_prompt,
                                research_context=latest_context or {},
                                chat_history=messages[:-1],
                                provider=cfg["provider_code"],
                                llm_api_key=cfg["effective_llm_key"],
                                fallback_llm_keys=cfg["fallback_llm_keys"],
                            )
                            status.update(
                                label=f"Thought for {reply.get('duration_seconds', 0)}s",
                                state="complete",
                            )
                        except Exception as exc:
                            status.update(label="Reply failed", state="error")
                            st.error(f"Follow-up error: {exc}", title="Follow-up failed")
                            messages.pop()
                            st.stop()

                    if reply.get("llm_warning") and cfg["effective_llm_key"]:
                        ui_helpers.record_key_health(
                            cfg["provider_code"],
                            cfg["effective_llm_key"],
                            False,
                            str(reply["llm_warning"]),
                        )
                    elif cfg["effective_llm_key"] and "Extractive" not in str(reply.get("provider_used", "")):
                        ui_helpers.record_key_health(
                            cfg["provider_code"],
                            cfg["effective_llm_key"],
                            True,
                            f"{reply.get('provider_used', 'LLM')} active.",
                        )

                    answer_text = str(reply.get("answer") or "")
                    st.write_stream(ui_helpers.stream_markdown_chunks(answer_text))
                    followups = run_pipeline.suggest_followup_prompts(
                        str((latest_context or {}).get("topic") or active_prompt),
                        str((latest_context or {}).get("domain") or "General Research"),
                    )
                    assistant_msg = {
                        "id": uuid.uuid4().hex[:10],
                        "role": "assistant",
                        "content": answer_text,
                        "provider_used": reply.get("provider_used", ""),
                        "llm_warning": reply.get("llm_warning", ""),
                        "followups": followups,
                    }
                    messages.append(assistant_msg)
                    threads[thread_id] = threads.pop(thread_id)
                    try:
                        memory_store.save_chat_thread(
                            thread_id=thread_id,
                            user_id=user_id,
                            title=thread["title"],
                            messages=messages,
                            latest_result=latest_context,
                        )
                    except Exception:
                        pass
                    st.rerun()

else:
    try:
        saved_searches = memory_store.list_search_history(user_id=user_id, limit=20)
    except Exception:
        saved_searches = list(st.session_state.get("search_history", []))
    st.session_state["search_history"] = saved_searches

    st.caption(
        "LangGraph multi-agent orchestration: Query Router → Parallel Search (Web + arXiv) → "
        "Concurrent Reader → Writer → Critic Rubric → Conditional Refinement."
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
            st.session_state.pop("recent_search_pill", None)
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
            st.caption(f":material/history: **{len(saved_searches)}** saved query(s) in your search bar history.")
        else:
            st.caption("Your searches will be saved automatically in search bar history.")

    selected_depth = depth or "Standard"
    clean_topic = (topic or "").strip()

    if generate_clicked:
        if not clean_topic:
            st.warning("Please enter a research topic before generating a report.")
        else:
            has_user_key = bool(cfg["typed_llm_key"] or cfg["typed_tavily_key"])
            allowed, limit_msg = ui_helpers.check_and_record_rate_limit(user, has_user_key=has_user_key)
            if not allowed:
                st.warning(limit_msg, icon=":material/hourglass_top:")
            else:
                try:
                    with st.status("Running LangGraph multi-agent pipeline...", expanded=True) as status:
                        st.write(f"Starting research on **{clean_topic}** ({selected_depth})...")

                        def _on_progress(stage: str, msg: str) -> None:
                            st.write(f"• {msg}")
                            if stage == "done":
                                status.update(label=msg, state="complete", expanded=False)
                            else:
                                status.update(label=msg, state="running", expanded=True)

                        result = _run_pipeline_with_compat(
                            topic=clean_topic,
                            cfg=cfg,
                            depth=selected_depth,
                            max_sources=int(max_sources),
                            include_arxiv=bool(include_arxiv),
                            progress_callback=_on_progress,
                        )
                        status.update(
                            label=f"Research complete ({result.get('duration_seconds', 0)}s)",
                            state="complete",
                            expanded=False,
                        )

                    _record_pipeline_key_health(cfg, result)
                    _persist_completed_report(result, clean_topic, selected_depth, user, user_id)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Pipeline error: {exc}", title="Research failed")

    latest = st.session_state.get("latest_result")
    if isinstance(latest, dict):
        _render_result_badges(latest)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sources found", str(latest.get("source_count", 0)), border=True, height="stretch")
        m2.metric("Pages scraped", str(latest.get("scraped_count", 0)), border=True, height="stretch")
        m3.metric("Critic score", str(latest.get("critic_score", "N/A")), border=True, height="stretch")
        m4.metric("Duration", f"{latest.get('duration_seconds', 0)}s", border=True, height="stretch")

        ui_helpers.render_research_downloads(latest, key_prefix="studio")
        ui_helpers.render_research_details_tabs(latest, key_prefix="studio", include_report_tab=True)
