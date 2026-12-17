import json

import pandas as pd
import streamlit as st

import memory_store
import tools
import ui_helpers

user = ui_helpers.get_active_user()
user_id = user.identifier if user else "default"

st.title("Architecture & MCP tools", icon=":material/hub:")
st.caption(
    "Final-year capstone architecture overview: LangGraph orchestration, MCP-compatible tool schemas, observability, and persistent memory."
)

try:
    saved_runs = memory_store.list_reports(user_id=user_id, limit=50)
except Exception:
    saved_runs = list(st.session_state.get("research_history", []))

total_runs = len(saved_runs)
avg_sources = round(
    sum(int(r.get("source_count") or 0) for r in saved_runs) / total_runs, 1
) if total_runs else 0.0
avg_duration = round(
    sum(float(r.get("duration_seconds") or 0.0) for r in saved_runs) / total_runs, 2
) if total_runs else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Orchestration", "LangGraph", border=True, height="stretch")
k2.metric("Registered MCP tools", str(len(tools.get_mcp_tool_manifest())), border=True, height="stretch")
k3.metric("Persisted reports", str(total_runs), border=True, height="stretch")
k4.metric("Avg run duration", f"{avg_duration}s", border=True, height="stretch")

st.subheader("LangGraph multi-agent workflow", icon=":material/account_tree:")
st.mermaid_chart(
    """
    flowchart LR
        Q["User Query"] --> R["Router Agent<br/>(Domain & Sub-Queries)"]
        R --> S["Parallel Search<br/>(Tavily / DDG / Wiki / arXiv)"]
        S --> RD["Concurrent Reader<br/>(BeautifulSoup + REST)"]
        RD --> W["Writer Agent<br/>(Failover + NLP Fallback)"]
        W --> C["Critic Agent<br/>(4-Criterion Rubric)"]
        C -->|"Score < 7.5 (LLM)"| RF["Refiner Agent"]
        RF --> C
        C -->|"Accepted"| M["Persistent Memory & UI"]
    """,
    alt="LangGraph workflow from query routing and parallel search through writer, critic rubric, conditional refiner, and SQLite memory",
)

st.subheader("Agent responsibilities", icon=":material/psychology:")
agents_df = pd.DataFrame(
    [
        {
            "Stage": 1,
            "Agent": "Router Agent",
            "Responsibility": "Classifies domain and decomposes the topic into focused sub-queries.",
            "Resilience": "Falls back to heuristic domain classification when no LLM is active.",
        },
        {
            "Stage": 2,
            "Agent": "Search Agent",
            "Responsibility": "Executes sub-queries + arXiv search concurrently and deduplicates citations.",
            "Resilience": "Tavily API → Tavily Keyless → DuckDuckGo HTML → Wikipedia API.",
        },
        {
            "Stage": 3,
            "Agent": "Reader Agent",
            "Responsibility": "Scrapes top candidate URLs in parallel and cleans extracted article text.",
            "Resilience": "Falls back to Wikipedia REST API summaries & search snippets.",
        },
        {
            "Stage": 4,
            "Agent": "Writer Agent",
            "Responsibility": "Synthesizes structured Markdown reports with inline [1], [2] citations.",
            "Resilience": "Multi-model retry → cross-provider failover → TF-IDF extractive NLP synthesis.",
        },
        {
            "Stage": 5,
            "Agent": "Critic & Refiner",
            "Responsibility": "Scores 4 rubric dimensions and triggers conditional refinement when < 7.5/10.",
            "Resilience": "Heuristic rubric scoring ensures evaluation always completes cleanly.",
        },
    ]
)
st.dataframe(
    agents_df,
    hide_index=True,
    alt="Responsibilities and fallback behavior of each agent in the multi-agent research pipeline",
)

st.subheader("MCP-compatible tool registry & sandbox", icon=":material/build:")
manifest = tools.get_mcp_tool_manifest()
manifest_df = pd.DataFrame(
    [
        {
            "Tool Name": item["name"],
            "Description": item["description"],
            "Read-Only": item["annotations"].get("readOnlyHint", True),
            "Required Args": ", ".join(item["inputSchema"].get("required", [])),
        }
        for item in manifest
    ]
)
st.dataframe(
    manifest_df,
    hide_index=True,
    alt="MCP-compatible tool registry listing registered research tools and required arguments",
)

with st.expander("Inspect MCP JSON tool schemas", icon=":material/description:"):
    st.code(json.dumps(manifest, indent=2), language="json")

with st.container(border=True):
    st.markdown("**Live tool test sandbox**")
    t_col1, t_col2, t_col3 = st.columns([1.0, 2.0, 0.9], vertical_alignment="bottom")
    tool_choice = t_col1.selectbox(
        "Tool",
        [item["name"] for item in manifest],
        key="mcp_sandbox_tool",
    )
    tool_input = t_col2.text_input(
        "Query or URL",
        placeholder="e.g., Transmission Control Protocol or https://en.wikipedia.org/wiki/Transmission_Control_Protocol",
        key="mcp_sandbox_input",
    )
    run_tool = t_col3.button(
        "Run tool",
        type="primary",
        icon=":material/verified:",
        key="mcp_sandbox_run_btn",
        width="stretch",
    )
    if run_tool:
        if not tool_input.strip():
            st.warning("Please enter a query or URL to test the selected tool.")
        else:
            tool_map = {
                "web_search": tools.web_search,
                "arxiv_search": tools.arxiv_search,
                "wikipedia_search": tools.wikipedia_search,
                "web_scrape": tools.web_scrape,
            }
            with st.spinner(f"Running `{tool_choice}`..."):
                try:
                    output = tool_map[tool_choice].invoke(tool_input.strip())
                    st.text(str(output)[:3000])
                except Exception as exc:
                    st.error(f"Tool execution error: {exc}")

if saved_runs:
    st.caption(f"Average sources per persisted run: **{avg_sources}** across **{total_runs}** saved reports.")
