import pandas as pd
import streamlit as st

import ui_helpers

st.title("Research history", icon=":material/history:")
st.caption("Browse, inspect, reload, and export reports generated in this session.")

history: list[dict] = list(st.session_state.get("research_history", []))

if not history:
    st.info(
        "No reports generated yet in this session. Open **Research workspace** to run your first topic.",
        icon=":material/science:",
    )
else:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        filter_query = st.text_input(
            "Filter history by topic",
            type="search",
            placeholder="Type keywords to filter...",
            key="history_filter_query",
        )
        if st.button(
            "Clear session history",
            icon=":material/delete:",
            key="clear_history_btn",
        ):
            st.session_state["research_history"] = []
            st.session_state.pop("latest_result", None)
            st.rerun()

    filtered = [
        item
        for item in history
        if not filter_query.strip()
        or filter_query.strip().lower() in str(item.get("topic", "")).lower()
    ]

    if not filtered:
        st.warning("No matching reports found for your search filter.")
    else:
        summary_df = pd.DataFrame(
            [
                {
                    "Topic": item.get("topic", "Untitled"),
                    "Depth": item.get("depth", "Standard"),
                    "Engine": item.get("provider_used", "N/A"),
                    "Search": item.get("search_backend", "N/A"),
                    "Score": item.get("critic_score", "N/A"),
                    "Sources": item.get("source_count", 0),
                    "Created": item.get("created_at", ""),
                }
                for item in filtered
            ]
        )
        st.dataframe(
            summary_df,
            hide_index=True,
            alt="Summary table of research reports generated during this session",
        )

        labels = [
            f"{idx + 1}. {item.get('topic', 'Untitled')} ({item.get('created_at', '')})"
            for idx, item in enumerate(filtered)
        ]
        chosen_label = st.selectbox(
            "Select a report to preview or export",
            labels,
            key="history_selected_report",
        )
        chosen_item = filtered[labels.index(chosen_label)]

        with st.container(horizontal=True):
            if st.button(
                "Load in workspace",
                type="primary",
                icon=":material/science:",
                key="history_load_btn",
            ):
                st.session_state["latest_result"] = chosen_item
                st.session_state["research_topic"] = chosen_item.get("topic", "")
                st.switch_page("app_pages/workspace.py")

            st.download_button(
                "Download markdown",
                data=ui_helpers.format_full_package_markdown(chosen_item),
                file_name="research-report-package.md",
                mime="text/markdown",
                icon=":material/download:",
                on_click="ignore",
                key="history_download_btn",
            )

        with st.container(border=True):
            st.subheader(chosen_item.get("topic", "Report"), icon=":material/description:")
            st.markdown(chosen_item.get("report", ""))
