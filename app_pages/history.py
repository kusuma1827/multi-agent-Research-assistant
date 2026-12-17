import pandas as pd
import streamlit as st

import memory_store
import ui_helpers

user = ui_helpers.get_active_user()
user_id = user.identifier if user else "default"

st.title("Research history", icon=":material/history:")
st.caption("Persistent SQLite memory across sessions: inspect trends, compare reports, reload, or export.")

try:
    persisted = memory_store.list_reports(user_id=user_id, limit=50)
    db_loaded = True
except Exception:
    persisted = []
    db_loaded = False

history: list[dict] = persisted if db_loaded else list(st.session_state.get("research_history", []))
st.session_state["research_history"] = history

if not history:
    st.info(
        "No saved reports yet. Open **Research chat** to run your first topic.",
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
            "Clear all saved history",
            icon=":material/delete:",
            key="clear_history_btn",
        ):
            try:
                memory_store.clear_reports(user_id=user_id)
            except Exception:
                pass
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
                    "Domain": item.get("domain", "General"),
                    "Depth": item.get("depth", "Standard"),
                    "Engine": item.get("provider_used", "N/A"),
                    "Score": item.get("critic_score", "N/A"),
                    "Sources": int(item.get("source_count", 0)),
                    "Duration (s)": float(item.get("duration_seconds", 0.0)),
                    "Created": item.get("created_at", ""),
                }
                for item in filtered
            ]
        )
        st.dataframe(
            summary_df,
            hide_index=True,
            alt="Summary table of persisted research reports",
        )

        if len(filtered) >= 2:
            trend_df = summary_df[["Topic", "Duration (s)", "Sources"]].copy()
            trend_df["Topic"] = [
                f"#{idx + 1} {str(t)[:22]}" for idx, t in enumerate(trend_df["Topic"])
            ]
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": trend_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {"type": "bar", "name": "Duration (s)"},
                        {"type": "line", "name": "Sources"},
                    ],
                },
                height=260,
                alt="Comparison of runtime duration and source count across saved research runs",
            )

        labels = [
            f"{idx + 1}. {item.get('topic', 'Untitled')} ({item.get('created_at', '')})"
            for idx, item in enumerate(filtered)
        ]
        chosen_label = st.selectbox(
            "Select a report to preview, reload, or delete",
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
                ui_helpers.load_result_into_chat(chosen_item, user_id=user_id)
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

            if chosen_item.get("id") and st.button(
                "Delete entry",
                icon=":material/delete:",
                key="history_delete_one_btn",
            ):
                deleted_id = chosen_item["id"]
                try:
                    memory_store.delete_report(deleted_id)
                except Exception:
                    pass
                st.session_state["research_history"] = [
                    r for r in history if r.get("id") != deleted_id
                ]
                latest = st.session_state.get("latest_result")
                if isinstance(latest, dict) and latest.get("id") == deleted_id:
                    st.session_state.pop("latest_result", None)
                st.rerun()

        with st.container(border=True):
            st.subheader(chosen_item.get("topic", "Report"), icon=":material/description:")
            st.markdown(chosen_item.get("report", ""))

        if len(filtered) >= 2:
            with st.expander("Compare two reports side by side", icon=":material/compare:"):
                c1, c2 = st.columns(2)
                left_label = c1.selectbox("First report", labels, index=0, key="compare_left")
                right_label = c2.selectbox(
                    "Second report",
                    labels,
                    index=min(1, len(labels) - 1),
                    key="compare_right",
                )
                left_item = filtered[labels.index(left_label)]
                right_item = filtered[labels.index(right_label)]
                col_a, col_b = st.columns(2)
                with col_a:
                    with st.container(border=True):
                        st.markdown(f"**{left_item.get('topic')}** · Score `{left_item.get('critic_score')}`")
                        st.markdown(left_item.get("report", ""))
                with col_b:
                    with st.container(border=True):
                        st.markdown(f"**{right_item.get('topic')}** · Score `{right_item.get('critic_score')}`")
                        st.markdown(right_item.get("report", ""))
