from dotenv import load_dotenv
import streamlit as st

import memory_store
import ui_helpers

load_dotenv()

st.set_page_config(
    page_title="AI Research Agent",
    page_icon=":material/science:",
    layout="wide",
)

active_user = ui_helpers.get_active_user()

if active_user is None:
    st.session_state.pop("research_history_loaded_for", None)
    page = st.navigation(
        [
            st.Page(
                "app_pages/login.py",
                title="Sign in",
                icon=":material/lock:",
                help="Sign in using Gmail/Email OTP, mobile number OTP, Google Sign-In, or guest access.",
            )
        ],
        position="hidden",
    )
    page.run()
else:
    user_key = active_user.identifier
    if st.session_state.get("research_history_loaded_for") != user_key:
        try:
            st.session_state["research_history"] = memory_store.list_reports(user_id=user_key, limit=30)
        except Exception:
            st.session_state.setdefault("research_history", [])
        st.session_state["research_history_loaded_for"] = user_key

    ui_helpers.render_sidebar(active_user)
    page = st.navigation(
        [
            st.Page(
                "app_pages/workspace.py",
                title="Research workspace",
                icon=":material/science:",
                help="Run LangGraph multi-agent search, concurrent scraping, citation synthesis, and AI critique.",
            ),
            st.Page(
                "app_pages/history.py",
                title="Research history",
                icon=":material/history:",
                help="Browse persistent SQLite history, compare reports, view quality trends, and export Markdown.",
            ),
            st.Page(
                "app_pages/architecture.py",
                title="Architecture & tools",
                icon=":material/hub:",
                help="Inspect the LangGraph architecture, MCP tool schemas, live tool tester, and benchmark metrics.",
            ),
            st.Page(
                "app_pages/account.py",
                title="Account & setup",
                icon=":material/manage_accounts:",
                help="View your signed-in profile, OTP delivery backends, and Secrets configuration guide.",
            ),
        ],
        position="top",
    )
    page.run()
