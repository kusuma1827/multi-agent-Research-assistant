from dotenv import load_dotenv
import streamlit as st

import ui_helpers

load_dotenv()

st.set_page_config(
    page_title="AI Research Agent",
    page_icon=":material/science:",
    layout="wide",
)

if "research_history" not in st.session_state:
    st.session_state["research_history"] = []

active_user = ui_helpers.get_active_user()

if active_user is None:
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
    ui_helpers.render_sidebar(active_user)
    page = st.navigation(
        [
            st.Page(
                "app_pages/workspace.py",
                title="Research workspace",
                icon=":material/science:",
                help="Run multi-agent search, web scraping, report synthesis, and AI critique.",
            ),
            st.Page(
                "app_pages/history.py",
                title="Research history",
                icon=":material/history:",
                help="Browse, filter, reload, and download reports generated in this session.",
            ),
            st.Page(
                "app_pages/account.py",
                title="Account & setup",
                icon=":material/manage_accounts:",
                help="View your signed-in profile, OTP delivery backends, and Secrets template.",
            ),
        ],
        position="top",
    )
    page.run()
