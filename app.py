import importlib
from pathlib import Path
import sys

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="AI Research Agent",
    page_icon=":material/science:",
    layout="wide",
)

_PROJECT_ROOT = Path(__file__).resolve().parent
_RELOAD_ORDER = (
    ("tools", 2),
    ("memory_store", 2),
    ("auth", 2),
    ("agents", 2),
    ("run_pipeline", 2),
    ("ui_helpers", 2),
)


def _sync_project_modules() -> None:
    """Reload helper modules in dependency order if stale on disk or from an older release."""
    mtimes: dict[str, int] = getattr(sys, "_ai_research_module_mtimes", None)
    if not isinstance(mtimes, dict):
        mtimes = {}
        setattr(sys, "_ai_research_module_mtimes", mtimes)

    dirty_from: int | None = None
    for idx, (mod_name, expected_ver) in enumerate(_RELOAD_ORDER):
        file_path = _PROJECT_ROOT / f"{mod_name}.py"
        if not file_path.exists():
            continue
        current_mtime = file_path.stat().st_mtime_ns
        prev_mtime = mtimes.get(mod_name)
        mod = sys.modules.get(mod_name)
        if mod is not None:
            is_older_api = getattr(mod, "_MODULE_API_VERSION", 0) < expected_ver
            is_modified = prev_mtime is not None and current_mtime != prev_mtime
            if is_older_api or is_modified:
                dirty_from = idx
                break
        if prev_mtime is None:
            mtimes[mod_name] = current_mtime

    if dirty_from is not None:
        for mod_name, _ in _RELOAD_ORDER[dirty_from:]:
            mod = sys.modules.get(mod_name)
            file_path = _PROJECT_ROOT / f"{mod_name}.py"
            if mod is not None and file_path.exists():
                importlib.reload(mod)
                mtimes[mod_name] = file_path.stat().st_mtime_ns


_sync_project_modules()

import memory_store  # noqa: E402
import ui_helpers  # noqa: E402

for _name, _ in _RELOAD_ORDER:
    _p = _PROJECT_ROOT / f"{_name}.py"
    if _p.exists():
        getattr(sys, "_ai_research_module_mtimes")[_name] = _p.stat().st_mtime_ns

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
            st.session_state["search_history"] = memory_store.list_search_history(user_id=user_key, limit=20)
        except Exception:
            st.session_state.setdefault("research_history", [])
            st.session_state.setdefault("search_history", [])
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
