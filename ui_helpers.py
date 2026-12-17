from collections.abc import Iterator, Mapping
from datetime import datetime
import hashlib
import json
import os
import re
import time
import uuid

import pandas as pd
import streamlit as st

import agents
import auth
import memory_store
import tools

_MODULE_API_VERSION = 2

PROVIDER_MAP: dict[str, tuple[str, str]] = {
    "Mistral AI": ("mistral", "MISTRAL_API_KEY"),
    "Groq (Free Tier)": ("groq", "GROQ_API_KEY"),
    "Google Gemini (Free Tier)": ("gemini", "GEMINI_API_KEY"),
}

AUTH_METHOD_LABELS: dict[str, str] = {
    "password": "Email & Password",
    "email_otp": "Gmail / Email OTP",
    "phone_otp": "Mobile Number OTP",
    "google_oidc": "Google Sign-In (OIDC)",
    "guest": "Guest Preview",
}


def get_secrets_obj() -> Mapping | None:
    """Return st.secrets safely without raising when no secrets file exists."""
    try:
        return st.secrets
    except Exception:
        return None


def read_config_value(key: str, clean: bool = True) -> str:
    """Read a secret or environment variable without mutating global os.environ."""
    return auth.read_secret_value(
        key,
        secrets_obj=get_secrets_obj(),
        env=os.environ,
        clean=clean,
    )


def resolve_initial_provider_index() -> int:
    """Pick the default LLM provider index from configured secrets or environment."""
    env_provider = read_config_value("LLM_PROVIDER").lower()
    if not env_provider:
        if read_config_value("GROQ_API_KEY"):
            env_provider = "groq"
        elif read_config_value("GEMINI_API_KEY") or read_config_value("GOOGLE_API_KEY"):
            env_provider = "gemini"
        else:
            env_provider = "mistral"
    labels = list(PROVIDER_MAP.keys())
    return next(
        (i for i, label in enumerate(labels) if PROVIDER_MAP[label][0] == env_provider),
        0,
    )


def is_oidc_signed_in() -> bool:
    """Return True only when Streamlit OIDC st.user reports an active login."""
    try:
        return bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        return False


def sync_oidc_user() -> None:
    """Populate or upgrade session auth_user when the user signed in via Streamlit OIDC."""
    if not is_oidc_signed_in():
        return
    current = st.session_state.get("auth_user")
    if current is not None and getattr(current, "method", "") != "guest":
        return
    try:
        email = str(st.user.get("email") or "").strip()
        name = str(st.user.get("name") or email.split("@")[0] or "Google User").strip()
        picture = str(st.user.get("picture") or "").strip()
        st.session_state["auth_user"] = auth.AuthUser(
            identifier=email or name,
            display_name=name,
            method="google_oidc",
            email=email,
            picture=picture,
        )
        if current is not None:
            for key in ("research_history_loaded_for", "chat_threads", "active_thread_id", "latest_result"):
                st.session_state.pop(key, None)
    except Exception:
        pass


def get_active_user() -> auth.AuthUser | None:
    """Return the signed-in AuthUser from session state or OIDC if authenticated."""
    sync_oidc_user()
    user = st.session_state.get("auth_user")
    if isinstance(user, auth.AuthUser):
        return user
    if user is not None and all(hasattr(user, attr) for attr in ("identifier", "display_name", "method")):
        rehydrated = auth.AuthUser(
            identifier=str(user.identifier),
            display_name=str(user.display_name),
            method=str(user.method),
            logged_in_at=float(getattr(user, "logged_in_at", 0.0) or 0.0),
            email=str(getattr(user, "email", "") or ""),
            phone=str(getattr(user, "phone", "") or ""),
            picture=str(getattr(user, "picture", "") or ""),
        )
        st.session_state["auth_user"] = rehydrated
        return rehydrated
    return None


def ensure_active_user() -> auth.AuthUser | None:
    """Return signed-in user, or auto-create an isolated guest session when login is optional."""
    user = get_active_user()
    if user is not None:
        return user
    secrets_obj = get_secrets_obj()
    if auth.is_login_required(secrets_obj=secrets_obj, env=os.environ):
        return None
    if not auth.is_guest_login_allowed(secrets_obj=secrets_obj, env=os.environ):
        return None
    guest = auth.create_guest_user()
    st.session_state["auth_user"] = guest
    return guest


def require_authenticated_user() -> auth.AuthUser:
    """Guard protected pages so unauthenticated callers cannot render workspace content."""
    user = get_active_user()
    if user is None:
        st.warning("Please sign in to access this page.", icon=":material/lock:")
        st.stop()
    return user


def is_guest_user(user: auth.AuthUser | None) -> bool:
    """Return True when the active session is an unauthenticated guest session."""
    return user is not None and user.method == "guest"


def sign_out() -> None:
    """Clear active authentication and research session state."""
    for key in (
        "auth_user",
        "otp_challenge",
        "pending_display_name",
        "chat_threads",
        "active_thread_id",
        "latest_result",
        "research_history_loaded_for",
    ):
        st.session_state.pop(key, None)
    if is_oidc_signed_in():
        try:
            st.logout()
        except Exception:
            pass


def check_and_record_rate_limit(user: auth.AuthUser | None, has_user_key: bool) -> tuple[bool, str]:
    """Enforce optional hourly rate limits for public guest visitors using shared server keys."""
    if has_user_key or not is_guest_user(user):
        return True, ""
    limit = auth.get_public_rate_limit_per_hour(secrets_obj=get_secrets_obj(), env=os.environ)
    if limit <= 0:
        return True, ""
    now = time.time()
    recent = [
        ts for ts in list(st.session_state.get("guest_run_timestamps") or [])
        if now - float(ts) < 3600.0
    ]
    if len(recent) >= limit:
        return (
            False,
            f"Public guest rate limit reached ({limit} runs/hour). "
            "Sign in or enter your own free Groq / Google Gemini API key in **API & model settings** to continue.",
        )
    recent.append(now)
    st.session_state["guest_run_timestamps"] = recent
    return True, ""


def stream_markdown_chunks(text: str, words_per_chunk: int = 8) -> Iterator[str]:
    """Yield markdown text in smooth word-preserving chunks for st.write_stream."""
    if not text:
        return
    is_test = "PYTEST_CURRENT_TEST" in os.environ
    tokens = re.findall(r"\S+\s*", text)
    if not tokens:
        yield text
        return
    for idx in range(0, len(tokens), words_per_chunk):
        yield "".join(tokens[idx : idx + words_per_chunk])
        if not is_test:
            time.sleep(0.01)


def get_runtime_api_config() -> dict:
    """Return effective per-session LLM and Tavily credentials without mutating os.environ."""
    selected_label = st.session_state.get("llm_provider_label")
    if selected_label not in PROVIDER_MAP:
        selected_label = list(PROVIDER_MAP.keys())[resolve_initial_provider_index()]
    provider_code, llm_env_var = PROVIDER_MAP[selected_label]

    env_llm_key = read_config_value(llm_env_var)
    if provider_code == "gemini" and not env_llm_key:
        env_llm_key = read_config_value("GOOGLE_API_KEY")
    env_tavily_key = read_config_value("TAVILY_API_KEY")

    typed_llm_key = tools.clean_api_key(st.session_state.get(f"llm_key_{provider_code}"))
    typed_tavily_key = tools.clean_api_key(st.session_state.get("tavily_api_key_input"))

    fallback_llm_keys = {
        "mistral": tools.clean_api_key(st.session_state.get("llm_key_mistral"))
        or read_config_value("MISTRAL_API_KEY"),
        "groq": tools.clean_api_key(st.session_state.get("llm_key_groq"))
        or read_config_value("GROQ_API_KEY"),
        "gemini": tools.clean_api_key(st.session_state.get("llm_key_gemini"))
        or read_config_value("GEMINI_API_KEY")
        or read_config_value("GOOGLE_API_KEY"),
    }

    return {
        "selected_label": selected_label,
        "provider_code": provider_code,
        "llm_env_var": llm_env_var,
        "env_llm_key": env_llm_key,
        "env_tavily_key": env_tavily_key,
        "typed_llm_key": typed_llm_key,
        "typed_tavily_key": typed_tavily_key,
        "effective_llm_key": typed_llm_key or env_llm_key,
        "effective_tavily_key": typed_tavily_key or env_tavily_key,
        "fallback_llm_keys": fallback_llm_keys,
    }


def _key_fingerprint(key: str) -> str:
    """Return a short non-secret digest to track verification state per key value."""
    if not key:
        return ""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def record_key_health(kind: str, key: str, ok: bool, message: str) -> None:
    """Store the observed verification or runtime status of a key in session state."""
    if not key:
        return
    health = dict(st.session_state.get("key_health") or {})
    health[f"{kind}:{_key_fingerprint(key)}"] = {"ok": ok, "message": message}
    st.session_state["key_health"] = health


def get_key_health(kind: str, key: str) -> dict | None:
    """Return previously recorded health status for the exact key, if any."""
    if not key:
        return None
    health = st.session_state.get("key_health") or {}
    return health.get(f"{kind}:{_key_fingerprint(key)}")


def ensure_chat_threads_loaded(user_id: str) -> dict[str, dict]:
    """Initialize and return the user's ordered chat threads dict in session state."""
    if "chat_threads" not in st.session_state:
        threads: dict[str, dict] = {}
        try:
            saved = memory_store.list_chat_threads(user_id=user_id, limit=25)
            for item in reversed(saved):
                tid = str(item.get("id") or "")
                if tid:
                    threads[tid] = {
                        "id": tid,
                        "title": str(item.get("title") or "New chat"),
                        "messages": list(item.get("messages") or []),
                        "latest_result": item.get("latest_result"),
                    }
        except Exception:
            pass
        st.session_state["chat_threads"] = threads

    threads = st.session_state["chat_threads"]
    active_id = st.session_state.get("active_thread_id")
    if not active_id or active_id not in threads:
        if threads:
            active_id = list(threads.keys())[-1]
        else:
            active_id = uuid.uuid4().hex[:12]
            threads[active_id] = {
                "id": active_id,
                "title": "New chat",
                "messages": [],
                "latest_result": None,
            }
        st.session_state["active_thread_id"] = active_id
    return threads


def start_new_chat_thread() -> str:
    """Create or reuse an empty active chat thread for the New chat button."""
    threads = st.session_state.setdefault("chat_threads", {})
    current_id = st.session_state.get("active_thread_id")
    if current_id and current_id in threads and not threads[current_id].get("messages"):
        st.session_state["workspace_mode"] = "Chat assistant"
        st.session_state["_redirect_to_workspace"] = True
        return current_id
    new_id = uuid.uuid4().hex[:12]
    threads[new_id] = {
        "id": new_id,
        "title": "New chat",
        "messages": [],
        "latest_result": None,
    }
    st.session_state["active_thread_id"] = new_id
    st.session_state["workspace_mode"] = "Chat assistant"
    st.session_state["_redirect_to_workspace"] = True
    return new_id


def _select_chat_thread(thread_id: str) -> None:
    """Switch the open conversation thread in session state."""
    threads = st.session_state.get("chat_threads") or {}
    if thread_id in threads:
        st.session_state["active_thread_id"] = thread_id
        st.session_state["workspace_mode"] = "Chat assistant"
        st.session_state["_redirect_to_workspace"] = True
        latest = threads[thread_id].get("latest_result")
        if isinstance(latest, dict):
            st.session_state["latest_result"] = latest


def load_result_into_chat(result: dict, user_id: str) -> str:
    """Load a saved research report into a conversation thread for follow-up Q&A."""
    threads = ensure_chat_threads_loaded(user_id)
    topic = str(result.get("topic") or "Research Report")
    tid = f"hist_{str(result.get('id') or uuid.uuid4().hex[:8])}"
    messages = [
        {"id": uuid.uuid4().hex[:10], "role": "user", "content": topic},
        {
            "id": uuid.uuid4().hex[:10],
            "role": "assistant",
            "content": str(result.get("report") or ""),
            "result": result,
            "step_summary": f"Loaded saved report ({result.get('duration_seconds', 0)}s)",
            "steps": [],
            "followups": {},
        },
    ]
    threads[tid] = {
        "id": tid,
        "title": topic,
        "messages": messages,
        "latest_result": result,
    }
    st.session_state["active_thread_id"] = tid
    st.session_state["workspace_mode"] = "Chat assistant"
    st.session_state["latest_result"] = result
    st.session_state["research_topic"] = topic
    return tid


def render_sidebar(user: auth.AuthUser) -> None:
    """Render ChatGPT-style threads, account controls, and API settings in the sidebar."""
    threads = ensure_chat_threads_loaded(user.identifier)
    open_id = st.session_state.get("active_thread_id")

    with st.sidebar:
        st.button(
            "New chat",
            icon=":material/edit_square:",
            type="primary",
            width="stretch",
            key="sidebar_new_chat_btn",
            on_click=start_new_chat_thread,
        )

        populated = [t for t in reversed(list(threads.values())) if t.get("messages")]
        if populated:
            st.caption("Recent chats")
            with st.container(gap=None):
                for thread in populated[:12]:
                    tid = thread["id"]
                    raw_title = str(thread.get("title") or "New chat")
                    label = raw_title[:42] + ("…" if len(raw_title) > 42 else "")
                    st.button(
                        f"**{label}**" if tid == open_id else label,
                        type="tertiary",
                        wrap=False,
                        width="stretch",
                        key=f"sidebar_chat_{tid}",
                        on_click=_select_chat_thread,
                        args=(tid,),
                    )

        with st.container(border=True):
            if is_guest_user(user):
                st.markdown("**Guest session**")
                st.caption("Private to this browser tab. Sign in to save history across sessions.")
                if st.button(
                    "Sign in / create account",
                    icon=":material/login:",
                    key="sidebar_sign_in_btn",
                    width="stretch",
                ):
                    st.switch_page("app_pages/login.py")
            else:
                st.markdown(f"**{user.display_name}**")
                method_label = AUTH_METHOD_LABELS.get(user.method, user.method)
                st.caption(f"{user.identifier} · {method_label}")
                if st.button(
                    "Sign out",
                    icon=":material/logout:",
                    key="sidebar_sign_out_btn",
                    width="stretch",
                ):
                    sign_out()
                    st.rerun()

        with st.expander("API & model settings", icon=":material/tune:", expanded=False):
            provider_labels = list(PROVIDER_MAP.keys())
            default_index = resolve_initial_provider_index()
            selected_label = st.selectbox(
                "LLM provider",
                provider_labels,
                index=default_index,
                key="llm_provider_label",
            )
            provider_code, llm_env_var = PROVIDER_MAP[selected_label]

            env_llm_key = read_config_value(llm_env_var)
            if provider_code == "gemini" and not env_llm_key:
                env_llm_key = read_config_value("GOOGLE_API_KEY")
            env_tavily_key = read_config_value("TAVILY_API_KEY")

            status_slot = st.container()

            st.text_input(
                f"{selected_label} key",
                type="password",
                key=f"llm_key_{provider_code}",
                placeholder="Configured (enter to override)" if env_llm_key else f"Enter {llm_env_var}",
            )
            st.text_input(
                "Tavily API key",
                type="password",
                key="tavily_api_key_input",
                placeholder="Configured (enter to override)" if env_tavily_key else "Enter TAVILY_API_KEY",
            )

            cfg = get_runtime_api_config()
            effective_llm_key = cfg["effective_llm_key"]
            effective_tavily_key = cfg["effective_tavily_key"]
            llm_health = get_key_health(provider_code, effective_llm_key)
            tavily_health = get_key_health("tavily", effective_tavily_key)

            with status_slot:
                if (llm_health and not llm_health["ok"]) or (tavily_health and not tavily_health["ok"]):
                    notes = []
                    if tavily_health and not tavily_health["ok"]:
                        notes.append("Tavily key inactive — public search (DuckDuckGo + Wikipedia + arXiv) active")
                    if llm_health and not llm_health["ok"]:
                        notes.append(f"{selected_label} unavailable — Extractive NLP active")
                    st.info(" · ".join(notes), icon=":material/info:")
                elif effective_tavily_key and effective_llm_key:
                    if (llm_health and llm_health["ok"]) and (tavily_health and tavily_health["ok"]):
                        st.success("API keys verified & active.")
                    elif cfg["typed_llm_key"] or cfg["typed_tavily_key"]:
                        st.info("Custom keys entered. Click **Test API keys** to verify.", icon=":material/key:")
                    else:
                        st.info(
                            "Server keys configured. Automatic failover & public search fallback remain active.",
                            icon=":material/info:",
                        )
                elif effective_tavily_key:
                    st.info("Tavily key loaded. Enter an LLM key or run with built-in Extractive NLP.")
                elif effective_llm_key:
                    st.info(
                        f"{selected_label} key loaded. Public web search + arXiv works without a Tavily key."
                    )
                else:
                    st.info(
                        "Zero-key mode active (DuckDuckGo + Wikipedia + arXiv + Extractive NLP). Add optional API keys below."
                    )

            if provider_code == "mistral":
                st.caption(
                    "Mistral API requires an active paid billing budget; Groq and Google Gemini offer free API keys."
                )

            if st.button(
                "Test API keys",
                icon=":material/verified_user:",
                key="test_api_keys_btn",
                width="stretch",
            ):
                tavily_ok, tavily_msg = tools.validate_tavily_key(effective_tavily_key)
                llm_ok, llm_msg = agents.validate_llm_key(provider_code, effective_llm_key)
                record_key_health("tavily", effective_tavily_key, tavily_ok, tavily_msg)
                record_key_health(provider_code, effective_llm_key, llm_ok, llm_msg)
                if tavily_ok:
                    st.success(tavily_msg)
                else:
                    st.error(tavily_msg)
                if llm_ok:
                    st.success(llm_msg)
                else:
                    st.error(llm_msg)


def build_sources_dataframe(sources: list[dict]) -> pd.DataFrame:
    """Build a clean dataframe of retrieved sources for interactive display."""
    rows = []
    for idx, src in enumerate(sources or [], start=1):
        rows.append(
            {
                "#": idx,
                "Source": str(src.get("source_type") or "Web"),
                "Title": str(src.get("title") or f"Source {idx}"),
                "URL": str(src.get("url") or ""),
                "Snippet": str(src.get("content") or "")[:220],
            }
        )
    if not rows:
        return pd.DataFrame(
            {
                "#": pd.Series(dtype="int"),
                "Source": pd.Series(dtype="string"),
                "Title": pd.Series(dtype="string"),
                "URL": pd.Series(dtype="string"),
                "Snippet": pd.Series(dtype="string"),
            }
        )
    return pd.DataFrame(rows)


def build_trace_dataframe(trace: list[dict]) -> pd.DataFrame:
    """Build a clean dataframe of LangGraph node execution traces."""
    rows = []
    for entry in trace or []:
        rows.append(
            {
                "Step": int(entry.get("step") or 0),
                "Agent": str(entry.get("agent") or entry.get("node") or "Agent"),
                "Status": str(entry.get("status") or "success"),
                "Backend / Model": str(entry.get("backend") or ""),
                "Latency (ms)": float(entry.get("latency_ms") or 0.0),
                "Detail": str(entry.get("detail") or ""),
            }
        )
    if not rows:
        return pd.DataFrame(
            {
                "Step": pd.Series(dtype="int"),
                "Agent": pd.Series(dtype="string"),
                "Status": pd.Series(dtype="string"),
                "Backend / Model": pd.Series(dtype="string"),
                "Latency (ms)": pd.Series(dtype="float"),
                "Detail": pd.Series(dtype="string"),
            }
        )
    return pd.DataFrame(rows)


def build_rubric_dataframe(rubric: dict[str, float]) -> pd.DataFrame:
    """Build a dataframe of critic rubric dimension scores for ECharts visualization."""
    if not rubric:
        return pd.DataFrame(
            {"Criterion": pd.Series(dtype="string"), "Score": pd.Series(dtype="float")}
        )
    return pd.DataFrame(
        [{"Criterion": k, "Score": float(v)} for k, v in rubric.items()]
    )


def format_full_package_markdown(result: dict) -> str:
    """Format report, critic review, metadata, and scraped content into one downloadable Markdown file."""
    topic = result.get("topic", "Research Report")
    created_at = result.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M")
    provider_used = result.get("provider_used", "N/A")
    search_backend = result.get("search_backend", "N/A")
    critic_score = result.get("critic_score", "N/A")

    return (
        f"# {topic}\n\n"
        f"- **Generated:** {created_at}\n"
        f"- **LLM Engine:** {provider_used}\n"
        f"- **Search Backend:** {search_backend}\n"
        f"- **Critic Score:** {critic_score}\n\n"
        f"---\n\n"
        f"{result.get('report', '')}\n\n"
        f"---\n\n"
        f"## Critic Review\n\n"
        f"{result.get('feedback', '')}\n\n"
        f"---\n\n"
        f"## Search Results\n\n"
        f"{result.get('search_results', '')}\n\n"
        f"---\n\n"
        f"## Scraped Content\n\n"
        f"{result.get('scraped_content', '')}\n"
    )


def slugify_filename(topic: str) -> str:
    """Create a safe lowercase filename slug from a research topic."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(topic or "").strip().lower()).strip("-")
    return slug[:60] or "research-report"


def render_research_downloads(result: dict, key_prefix: str) -> None:
    """Render Markdown and JSON trace download buttons alongside domain word-count metadata."""
    report_text = str(result.get("report", ""))
    word_count = len(report_text.split())
    read_mins = max(1, (word_count + 199) // 200)
    slug = slugify_filename(result.get("topic", "report"))

    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(
            "Download report (.md)",
            data=report_text,
            file_name=f"{slug}-report.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            key=f"{key_prefix}_dl_report_md",
        )
        st.download_button(
            "Download full package (.md)",
            data=format_full_package_markdown(result),
            file_name=f"{slug}-full-package.md",
            mime="text/markdown",
            icon=":material/folder_zip:",
            on_click="ignore",
            key=f"{key_prefix}_dl_full_md",
        )
        st.download_button(
            "Export trace (.json)",
            data=json.dumps(
                {
                    "topic": result.get("topic"),
                    "domain": result.get("domain"),
                    "sub_queries": result.get("sub_queries"),
                    "rubric": result.get("rubric"),
                    "execution_trace": result.get("execution_trace"),
                },
                indent=2,
            ),
            file_name=f"{slug}-trace.json",
            mime="application/json",
            icon=":material/timeline:",
            on_click="ignore",
            key=f"{key_prefix}_dl_trace_json",
        )
        st.caption(
            f"Domain: **{result.get('domain', 'General')}** · "
            f"{word_count} words (~{read_mins} min read)"
        )


def render_research_details_tabs(
    result: dict,
    key_prefix: str,
    include_report_tab: bool = True,
) -> None:
    """Render structured inspection tabs for report, critic rubric, sources, scraped content, and trace."""
    tab_names = []
    if include_report_tab:
        tab_names.append("Final report")
    tab_names.extend(
        [
            "Critic & rubric",
            "Sources & citations",
            "Scraped content",
            "Agent trace & observability",
        ]
    )

    tabs = st.tabs(tab_names, key=f"{key_prefix}_tabs")
    offset = 0
    if include_report_tab:
        with tabs[0]:
            st.markdown(str(result.get("report", "")))
            st.feedback("thumbs", key=f"{key_prefix}_feedback", persist_state="session")
        offset = 1

    with tabs[offset]:
        rubric = result.get("rubric") or {}
        if rubric:
            rubric_cols = st.columns(len(rubric))
            for col, (crit, val) in zip(rubric_cols, rubric.items()):
                col.metric(crit, f"{val}/10", border=True, height="stretch")
            rubric_df = build_rubric_dataframe(rubric)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": rubric_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 10},
                    "series": [{"type": "bar", "name": "Score (/10)"}],
                },
                height=260,
                key=f"{key_prefix}_rubric_chart",
                alt="Critic rubric scores across Accuracy, Depth, Citations, and Clarity",
            )
        st.markdown(str(result.get("feedback", "")))

    with tabs[offset + 1]:
        sources_df = build_sources_dataframe(result.get("sources", []))
        if not sources_df.empty:
            st.dataframe(
                sources_df,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", width="small"),
                    "URL": st.column_config.LinkColumn("Source URL"),
                },
                key=f"{key_prefix}_sources_df",
                alt="Live web and academic sources retrieved for the current research report",
            )
        with st.expander("Raw search snippets", icon=":material/travel_explore:"):
            st.text(str(result.get("search_results", "")))

    with tabs[offset + 2]:
        st.markdown(str(result.get("scraped_content", "")))

    with tabs[offset + 3]:
        sub_queries = result.get("sub_queries") or []
        if sub_queries:
            st.markdown("**Decomposed sub-queries:** " + " · ".join(f"`{q}`" for q in sub_queries))
        trace_df = build_trace_dataframe(result.get("execution_trace", []))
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
                key=f"{key_prefix}_trace_chart",
                alt="Execution latency in milliseconds per multi-agent pipeline stage",
            )
            st.dataframe(
                trace_df,
                hide_index=True,
                column_config={
                    "Step": st.column_config.NumberColumn("Step", width="small"),
                    "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.1f ms"),
                },
                key=f"{key_prefix}_trace_df",
                alt="Step-by-step LangGraph execution trace with backends and latency",
            )
        else:
            st.caption("No execution trace available for this run.")
