from collections.abc import Mapping
from datetime import datetime
import hashlib
import os

import pandas as pd
import streamlit as st

import agents
import auth
import tools

_MODULE_API_VERSION = 2

PROVIDER_MAP: dict[str, tuple[str, str]] = {
    "Mistral AI": ("mistral", "MISTRAL_API_KEY"),
    "Groq (Free Tier)": ("groq", "GROQ_API_KEY"),
    "Google Gemini (Free Tier)": ("gemini", "GEMINI_API_KEY"),
}

AUTH_METHOD_LABELS: dict[str, str] = {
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
    """Populate session auth_user when the user signed in via Streamlit OIDC."""
    if st.session_state.get("auth_user") is not None:
        return
    if not is_oidc_signed_in():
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


def sign_out() -> None:
    """Clear active authentication and research session state."""
    for key in (
        "auth_user",
        "otp_challenge",
        "pending_display_name",
    ):
        st.session_state.pop(key, None)
    if is_oidc_signed_in():
        try:
            st.logout()
        except Exception:
            pass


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


def render_sidebar(user: auth.AuthUser) -> None:
    """Render shared signed-in user summary and API configuration controls."""
    with st.sidebar:
        with st.container(border=True):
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

        st.header("API configuration")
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
                        "Keys loaded from environment/secrets. Built-in public search & Extractive NLP run automatically if keys have no quota.",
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
