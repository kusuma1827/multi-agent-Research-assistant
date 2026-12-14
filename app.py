from collections.abc import Mapping
import os

from dotenv import load_dotenv
import streamlit as st

import agents
import run_pipeline
import tools

load_dotenv()

st.set_page_config(page_title="AI Research Agent", layout="wide")


def _read_configured_value(key: str) -> str:
    """Read and normalize a secret/env value without mutating global os.environ."""
    env_val = tools.clean_api_key(os.getenv(key))
    if env_val:
        return env_val
    try:
        if key in st.secrets:
            val = tools.clean_api_key(str(st.secrets[key]))
            if val:
                return val
        for section in st.secrets.values():
            if isinstance(section, Mapping) and key in section:
                val = tools.clean_api_key(str(section[key]))
                if val:
                    return val
    except Exception:
        pass
    return ""


def _resolve_initial_provider(provider_map: dict[str, tuple[str, str]]) -> int:
    """Choose the default LLM provider index from configured secrets/environment."""
    env_provider = _read_configured_value("LLM_PROVIDER").lower()
    if not env_provider:
        if _read_configured_value("GROQ_API_KEY"):
            env_provider = "groq"
        elif _read_configured_value("GEMINI_API_KEY") or _read_configured_value("GOOGLE_API_KEY"):
            env_provider = "gemini"
        else:
            env_provider = "mistral"
    provider_labels = list(provider_map.keys())
    return next(
        (i for i, label in enumerate(provider_labels) if provider_map[label][0] == env_provider),
        0,
    )


st.title("AI Research Agent")
st.caption("Created by Kusumarani P | [GitHub](https://github.com/kusuma1827)")
st.write("Searches, scrapes, writes, and critiques a research report.")

with st.sidebar:
    st.header("API Configuration")
    provider_map = {
        "Mistral AI": ("mistral", "MISTRAL_API_KEY"),
        "Groq (Free Tier)": ("groq", "GROQ_API_KEY"),
        "Google Gemini (Free Tier)": ("gemini", "GEMINI_API_KEY"),
    }
    provider_labels = list(provider_map.keys())
    default_index = _resolve_initial_provider(provider_map)
    selected_label = st.selectbox(
        "LLM Provider",
        provider_labels,
        index=default_index,
        key="llm_provider_label",
    )
    provider_code, llm_env_var = provider_map[selected_label]

    env_llm_key = _read_configured_value(llm_env_var)
    if provider_code == "gemini" and not env_llm_key:
        env_llm_key = _read_configured_value("GOOGLE_API_KEY")
    env_tavily_key = _read_configured_value("TAVILY_API_KEY")

    status_slot = st.container()

    llm_input = st.text_input(
        f"{selected_label} Key",
        type="password",
        key=f"llm_key_{provider_code}",
        placeholder="Configured (enter to override)" if env_llm_key else f"Enter {llm_env_var}",
    )
    tavily_input = st.text_input(
        "Tavily API Key",
        type="password",
        key="tavily_api_key_input",
        placeholder="Configured (enter to override)" if env_tavily_key else "Enter TAVILY_API_KEY",
    )

    typed_llm_key = tools.clean_api_key(llm_input)
    typed_tavily_key = tools.clean_api_key(tavily_input)
    effective_llm_key = typed_llm_key or env_llm_key
    effective_tavily_key = typed_tavily_key or env_tavily_key

    fallback_llm_keys = {
        "mistral": tools.clean_api_key(st.session_state.get("llm_key_mistral"))
        or _read_configured_value("MISTRAL_API_KEY"),
        "groq": tools.clean_api_key(st.session_state.get("llm_key_groq"))
        or _read_configured_value("GROQ_API_KEY"),
        "gemini": tools.clean_api_key(st.session_state.get("llm_key_gemini"))
        or _read_configured_value("GEMINI_API_KEY")
        or _read_configured_value("GOOGLE_API_KEY"),
    }

    with status_slot:
        if effective_tavily_key and effective_llm_key:
            if typed_llm_key or typed_tavily_key:
                st.success("API keys ready.")
            else:
                st.success("API keys loaded from environment/secrets.")
        elif effective_tavily_key:
            st.info("Tavily key loaded. Enter an LLM key or run in live search fallback mode.")
        elif effective_llm_key:
            st.info(
                f"{selected_label} key loaded. Enter a Tavily key or run with fallback public web search."
            )
        else:
            st.info(
                "Enter your API keys below (or configure them in Streamlit Secrets). "
                "Fallback public web search is available without a Tavily key."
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
        if tavily_ok:
            st.success(tavily_msg)
        else:
            st.error(tavily_msg)
        if llm_ok:
            st.success(llm_msg)
        else:
            st.error(llm_msg)

topic = st.text_input("Enter a research topic", key="research_topic")

if st.button(
    "Generate Report",
    type="primary",
    icon=":material/search:",
    key="generate_report_btn",
):
    if not topic.strip():
        st.warning("Please enter a topic.")
    else:
        try:
            with st.spinner("Running research pipeline..."):
                result = run_pipeline.run_research_pipeline(
                    topic.strip(),
                    provider=provider_code,
                    llm_api_key=effective_llm_key,
                    tavily_api_key=effective_tavily_key,
                    fallback_llm_keys=fallback_llm_keys,
                )

            if result.get("search_warning"):
                st.warning(result["search_warning"], title="Search fallback active")

            if result.get("llm_warning"):
                st.info(result["llm_warning"], icon=":material/info:")

            st.subheader("Search Results")
            st.write(result["search_results"])

            st.subheader("Scraped Content")
            st.write(result["scraped_content"])

            st.subheader("Final Report")
            st.write(result["report"])

            st.subheader("Critic Feedback")
            st.write(result["feedback"])
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")