import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    for key in (
        "MISTRAL_API_KEY",
        "TAVILY_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "LLM_PROVIDER",
    ):
        if not os.getenv(key) and key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from run_pipeline import run_research_pipeline

st.set_page_config(page_title="AI Research Agent", layout="wide")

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
    env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not env_provider:
        if os.getenv("GROQ_API_KEY"):
            env_provider = "groq"
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            env_provider = "gemini"
        else:
            env_provider = "mistral"
    default_index = next(
        (i for i, label in enumerate(provider_labels) if provider_map[label][0] == env_provider),
        0,
    )
    selected_label = st.selectbox("LLM Provider", provider_labels, index=default_index)
    provider_code, llm_env_var = provider_map[selected_label]
    os.environ["LLM_PROVIDER"] = provider_code

    llm_configured = bool(os.getenv(llm_env_var))
    tavily_configured = bool(os.getenv("TAVILY_API_KEY"))

    if tavily_configured and llm_configured:
        st.success("API keys loaded from environment/secrets.")
    elif tavily_configured:
        st.info("Tavily key loaded. Enter an LLM key or run in live search fallback mode.")
    else:
        st.info("Enter your API keys below (or configure them in Streamlit Secrets).")

    llm_input = st.text_input(
        f"{selected_label} Key",
        type="password",
        placeholder="Configured" if llm_configured else f"Enter {llm_env_var}",
    )
    tavily_input = st.text_input(
        "Tavily API Key",
        type="password",
        placeholder="Configured" if tavily_configured else "Enter TAVILY_API_KEY",
    )
    if llm_input.strip():
        os.environ[llm_env_var] = llm_input.strip()
    if tavily_input.strip():
        os.environ["TAVILY_API_KEY"] = tavily_input.strip()

topic = st.text_input("Enter a research topic")

if st.button("Generate Report"):
    if not topic.strip():
        st.warning("Please enter a topic.")
    elif not os.getenv("TAVILY_API_KEY"):
        st.error("Please configure TAVILY_API_KEY in the sidebar or Streamlit Secrets.")
    else:
        try:
            with st.spinner("Running research pipeline..."):
                result = run_research_pipeline(topic)

            if result.get("llm_warning"):
                st.info(result["llm_warning"])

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


        