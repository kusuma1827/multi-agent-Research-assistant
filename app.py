import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    for key in ("MISTRAL_API_KEY", "TAVILY_API_KEY"):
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
    st.header("API Keys")
    mistral_configured = bool(os.getenv("MISTRAL_API_KEY"))
    tavily_configured = bool(os.getenv("TAVILY_API_KEY"))

    if mistral_configured and tavily_configured:
        st.success("API keys loaded from environment/secrets.")
    else:
        st.info("Enter your API keys below (or configure them in Streamlit Secrets).")

    mistral_input = st.text_input(
        "Mistral API Key",
        type="password",
        placeholder="Configured" if mistral_configured else "Enter MISTRAL_API_KEY",
    )
    tavily_input = st.text_input(
        "Tavily API Key",
        type="password",
        placeholder="Configured" if tavily_configured else "Enter TAVILY_API_KEY",
    )
    if mistral_input.strip():
        os.environ["MISTRAL_API_KEY"] = mistral_input.strip()
    if tavily_input.strip():
        os.environ["TAVILY_API_KEY"] = tavily_input.strip()

topic = st.text_input("Enter a research topic")

if st.button("Generate Report"):
    if not topic.strip():
        st.warning("Please enter a topic.")
    elif not os.getenv("MISTRAL_API_KEY") or not os.getenv("TAVILY_API_KEY"):
        st.error("Please configure both MISTRAL_API_KEY and TAVILY_API_KEY in the sidebar or Streamlit Secrets.")
    else:
        try:
            with st.spinner("Running research pipeline..."):
                result = run_research_pipeline(topic)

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


        