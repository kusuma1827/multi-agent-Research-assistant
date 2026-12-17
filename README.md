# Multi-Agent Research Assistant

A final-year capstone multi-agent AI research system built with **LangGraph**, **LangChain**, **Tavily Search**, **arXiv**, **BeautifulSoup**, and **Streamlit**. The application automates the entire research lifecycle—query routing & decomposition, parallel multi-source retrieval, concurrent full-page extraction, citation-grounded synthesis, 4-criterion rubric critique with conditional refinement, execution observability, and persistent SQLite memory—protected behind a multi-method login experience.

## Live Demo

🚀 https://multi-agent-research-assistant-cqgjqntslezhdlvrmnxabt.streamlit.app/

## Capstone Architecture & Implemented Future Scope

Every limitation noted in the initial presentation architecture has been implemented:

1. **Explicit Multi-Agent Orchestration & Routing (`LangGraph StateGraph`)**:
   - **Router Agent** classifies the research domain (`Technical / Academic`, `Current Developments`, `General Research`) and decomposes queries into focused sub-queries.
   - **Parallel Search Agent** executes sub-queries + optional **arXiv** paper retrieval concurrently via `ThreadPoolExecutor` and deduplicates numbered citations `[1]..[N]`.
   - **Concurrent Reader Agent** scrapes multiple candidate URLs simultaneously (`scrape_urls_concurrent`) with Wikipedia REST fallback.
   - **Writer Agent** produces structured Markdown reports with inline citations `[1]`, `[2]` across 3 depth modes (`Executive Brief`, `Standard`, `Deep Dive`).
   - **Critic & Conditional Refiner Loop** evaluates 4 rubric dimensions (`Accuracy & Grounding`, `Depth & Coverage`, `Citation Quality`, `Clarity & Structure`) and triggers a conditional refinement pass when the score is below `7.5/10`.
2. **All-LLM Resilience & Extractive NLP Synthesis Fallback**:
   - Handles `400/401/402/403/404/429/5xx`, timeouts, tool-calling rejections, and missing keys without crashing.
   - Retries with backoff across candidate models within the selected provider, fails over automatically across configured providers (`Groq`, `Google Gemini`, `Mistral AI`), and falls back to TF-IDF keyword sentence scoring with inline citations when no active LLM key is available.
3. **Observability & Execution Traces**:
   - Records per-node stage latency, status, backend/model, and detail into `execution_trace`, visualized via interactive Apache ECharts charts and JSON trace export.
4. **MCP-Compatible Tool Layer & Live Sandbox (`app_pages/architecture.py`)**:
   - Exposes `get_mcp_tool_manifest()` JSON schemas for `web_search`, `arxiv_search`, `wikipedia_search`, and `web_scrape` with an interactive tool tester.
5. **Persistent SQLite Memory (`memory_store.py`)**:
   - Persists reports, rubric scores, sources, and execution traces in `data/research_memory.db` across sessions, surfaces related prior research automatically, and enables side-by-side report comparison in **Research history**.
6. **Multi-Method Sign-In Page (`app_pages/login.py` + `auth.py`)**:
   - **Gmail / Email OTP** (salted SHA-256 hash, TTL, cooldown, Resend/Gmail SMTP + Preview OTP fallback).
   - **Mobile Number OTP** (country-aware E.164 normalization, Twilio / Fast2SMS / SMS Webhook + Preview OTP fallback).
   - **Google Sign-In (OIDC)** via native `st.login()` and optional **Guest Preview Access**.

## Setup Instructions

```bash
git clone https://github.com/kusuma1827/multi-agent-Research-assistant.git
cd multi-agent-Research-assistant

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```bash
pytest -v tests/test_app.py
```

## Author

Created by **Kusumarani P**

GitHub: https://github.com/kusuma1827
