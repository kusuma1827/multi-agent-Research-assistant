# Multi-Agent Research Assistant

A ChatGPT- and Perplexity-style multi-agent AI research web application built with **LangGraph**, **LangChain**, **Tavily Search**, **arXiv**, **BeautifulSoup**, and **Streamlit**. Anyone can open the website in a browser, ask research questions, watch live multi-agent reasoning steps, inspect citation-grounded reports, and ask conversational follow-up questions.

## Live Demo

https://multi-agent-research-assistant-cqgjqntslezhdlvrmnxabt.streamlit.app/

## Key Features

1. **ChatGPT-Style Conversational Research & Report Studio (`app_pages/workspace.py`)**:
   - **Chat assistant (default)**: Open directly into chat with clickable topic suggestions, live streaming responses (`st.write_stream`), compact agent step timelines, interactive follow-up Q&A (`answer_followup_question`), clickable follow-up prompts, and sidebar chat threads (`New chat` + `Recent chats`).
   - **Report studio**: Structured topic bar with persistent search bar history, depth controls (`Executive Brief`, `Standard`, `Deep Dive`), arXiv toggle, ECharts quality/latency charts, and Markdown / JSON trace downloads.
2. **LangGraph Multi-Agent Orchestration (`run_pipeline.py`)**:
   - **Router Agent** classifies domain and decomposes queries into focused sub-queries.
   - **Parallel Search Agent** executes web + optional **arXiv** queries concurrently via `ThreadPoolExecutor`.
   - **Concurrent Reader Agent** scrapes primary URLs in parallel with Wikipedia REST fallback.
   - **Writer, Critic & Conditional Refiner Loop** synthesizes inline-cited Markdown (`[1]`, `[2]`), evaluates a 4-criterion rubric, and refines drafts scoring below `7.5/10`.
3. **All-LLM Resilience & Zero-Key Fallback**:
   - Automatically retries across candidate models, fails over across `Groq`, `Google Gemini`, and `Mistral AI`, and falls back to TF-IDF extractive NLP synthesis + DuckDuckGo/Wikipedia/arXiv when no paid API keys are active.
4. **Open-First Demo Access & Multi-User Isolation (`auth.py`, `memory_store.py`)**:
   - **Open Chat First by Default**: Visitors enter the Research Chat workspace immediately as an isolated `guest:<id>` session (`REQUIRE_LOGIN="false"`, `ALLOW_GUEST_LOGIN="true"`), with optional **Sign in** via **Email & Password**, **Gmail/Email OTP** (Resend / Gmail SMTP / Demo Preview OTP), **Mobile Number OTP** (Twilio / Fast2SMS / Textbelt / Webhook / Demo Preview OTP), or **Google Sign-In** (`st.login()`).
   - **SQLite locally + PostgreSQL in production**: Automatically uses PostgreSQL when `DATABASE_URL` is configured (Render, Neon, Supabase) or falls back to SQLite (`data/research_memory.db`) for user accounts, saved reports, search history, and chat threads.
   - **Optional Strict Login Gate**: Set `REQUIRE_LOGIN="true"`, `ALLOW_GUEST_LOGIN="false"`, and `OTP_DEMO_MODE="false"` in `.env` or Streamlit Secrets to enforce mandatory authenticated access.

---

## Launch as a Public Website (For Others to Use)

### Option 1: Free Hosting on Streamlit Community Cloud (`*.streamlit.app`)
1. Push this repository to GitHub (make sure `.env` and `.streamlit/secrets.toml` are never committed).
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** (or open your existing app) with **Main file path** = `app.py`.
3. Go to **App settings → Sharing** and set access to **Public** so anyone with the URL can open it without logging into GitHub.
4. Go to **App settings → Secrets** and add your shared keys (use [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) as a guide):
   ```toml
   GROQ_API_KEY = "gsk_..."
   GEMINI_API_KEY = "AIza..."
   TAVILY_API_KEY = "tvly-..."
   REQUIRE_LOGIN = "false"
   ALLOW_GUEST_LOGIN = "true"
   PUBLIC_RATE_LIMIT_PER_HOUR = "20"
   # Optional persistent PostgreSQL (Neon / Supabase) so history survives restarts:
   # DATABASE_URL = "postgresql://..."
   ```
5. Share your `https://<your-app>.streamlit.app/` URL with anyone.

### Option 2: Custom-Domain Website (`yourname.com`) via Render / Railway / Cloud Run
This repository includes a production [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml):
1. Create a free PostgreSQL database on [Neon](https://neon.tech), [Supabase](https://supabase.com), or Render so saved reports and chat threads persist permanently.
2. Deploy via **Render** (connect your GitHub repo using `render.yaml`), **Railway**, or **Google Cloud Run** (`gcloud run deploy --source .`).
3. Add environment variables (`GROQ_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL`, `REQUIRE_LOGIN=true`, `ALLOW_GUEST_LOGIN=false`).
4. Attach your custom domain in the hosting dashboard (e.g., `research.yourdomain.com`) with automatic HTTPS.

---

## Local Development & Tests

```bash
git clone https://github.com/kusuma1827/multi-agent-Research-assistant.git
cd multi-agent-Research-assistant

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Run automated tests:

```bash
pytest -v tests/test_app.py
```

## Author

Created by **Kusumarani P** — GitHub: https://github.com/kusuma1827
