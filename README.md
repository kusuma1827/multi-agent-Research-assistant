# Multi-Agent Research Assistant

A multi-agent AI research system built with LangChain, Tavily Search, BeautifulSoup, and Streamlit. The application automates web research by searching live sources, extracting content concurrently, generating structured research reports at selectable depth levels, and providing automated critique and feedback—protected behind a multi-method login experience.

## Live Demo

🚀 https://multi-agent-research-assistant-cqgjqntslezhdlvrmnxabt.streamlit.app/

## Features

- **Multi-Method Sign-In Page (`app_pages/login.py` + `auth.py`)**:
  - **Gmail / Email OTP**: 6-digit time-limited, salted-SHA-256 OTP via Gmail SMTP / Resend API (with Preview OTP fallback when unconfigured).
  - **Mobile Number OTP**: Country-aware E.164 phone validation (`+91`, `+1`, `+44`, etc.) via Twilio, Fast2SMS, or SMS Webhook (with Preview OTP fallback when unconfigured).
  - **Google Sign-In (OIDC)**: Native Streamlit `st.login()` integration when `[auth]` is configured in Streamlit Secrets.
  - **Guest Preview Access**: Optional one-click workspace access for demo reviewers.
- **Upgraded Research Workspace (`app_pages/workspace.py`)**:
  - Live step-by-step `st.status` progress timeline (Search → Scrape → Write → Critique).
  - Report depth modes (**Executive Brief**, **Standard**, **Deep Dive**) and configurable source count (`3–8`).
  - Interactive KPI summary metrics, tabbed report/critique/sources/scraped views, clickable source links table, and **Download Report (`.md`)** / **Download Full Package (`.md`)** exports.
  - Quick example topic pills and session-persisted results.
- **Multi-Page Navigation (`st.navigation`)**:
  - **Research workspace**, **Research history** (filter, preview, reload, and export session reports), and **Account & setup** (profile, OTP delivery diagnostics, Secrets template).
- **Resilient Multi-Provider AI & Search Fallbacks**:
  - Supports **Mistral AI**, **Groq**, and **Google Gemini** with per-session API keys and automatic failover.
  - Falls back to Tavily keyless, DuckDuckGo HTML, and Wikipedia API when a search key is missing/rejected, and falls back to concurrent BeautifulSoup extractive synthesis if no active LLM plan is available.

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/kusuma1827/multi-agent-Research-assistant.git
cd multi-agent-Research-assistant
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables / Secrets

Create a `.env` file (or configure Streamlit Secrets in `.streamlit/secrets.toml` / Streamlit Cloud):

```env
# LLM & Search (configure at least one active LLM key for AI synthesis)
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
MISTRAL_API_KEY=your_mistral_api_key

# Optional: Live Gmail / SMTP OTP Delivery
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your_gmail@gmail.com
SMTP_PASSWORD=your_gmail_app_password
# Or Resend HTTP API:
# RESEND_API_KEY=re_...

# Optional: Live SMS OTP Delivery
# TWILIO_ACCOUNT_SID=AC...
# TWILIO_AUTH_TOKEN=...
# TWILIO_FROM_NUMBER=+1...
# Or FAST2SMS_API_KEY=... / SMS_WEBHOOK_URL=...
```

> **Note:** When SMTP/Resend or Twilio/Fast2SMS credentials are not configured yet, OTP login automatically runs in **Preview OTP mode** so you can sign in and test the full verification flow immediately. Set `OTP_DEMO_MODE=false` in production to require live delivery.

### 4. Run the Application & Tests

```bash
streamlit run app.py
```

Run the test suite:

```bash
pytest -v tests/test_app.py
```

## Repository Structure

```text
multi-agent-research-assistant/
├── .streamlit/
│   └── config.toml         # Dual light/dark theme tokens
├── app_pages/
│   ├── login.py            # Gmail/Phone OTP, Google OIDC, and Guest login
│   ├── workspace.py        # Multi-agent research workspace
│   ├── history.py          # Session report history & export
│   └── account.py          # Profile, OTP channel diagnostics, and setup guide
├── tests/
│   └── test_app.py         # Unit and Streamlit AppTest suite
├── app.py                  # Multipage router & auth gate
├── auth.py                 # OTP hashing, validation, and email/SMS delivery
├── agents.py               # LLM provider selection, search/scrape agents, chains
├── run_pipeline.py         # Orchestration, failover, and extractive fallback
├── tools.py                # Tavily/DDG/Wikipedia search and concurrent scraping
├── ui_helpers.py           # Session state, sidebar controls, and export formatters
├── requirements.txt
└── README.md
```

## Author

Created by **Kusumarani P**

GitHub: https://github.com/kusuma1827
