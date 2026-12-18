from datetime import datetime
import os

import streamlit as st

import auth
import memory_store
import ui_helpers

st.title("Account & setup", icon=":material/manage_accounts:")
st.caption("View your active session identity, OTP delivery backends, and API configuration.")

user = ui_helpers.require_authenticated_user()
secrets_obj = ui_helpers.get_secrets_obj()
capabilities = auth.get_delivery_capabilities(secrets_obj=secrets_obj, env=os.environ)

if user is not None:
    signed_in_str = datetime.fromtimestamp(user.logged_in_at).strftime("%Y-%m-%d %H:%M:%S")
    with st.container(border=True):
        st.subheader("Active session profile", icon=":material/person:")
        st.table(
            {
                "Display name": user.display_name,
                "Identifier": user.identifier,
                "Sign-in method": ui_helpers.AUTH_METHOD_LABELS.get(user.method, user.method),
                "Session started": signed_in_str,
            },
            border="horizontal",
            width="content",
            alt="Current user session profile",
        )
        if ui_helpers.is_guest_user(user):
            if st.button(
                "Sign in to sync history",
                type="primary",
                icon=":material/login:",
                key="account_sign_in_btn",
            ):
                st.switch_page("app_pages/login.py")
        elif st.button(
            "Sign out",
            type="primary",
            icon=":material/logout:",
            key="account_sign_out_btn",
        ):
            ui_helpers.sign_out()
            st.rerun()

st.subheader("Public website & authentication channels", icon=":material/verified_user:")
st.table(
    {
        "Public access mode": "Login gate required"
        if auth.is_login_required(secrets_obj=secrets_obj, env=os.environ)
        else "Open chat first (guest isolated)",
        "Storage backend": memory_store.get_storage_backend_name(),
        "Guest hourly rate limit": f"{auth.get_public_rate_limit_per_hour(secrets_obj=secrets_obj, env=os.environ)} runs/hr",
        "Gmail / Email OTP": capabilities["email"],
        "Mobile Number OTP": capabilities["sms"],
        "Google OIDC": capabilities["oidc"],
        "Guest Preview": "Enabled"
        if auth.is_guest_login_allowed(secrets_obj=secrets_obj, env=os.environ)
        else "Disabled",
    },
    border="horizontal",
    width="content",
    alt="Configured public website access, database storage, and authentication channel status",
)

with st.expander("How to configure live Gmail OTP, SMS OTP, Google Sign-In, and Website Secrets", icon=":material/key:"):
    st.markdown(
        "Add any of the optional keys below to your `.env` file, cloud environment variables, or Streamlit Cloud **Secrets** "
        "to switch from demo/SQLite mode to full public website production:"
    )
    st.code(
        "# --- Shared AI & Search Keys (for public visitors) ---\n"
        'GROQ_API_KEY = "gsk_..."\n'
        'GEMINI_API_KEY = "AIza..."\n'
        'TAVILY_API_KEY = "tvly-..."\n\n'
        "# --- Public Website Controls & Persistent Postgres ---\n"
        'REQUIRE_LOGIN = "false"\n'
        'ALLOW_GUEST_LOGIN = "true"\n'
        'PUBLIC_RATE_LIMIT_PER_HOUR = "20"\n'
        'DATABASE_URL = "postgresql://user:pass@host:5432/dbname"\n\n'
        "# --- Gmail SMTP OTP ---\n"
        'SMTP_HOST = "smtp.gmail.com"\n'
        'SMTP_PORT = "587"\n'
        'SMTP_USER = "your_gmail@gmail.com"\n'
        'SMTP_PASSWORD = "your_16_char_gmail_app_password"\n\n'
        "# --- Or Resend Email API ---\n"
        'RESEND_API_KEY = "re_..."\n'
        'OTP_FROM_EMAIL = "AI Research Agent <noreply@yourdomain.com>"\n\n'
        "# --- Twilio SMS OTP ---\n"
        'TWILIO_ACCOUNT_SID = "AC..."\n'
        'TWILIO_AUTH_TOKEN = "..."\n'
        'TWILIO_FROM_NUMBER = "+1..."\n'
        '# TWILIO_MESSAGING_SERVICE_SID = "MG..."\n\n'
        "# --- Or Fast2SMS (India) / Textbelt / Webhook ---\n"
        'FAST2SMS_API_KEY = "..."\n'
        'TEXTBELT_API_KEY = "..."\n'
        'SMS_WEBHOOK_URL = "https://your-sms-gateway.example/send"\n\n'
        "# --- Optional Google Sign-In (OIDC) ---\n"
        "[auth]\n"
        'redirect_uri = "https://<your-domain>/oauth2callback"\n'
        'cookie_secret = "<strong-random-secret>"\n'
        'client_id = "<google-client-id>"\n'
        'client_secret = "<google-client-secret>"\n'
        'server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"',
        language="toml",
    )
