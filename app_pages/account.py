from datetime import datetime
import os

import streamlit as st

import auth
import ui_helpers

st.title("Account & setup", icon=":material/manage_accounts:")
st.caption("View your active session identity, OTP delivery backends, and API configuration.")

user = ui_helpers.get_active_user()
secrets_obj = ui_helpers.get_secrets_obj()
capabilities = auth.get_delivery_capabilities(secrets_obj=secrets_obj, env=os.environ)

if user is not None:
    signed_in_str = datetime.fromtimestamp(user.logged_in_at).strftime("%Y-%m-%d %H:%M:%S")
    with st.container(border=True):
        st.subheader("Signed-in profile", icon=":material/person:")
        st.table(
            {
                "Display name": user.display_name,
                "Identifier": user.identifier,
                "Sign-in method": ui_helpers.AUTH_METHOD_LABELS.get(user.method, user.method),
                "Session started": signed_in_str,
            },
            border="horizontal",
            width="content",
            alt="Current signed-in user session profile",
        )
        if st.button(
            "Sign out",
            type="primary",
            icon=":material/logout:",
            key="account_sign_out_btn",
        ):
            ui_helpers.sign_out()
            st.rerun()

st.subheader("Authentication delivery channels", icon=":material/verified_user:")
st.table(
    {
        "Gmail / Email OTP": capabilities["email"],
        "Mobile Number OTP": capabilities["sms"],
        "Google OIDC": capabilities["oidc"],
        "Guest Preview": "Enabled"
        if auth.is_guest_login_allowed(secrets_obj=secrets_obj, env=os.environ)
        else "Disabled",
    },
    border="horizontal",
    width="content",
    alt="Configured authentication and OTP delivery channel status",
)

with st.expander("How to configure live Gmail OTP, SMS OTP, and Google Sign-In", icon=":material/key:"):
    st.markdown(
        "Add any of the optional keys below to your `.env` file or Streamlit Cloud **Secrets** "
        "to switch from Preview OTP mode to real email/SMS delivery:"
    )
    st.code(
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
        'TWILIO_FROM_NUMBER = "+1..."\n\n'
        "# --- Or Fast2SMS (India) / Webhook ---\n"
        'FAST2SMS_API_KEY = "..."\n'
        'SMS_WEBHOOK_URL = "https://your-sms-gateway.example/send"\n\n'
        "# --- Optional Google Sign-In (OIDC) ---\n"
        "[auth]\n"
        'redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"\n'
        'cookie_secret = "<strong-random-secret>"\n'
        'client_id = "<google-client-id>"\n'
        'client_secret = "<google-client-secret>"\n'
        'server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"',
        language="toml",
    )
