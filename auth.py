from collections.abc import Mapping
from dataclasses import dataclass, field
from email.message import EmailMessage
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import smtplib
import time
import uuid

import requests

import memory_store
from tools import clean_api_key

_MODULE_API_VERSION = 2

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")

COUNTRY_CODES: dict[str, str] = {
    "India (+91)": "+91",
    "United States / Canada (+1)": "+1",
    "United Kingdom (+44)": "+44",
    "Australia (+61)": "+61",
    "Germany (+49)": "+49",
    "Japan (+81)": "+81",
    "Singapore (+65)": "+65",
    "United Arab Emirates (+971)": "+971",
    "Custom (+...)": "",
}

OTP_TTL_SECONDS = 300
OTP_RESEND_COOLDOWN_SECONDS = 30
OTP_MAX_ATTEMPTS = 5
PBKDF2_ITERATIONS = 200_000


@dataclass
class OtpChallenge:
    """In-session OTP challenge storing a salted hash rather than plaintext code."""

    channel: str
    destination: str
    code_hash: str
    salt: str
    expires_at: float
    created_at: float
    attempts: int = 0
    max_attempts: int = OTP_MAX_ATTEMPTS
    delivery_mode: str = "preview"
    delivery_note: str = ""
    preview_code: str | None = None


@dataclass
class AuthUser:
    """Authenticated user record stored in session state."""

    identifier: str
    display_name: str
    method: str
    logged_in_at: float = field(default_factory=time.time)
    email: str = ""
    phone: str = ""
    picture: str = ""


def read_secret_value(
    key: str,
    secrets_obj: Mapping | None = None,
    env: Mapping[str, str] | None = None,
    clean: bool = True,
) -> str:
    """Read a configuration value from environment variables or nested Streamlit secrets."""
    import os

    source_env = env if env is not None else os.environ
    raw_env = source_env.get(key, "")
    val = clean_api_key(raw_env) if clean else str(raw_env or "").strip()
    if val:
        return val

    if secrets_obj is not None:
        try:
            if key in secrets_obj:
                raw = str(secrets_obj[key] or "")
                val = clean_api_key(raw) if clean else raw.strip()
                if val:
                    return val
            for section_name in ("otp", "email", "sms", "auth", "app"):
                if section_name in secrets_obj and isinstance(secrets_obj[section_name], Mapping):
                    sec = secrets_obj[section_name]
                    if key in sec:
                        raw = str(sec[key] or "")
                        val = clean_api_key(raw) if clean else raw.strip()
                        if val:
                            return val
            for section in secrets_obj.values():
                if isinstance(section, Mapping) and key in section:
                    raw = str(section[key] or "")
                    val = clean_api_key(raw) if clean else raw.strip()
                    if val:
                        return val
        except Exception:
            pass
    return ""


def normalize_email(raw_email: str | None) -> str:
    """Normalize an email address by stripping whitespace and lowercasing."""
    return str(raw_email or "").strip().lower()


def validate_email(raw_email: str | None, gmail_only: bool = False) -> tuple[bool, str, str]:
    """Validate an email/Gmail address and return (ok, normalized_email, message)."""
    email = normalize_email(raw_email)
    if not email:
        return False, "", "Please enter your Gmail or email address."
    if len(email) > 254 or not EMAIL_REGEX.match(email):
        return False, "", "Please enter a valid email address (for example, name@gmail.com)."
    if gmail_only and not email.endswith(("@gmail.com", "@googlemail.com")):
        return False, "", "Please enter a Gmail address ending in @gmail.com."
    return True, email, ""


def normalize_phone(raw_phone: str | None, country_code: str = "+91") -> str:
    """Normalize a mobile number into E.164 format (+<country><subscriber>)."""
    raw = str(raw_phone or "").strip()
    if not raw:
        return ""
    if raw.startswith("+"):
        digits = re.sub(r"\D", "", raw)
        return f"+{digits}" if digits else ""
    if raw.startswith("00") and len(re.sub(r"\D", "", raw)) > 8:
        digits = re.sub(r"\D", "", raw)[2:]
        return f"+{digits}"
    cc_digits = re.sub(r"\D", "", str(country_code or ""))
    local_digits = re.sub(r"\D", "", raw)
    if cc_digits and local_digits.startswith("0") and len(local_digits) > 9:
        local_digits = local_digits.lstrip("0")
    if cc_digits and local_digits.startswith(cc_digits) and len(local_digits) >= len(cc_digits) + 7:
        return f"+{local_digits}"
    combined = f"{cc_digits}{local_digits}"
    return f"+{combined}" if combined else ""


def validate_phone(raw_phone: str | None, country_code: str = "+91") -> tuple[bool, str, str]:
    """Validate a phone number and return (ok, e164_phone, error_message)."""
    normalized = normalize_phone(raw_phone, country_code=country_code)
    if not normalized:
        return False, "", "Please enter your mobile number."
    digits = normalized.lstrip("+")
    if not digits.isdigit() or not (8 <= len(digits) <= 15):
        return False, "", "Enter a valid mobile number with country code (8 to 15 digits)."
    if normalized.startswith("+91") and len(digits) != 12:
        return False, "", "Enter a valid 10-digit Indian mobile number (+91)."
    if normalized.startswith("+1") and len(digits) != 11:
        return False, "", "Enter a valid 10-digit US/Canada mobile number (+1)."
    return True, normalized, ""


def mask_destination(channel: str, destination: str) -> str:
    """Mask an email address or phone number for UI display."""
    if channel == "email" and "@" in destination:
        local, domain = destination.split("@", 1)
        if len(local) <= 2:
            masked_local = local[0] + "*" * max(1, len(local) - 1)
        else:
            masked_local = local[:2] + "*" * max(2, len(local) - 3) + local[-1]
        return f"{masked_local}@{domain}"
    digits = destination
    if len(digits) <= 4:
        return "*" * len(digits)
    return f"{digits[:3]}****{digits[-4:]}"


def _hash_otp(salt: str, destination: str, code: str) -> str:
    """Compute a salted SHA-256 digest of the OTP bound to the destination."""
    payload = f"{salt}:{destination}:{code}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_otp_code(length: int = 6) -> str:
    """Generate a cryptographically secure numeric OTP."""
    upper = 10**length
    return f"{secrets.randbelow(upper):0{length}d}"


def _is_demo_mode_allowed(secrets_obj: Mapping | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Return True unless OTP_DEMO_MODE is explicitly disabled for strict production."""
    flag = read_secret_value("OTP_DEMO_MODE", secrets_obj=secrets_obj, env=env, clean=False).lower()
    if not flag:
        return True
    return flag not in {"0", "false", "no", "off"}


def _is_demo_forced(secrets_obj: Mapping | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Return True when OTP_DEMO_MODE explicitly forces preview OTP delivery."""
    flag = read_secret_value("OTP_DEMO_MODE", secrets_obj=secrets_obj, env=env, clean=False).lower()
    return flag in {"1", "true", "yes", "on"}


def is_guest_login_allowed(secrets_obj: Mapping | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Return True by default unless ALLOW_GUEST_LOGIN explicitly disables guest access."""
    flag = read_secret_value("ALLOW_GUEST_LOGIN", secrets_obj=secrets_obj, env=env, clean=False).lower()
    if not flag:
        return True
    return flag not in {"0", "false", "no", "off"}


def is_login_required(secrets_obj: Mapping | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Return False by default (open-first demo) unless REQUIRE_LOGIN enables a login gate."""
    flag = read_secret_value("REQUIRE_LOGIN", secrets_obj=secrets_obj, env=env, clean=False).lower()
    return flag in {"1", "true", "yes", "on"}


def validate_password(password: str | None) -> tuple[bool, str]:
    """Validate account password strength and length."""
    pwd = str(password or "")
    if not pwd.strip():
        return False, "Please enter a password."
    if len(pwd) < 8:
        return False, "Password must be at least 8 characters long."
    if len(pwd) > 128:
        return False, "Password must be 128 characters or fewer."
    return True, ""


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Compute a salted PBKDF2-HMAC-SHA256 digest and return (password_hash, salt)."""
    use_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        use_salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return digest, use_salt


def verify_password(password: str, expected_hash: str, salt: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 digest in constant time."""
    if not password or not expected_hash or not salt:
        return False
    computed, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(computed, expected_hash)


def register_password_account(
    email: str | None,
    password: str | None,
    display_name: str | None = None,
    db_path: Path | str | None = None,
) -> AuthUser:
    """Create a new password-protected user account and return the signed-in AuthUser."""
    ok_email, norm_email, email_err = validate_email(email)
    if not ok_email:
        raise ValueError(email_err)
    ok_pwd, pwd_err = validate_password(password)
    if not ok_pwd:
        raise ValueError(pwd_err)

    pwd_hash, salt = hash_password(str(password))
    clean_name = " ".join(str(display_name or "").split()).strip() or norm_email.split("@")[0]
    created = memory_store.create_user(
        email=norm_email,
        display_name=clean_name,
        password_hash=pwd_hash,
        password_salt=salt,
        db_path=db_path,
    )
    return AuthUser(
        identifier=created["email"],
        display_name=created["display_name"],
        method="password",
        email=created["email"],
    )


def authenticate_password_account(
    email: str | None,
    password: str | None,
    db_path: Path | str | None = None,
) -> tuple[AuthUser | None, str]:
    """Authenticate an existing email/password account and return (AuthUser, error_message)."""
    ok_email, norm_email, email_err = validate_email(email)
    if not ok_email:
        return None, email_err
    if not str(password or ""):
        return None, "Please enter your password."

    record = memory_store.get_user_by_email(norm_email, db_path=db_path)
    if record is None or not verify_password(
        str(password),
        str(record.get("password_hash") or ""),
        str(record.get("password_salt") or ""),
    ):
        return None, "Invalid email or password."

    try:
        memory_store.update_user_last_login(norm_email, db_path=db_path)
    except Exception:
        pass

    return (
        AuthUser(
            identifier=record["email"],
            display_name=str(record.get("display_name") or norm_email.split("@")[0]),
            method="password",
            email=record["email"],
        ),
        "",
    )


def get_public_rate_limit_per_hour(secrets_obj: Mapping | None = None, env: Mapping[str, str] | None = None) -> int:
    """Return max hourly research runs per public guest session (0 disables)."""
    raw = read_secret_value("PUBLIC_RATE_LIMIT_PER_HOUR", secrets_obj=secrets_obj, env=env, clean=False)
    if not raw:
        return 20
    try:
        return max(0, int(raw))
    except ValueError:
        return 20


def create_guest_user(display_name: str | None = None) -> AuthUser:
    """Create a per-session isolated guest user so concurrent visitors never share history."""
    cleaned_name = str(display_name or "").strip() or "Guest"
    session_token = uuid.uuid4().hex[:12]
    return AuthUser(
        identifier=f"guest:{session_token}",
        display_name=cleaned_name,
        method="guest",
    )


def is_oidc_configured(secrets_obj: Mapping | None = None) -> tuple[bool, str | None]:
    """Detect whether Streamlit [auth] OIDC is configured and return (configured, provider_name)."""
    if secrets_obj is None:
        return False, None
    try:
        auth_sec = secrets_obj.get("auth") if "auth" in secrets_obj else None
        if not isinstance(auth_sec, Mapping):
            return False, None
        has_shared = bool(auth_sec.get("redirect_uri") and auth_sec.get("cookie_secret"))
        if not has_shared:
            return False, None
        if auth_sec.get("client_id") and auth_sec.get("client_secret") and auth_sec.get("server_metadata_url"):
            return True, None
        for key, val in auth_sec.items():
            if isinstance(val, Mapping) and val.get("client_id") and val.get("client_secret") and val.get("server_metadata_url"):
                return True, str(key)
    except Exception:
        pass
    return False, None


def _normalize_smtp_password(raw_password: str, smtp_host: str = "") -> str:
    """Strip quotes and remove group spaces from pasted 16-character Gmail App Passwords."""
    pwd = str(raw_password or "").strip()
    while len(pwd) >= 2 and pwd[0] == pwd[-1] and pwd[0] in ('"', "'"):
        pwd = pwd[1:-1].strip()
    compact = pwd.replace(" ", "")
    if len(compact) == 16 and ("gmail" in smtp_host.lower() or pwd.count(" ") == 3):
        return compact
    return pwd


def _extract_http_error_detail(resp: requests.Response) -> str:
    """Extract a concise provider error message from an HTTP response."""
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            for key in ("message", "error", "detail", "title"):
                val = payload.get(key)
                if isinstance(val, dict):
                    val = val.get("message") or val.get("error") or str(val)
                if val:
                    return str(val).strip()[:220]
    except Exception:
        pass
    return resp.text.strip()[:220] or f"HTTP {resp.status_code}"


def get_delivery_capabilities(
    secrets_obj: Mapping | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return configured delivery backend names for email, sms, and google OIDC."""
    demo_forced = _is_demo_forced(secrets_obj=secrets_obj, env=env)
    demo_allowed = _is_demo_mode_allowed(secrets_obj=secrets_obj, env=env)
    resend_key = read_secret_value("RESEND_API_KEY", secrets_obj=secrets_obj, env=env)
    smtp_host = read_secret_value("SMTP_HOST", secrets_obj=secrets_obj, env=env, clean=False) or "smtp.gmail.com"
    smtp_user = read_secret_value("SMTP_USER", secrets_obj=secrets_obj, env=env) or read_secret_value(
        "GMAIL_SENDER_EMAIL", secrets_obj=secrets_obj, env=env
    )
    smtp_pass = _normalize_smtp_password(
        read_secret_value("SMTP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False)
        or read_secret_value("GMAIL_APP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False),
        smtp_host=smtp_host,
    )
    if demo_forced:
        email_backend = "Demo Preview OTP"
    elif resend_key:
        email_backend = "Resend API"
    elif smtp_user and smtp_pass:
        email_backend = "Gmail / SMTP"
    elif demo_allowed:
        email_backend = "Demo Preview OTP"
    else:
        email_backend = "Not Configured"

    tw_sid = read_secret_value("TWILIO_ACCOUNT_SID", secrets_obj=secrets_obj, env=env)
    tw_tok = read_secret_value("TWILIO_AUTH_TOKEN", secrets_obj=secrets_obj, env=env)
    tw_from = read_secret_value("TWILIO_FROM_NUMBER", secrets_obj=secrets_obj, env=env)
    tw_msid = read_secret_value("TWILIO_MESSAGING_SERVICE_SID", secrets_obj=secrets_obj, env=env)
    fast2sms = read_secret_value("FAST2SMS_API_KEY", secrets_obj=secrets_obj, env=env)
    textbelt = read_secret_value("TEXTBELT_API_KEY", secrets_obj=secrets_obj, env=env)
    webhook = read_secret_value("SMS_WEBHOOK_URL", secrets_obj=secrets_obj, env=env)
    if demo_forced:
        sms_backend = "Demo Preview OTP"
    elif tw_sid and tw_tok and (tw_from or tw_msid):
        sms_backend = "Twilio SMS"
    elif fast2sms:
        sms_backend = "Fast2SMS"
    elif textbelt:
        sms_backend = "Textbelt SMS"
    elif webhook:
        sms_backend = "SMS Webhook"
    elif demo_allowed:
        sms_backend = "Demo Preview OTP"
    else:
        sms_backend = "Not Configured"

    oidc_ok, _ = is_oidc_configured(secrets_obj=secrets_obj)
    return {
        "email": email_backend,
        "sms": sms_backend,
        "oidc": "Google / OIDC Ready" if oidc_ok else "Not Configured",
    }


def _send_email_via_resend(to_email: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    api_key = read_secret_value("RESEND_API_KEY", secrets_obj=secrets_obj, env=env)
    from_email = (
        read_secret_value("OTP_FROM_EMAIL", secrets_obj=secrets_obj, env=env, clean=False)
        or "AI Research Agent <onboarding@resend.dev>"
    )
    resp = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "from": from_email,
            "to": [to_email],
            "subject": "Your AI Research Agent verification code",
            "text": (
                f"Your one-time verification code for AI Research Agent is: {code}\n\n"
                "This code expires in 5 minutes. If you did not request this login, please ignore this email."
            ),
            "html": (
                "<div style='font-family:sans-serif;max-width:480px;margin:auto'>"
                "<h2>AI Research Agent Verification Code</h2>"
                f"<p>Your one-time verification code is:</p>"
                f"<p style='font-size:28px;font-weight:700;letter-spacing:4px'>{code}</p>"
                "<p>This code expires in 5 minutes. If you did not request this sign-in, ignore this email.</p>"
                "</div>"
            ),
        },
        timeout=10,
    )
    if not resp.ok:
        raise RuntimeError(f"Resend rejected email delivery ({_extract_http_error_detail(resp)}).")


def _send_email_via_smtp(to_email: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    smtp_host = read_secret_value("SMTP_HOST", secrets_obj=secrets_obj, env=env, clean=False) or "smtp.gmail.com"
    port_raw = read_secret_value("SMTP_PORT", secrets_obj=secrets_obj, env=env, clean=False) or "587"
    smtp_port = int(port_raw)
    smtp_user = read_secret_value("SMTP_USER", secrets_obj=secrets_obj, env=env) or read_secret_value(
        "GMAIL_SENDER_EMAIL", secrets_obj=secrets_obj, env=env
    )
    smtp_pass = _normalize_smtp_password(
        read_secret_value("SMTP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False)
        or read_secret_value("GMAIL_APP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False),
        smtp_host=smtp_host,
    )
    from_email = read_secret_value("OTP_FROM_EMAIL", secrets_obj=secrets_obj, env=env, clean=False) or smtp_user

    msg = EmailMessage()
    msg["Subject"] = "Your AI Research Agent verification code"
    msg["From"] = from_email
    msg["To"] = to_email
    msg.set_content(
        f"Your one-time verification code for AI Research Agent is: {code}\n\n"
        "This code expires in 5 minutes. If you did not request this sign-in, ignore this email."
    )
    msg.add_alternative(
        "<div style='font-family:sans-serif;max-width:480px;margin:auto'>"
        "<h2>AI Research Agent Verification Code</h2>"
        "<p>Your one-time verification code is:</p>"
        f"<p style='font-size:28px;font-weight:700;letter-spacing:4px'>{code}</p>"
        "<p>This code expires in 5 minutes. If you did not request this sign-in, ignore this email.</p>"
        "</div>",
        subtype="html",
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=12) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=12) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise RuntimeError(
            "SMTP authentication failed. For Gmail, enable 2-Step Verification and use a 16-character App Password "
            f"in SMTP_PASSWORD ({exc.smtp_code})."
        ) from exc
    except smtplib.SMTPException as exc:
        raise RuntimeError(f"SMTP delivery failed: {exc}") from exc


def _send_sms_via_twilio(to_phone: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    sid = read_secret_value("TWILIO_ACCOUNT_SID", secrets_obj=secrets_obj, env=env)
    token = read_secret_value("TWILIO_AUTH_TOKEN", secrets_obj=secrets_obj, env=env)
    from_num = read_secret_value("TWILIO_FROM_NUMBER", secrets_obj=secrets_obj, env=env)
    msid = read_secret_value("TWILIO_MESSAGING_SERVICE_SID", secrets_obj=secrets_obj, env=env)
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    payload = {
        "To": to_phone,
        "Body": f"Your AI Research Agent OTP is {code}. It expires in 5 minutes.",
    }
    if msid:
        payload["MessagingServiceSid"] = msid
    else:
        payload["From"] = from_num
    resp = requests.post(url, auth=(sid, token), data=payload, timeout=10)
    if not resp.ok:
        raise RuntimeError(f"Twilio rejected SMS delivery ({_extract_http_error_detail(resp)}).")


def _send_sms_via_fast2sms(to_phone: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    api_key = read_secret_value("FAST2SMS_API_KEY", secrets_obj=secrets_obj, env=env)
    route = (read_secret_value("FAST2SMS_ROUTE", secrets_obj=secrets_obj, env=env) or "q").lower()
    digits = to_phone.lstrip("+")
    if not (digits.startswith("91") and len(digits) == 12):
        raise RuntimeError(
            "Fast2SMS supports Indian +91 10-digit numbers only. Use Twilio, Textbelt, or SMS_WEBHOOK_URL for international numbers."
        )
    local_num = digits[2:]
    body = (
        {"route": "otp", "variables_values": code, "numbers": local_num}
        if route == "otp"
        else {
            "route": "q",
            "message": f"Your AI Research Agent verification OTP is {code}. Valid for 5 minutes.",
            "language": "english",
            "flash": 0,
            "numbers": local_num,
        }
    )
    resp = requests.post(
        "https://www.fast2sms.com/dev/bulkV2",
        headers={"authorization": api_key, "Content-Type": "application/json"},
        json=body,
        timeout=10,
    )
    try:
        data = resp.json()
    except Exception:
        data = {}
    if not resp.ok or (isinstance(data, dict) and data.get("return") is False):
        detail = (
            str(data.get("message") or "").strip()
            if isinstance(data, dict) and data.get("message")
            else _extract_http_error_detail(resp)
        )
        raise RuntimeError(f"Fast2SMS rejected SMS delivery ({detail}).")


def _send_sms_via_textbelt(to_phone: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    api_key = read_secret_value("TEXTBELT_API_KEY", secrets_obj=secrets_obj, env=env)
    resp = requests.post(
        "https://textbelt.com/text",
        data={
            "phone": to_phone,
            "message": f"Your AI Research Agent OTP is {code}. Valid for 5 minutes.",
            "key": api_key,
        },
        timeout=10,
    )
    try:
        data = resp.json()
    except Exception:
        data = {}
    if not resp.ok or not (isinstance(data, dict) and data.get("success") is True):
        detail = str(data.get("error") or "") if isinstance(data, dict) else ""
        raise RuntimeError(f"Textbelt rejected SMS delivery ({detail or _extract_http_error_detail(resp)}).")


def _send_sms_via_webhook(to_phone: str, code: str, secrets_obj: Mapping | None, env: Mapping[str, str] | None) -> None:
    url = read_secret_value("SMS_WEBHOOK_URL", secrets_obj=secrets_obj, env=env, clean=False)
    token = read_secret_value("SMS_WEBHOOK_TOKEN", secrets_obj=secrets_obj, env=env)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.post(
        url,
        headers=headers,
        json={
            "to": to_phone,
            "otp": code,
            "message": f"Your AI Research Agent OTP is {code}. Valid for 5 minutes.",
        },
        timeout=10,
    )
    if not resp.ok:
        raise RuntimeError(f"SMS webhook failed ({_extract_http_error_detail(resp)}).")


def _deliver_email_otp(
    to_email: str,
    code: str,
    secrets_obj: Mapping | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, str | None]:
    """Send an OTP to email via Resend/SMTP, or return preview mode only when explicitly enabled."""
    if _is_demo_forced(secrets_obj=secrets_obj, env=env):
        return "preview", "Preview OTP mode enabled. Use the code shown below to sign in.", code

    resend_key = read_secret_value("RESEND_API_KEY", secrets_obj=secrets_obj, env=env)
    smtp_host = read_secret_value("SMTP_HOST", secrets_obj=secrets_obj, env=env, clean=False) or "smtp.gmail.com"
    smtp_user = read_secret_value("SMTP_USER", secrets_obj=secrets_obj, env=env) or read_secret_value(
        "GMAIL_SENDER_EMAIL", secrets_obj=secrets_obj, env=env
    )
    smtp_pass = _normalize_smtp_password(
        read_secret_value("SMTP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False)
        or read_secret_value("GMAIL_APP_PASSWORD", secrets_obj=secrets_obj, env=env, clean=False),
        smtp_host=smtp_host,
    )

    if resend_key:
        _send_email_via_resend(to_email, code, secrets_obj, env)
        return "email", f"Verification code sent to {mask_destination('email', to_email)} via Resend.", None

    if smtp_user and smtp_pass:
        _send_email_via_smtp(to_email, code, secrets_obj, env)
        return "email", f"Verification code sent to {mask_destination('email', to_email)} via Gmail/SMTP.", None

    if _is_demo_mode_allowed(secrets_obj=secrets_obj, env=env):
        return (
            "preview",
            "Demo preview OTP mode (no live email gateway configured). Use the code shown below to sign in.",
            code,
        )

    raise RuntimeError(
        "Live Email/Gmail OTP delivery is not configured. Add SMTP_USER + SMTP_PASSWORD (16-char Gmail App Password) "
        "or RESEND_API_KEY in Streamlit Secrets / .env."
    )


def _deliver_sms_otp(
    to_phone: str,
    code: str,
    secrets_obj: Mapping | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, str | None]:
    """Send an OTP via Twilio/Fast2SMS/Textbelt/Webhook, or return preview mode only when explicitly enabled."""
    if _is_demo_forced(secrets_obj=secrets_obj, env=env):
        return "preview", "Preview OTP mode enabled. Use the code shown below to sign in.", code

    tw_sid = read_secret_value("TWILIO_ACCOUNT_SID", secrets_obj=secrets_obj, env=env)
    tw_tok = read_secret_value("TWILIO_AUTH_TOKEN", secrets_obj=secrets_obj, env=env)
    tw_from = read_secret_value("TWILIO_FROM_NUMBER", secrets_obj=secrets_obj, env=env)
    tw_msid = read_secret_value("TWILIO_MESSAGING_SERVICE_SID", secrets_obj=secrets_obj, env=env)
    fast2sms = read_secret_value("FAST2SMS_API_KEY", secrets_obj=secrets_obj, env=env)
    textbelt = read_secret_value("TEXTBELT_API_KEY", secrets_obj=secrets_obj, env=env)
    webhook = read_secret_value("SMS_WEBHOOK_URL", secrets_obj=secrets_obj, env=env, clean=False)

    if tw_sid and tw_tok and (tw_from or tw_msid):
        _send_sms_via_twilio(to_phone, code, secrets_obj, env)
        return "sms", f"OTP SMS sent to {mask_destination('phone', to_phone)} via Twilio.", None

    if fast2sms:
        _send_sms_via_fast2sms(to_phone, code, secrets_obj, env)
        return "sms", f"OTP SMS sent to {mask_destination('phone', to_phone)} via Fast2SMS.", None

    if textbelt:
        _send_sms_via_textbelt(to_phone, code, secrets_obj, env)
        return "sms", f"OTP SMS sent to {mask_destination('phone', to_phone)} via Textbelt.", None

    if webhook:
        _send_sms_via_webhook(to_phone, code, secrets_obj, env)
        return "sms", f"OTP SMS sent to {mask_destination('phone', to_phone)}.", None

    if _is_demo_mode_allowed(secrets_obj=secrets_obj, env=env):
        return (
            "preview",
            "Demo preview OTP mode (no live SMS gateway configured). Use the code shown below to sign in.",
            code,
        )

    raise RuntimeError(
        "Live SMS OTP delivery is not configured. Add TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_FROM_NUMBER "
        "(or FAST2SMS_API_KEY / TEXTBELT_API_KEY / SMS_WEBHOOK_URL) in Streamlit Secrets / .env."
    )


def issue_otp(
    channel: str,
    destination: str,
    existing_challenge: OtpChallenge | None = None,
    now: float | None = None,
    secrets_obj: Mapping | None = None,
    env: Mapping[str, str] | None = None,
) -> OtpChallenge:
    """Create and deliver a new 6-digit OTP challenge with resend cooldown enforcement."""
    current_time = now if now is not None else time.time()
    if (
        existing_challenge is not None
        and existing_challenge.channel == channel
        and existing_challenge.destination == destination
    ):
        elapsed = current_time - existing_challenge.created_at
        if elapsed < OTP_RESEND_COOLDOWN_SECONDS and current_time < existing_challenge.expires_at:
            remaining = max(1, int(OTP_RESEND_COOLDOWN_SECONDS - elapsed))
            raise ValueError(f"Please wait {remaining}s before requesting a new OTP.")

    code = generate_otp_code(6)
    salt = secrets.token_hex(16)
    if channel == "email":
        mode, note, preview = _deliver_email_otp(destination, code, secrets_obj=secrets_obj, env=env)
    elif channel == "phone":
        mode, note, preview = _deliver_sms_otp(destination, code, secrets_obj=secrets_obj, env=env)
    else:
        raise ValueError(f"Unsupported OTP channel: {channel}")

    return OtpChallenge(
        channel=channel,
        destination=destination,
        code_hash=_hash_otp(salt, destination, code),
        salt=salt,
        expires_at=current_time + OTP_TTL_SECONDS,
        created_at=current_time,
        attempts=0,
        max_attempts=OTP_MAX_ATTEMPTS,
        delivery_mode=mode,
        delivery_note=note,
        preview_code=preview,
    )


def verify_otp(
    challenge: OtpChallenge | None,
    entered_code: str | None,
    now: float | None = None,
) -> tuple[bool, str]:
    """Verify a submitted OTP against the active challenge using constant-time comparison."""
    if challenge is None:
        return False, "No active OTP request found. Please send an OTP first."

    current_time = now if now is not None else time.time()
    if current_time > challenge.expires_at:
        return False, "This OTP has expired. Please request a new code."

    if challenge.attempts >= challenge.max_attempts:
        return False, "Too many incorrect attempts. Please request a new OTP."

    cleaned_code = re.sub(r"\D", "", str(entered_code or ""))
    if len(cleaned_code) != 6:
        return False, "Please enter the 6-digit OTP code."

    expected = challenge.code_hash
    provided = _hash_otp(challenge.salt, challenge.destination, cleaned_code)
    if hmac.compare_digest(expected, provided):
        return True, "Verification successful."

    challenge.attempts += 1
    remaining = max(0, challenge.max_attempts - challenge.attempts)
    if remaining == 0:
        return False, "Incorrect OTP. Maximum attempts reached; please request a new code."
    return False, f"Incorrect OTP. {remaining} attempt(s) remaining."
