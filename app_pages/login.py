import os
import time

import streamlit as st

import auth
import ui_helpers

secrets_obj = ui_helpers.get_secrets_obj()
capabilities = auth.get_delivery_capabilities(secrets_obj=secrets_obj, env=os.environ)
oidc_ready, oidc_provider = auth.is_oidc_configured(secrets_obj=secrets_obj)
guest_allowed = auth.is_guest_login_allowed(secrets_obj=secrets_obj, env=os.environ)

_, center_col, _ = st.columns([0.8, 1.6, 0.8])

with center_col:
    st.title("AI research agent", icon=":material/science:", text_alignment="center")
    st.caption(
        "Created by Kusumarani P | [GitHub](https://github.com/kusuma1827)",
        text_alignment="center",
    )

    with st.container(border=True):
        st.subheader("Sign in to your workspace", icon=":material/lock:")
        st.caption(
            "Authenticate with Gmail or email OTP, mobile number OTP, Google Sign-In, or guest access."
        )

        auth_tab = st.segmented_control(
            "Choose sign-in method",
            ["Gmail / Email OTP", "Mobile Number OTP", "Google & Guest"],
            default="Gmail / Email OTP",
            key="login_method_selector",
            width="stretch",
        )
        active_tab = auth_tab or "Gmail / Email OTP"

        challenge = st.session_state.get("otp_challenge")
        if challenge is not None and not isinstance(challenge, auth.OtpChallenge):
            if all(hasattr(challenge, a) for a in ("channel", "destination", "code_hash", "salt", "expires_at", "created_at")):
                challenge = auth.OtpChallenge(
                    channel=challenge.channel,
                    destination=challenge.destination,
                    code_hash=challenge.code_hash,
                    salt=challenge.salt,
                    expires_at=challenge.expires_at,
                    created_at=challenge.created_at,
                    attempts=getattr(challenge, "attempts", 0),
                    max_attempts=getattr(challenge, "max_attempts", auth.OTP_MAX_ATTEMPTS),
                    delivery_mode=getattr(challenge, "delivery_mode", "preview"),
                    delivery_note=getattr(challenge, "delivery_note", ""),
                    preview_code=getattr(challenge, "preview_code", None),
                )
                st.session_state["otp_challenge"] = challenge
            else:
                challenge = None

        if active_tab == "Gmail / Email OTP":
            st.badge(
                f"Delivery: {capabilities['email']}",
                icon=":material/mail:",
                color="blue" if capabilities["email"] != "Demo Preview OTP" else "orange",
            )

            email_challenge = challenge if (challenge and challenge.channel == "email") else None

            if email_challenge is None:
                with st.form("email_otp_request_form", border=False):
                    email_val = st.text_input(
                        "Gmail or email address",
                        type="email",
                        placeholder="you@gmail.com",
                        key="login_email_input",
                    )
                    name_val = st.text_input(
                        "Display name (optional)",
                        placeholder="Your name",
                        key="login_email_name",
                    )
                    send_clicked = st.form_submit_button(
                        "Send OTP to email",
                        type="primary",
                        icon=":material/mail:",
                        width="stretch",
                    )

                if send_clicked:
                    ok, normalized_email, err = auth.validate_email(email_val)
                    if not ok:
                        st.error(err)
                    else:
                        try:
                            issued = auth.issue_otp(
                                channel="email",
                                destination=normalized_email,
                                existing_challenge=challenge,
                                secrets_obj=secrets_obj,
                                env=os.environ,
                            )
                            st.session_state["otp_challenge"] = issued
                            st.session_state["pending_display_name"] = name_val.strip()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not send email OTP: {exc}")
            else:
                masked = auth.mask_destination("email", email_challenge.destination)
                mins_left = max(1, int((email_challenge.expires_at - time.time() + 59) // 60))
                if email_challenge.delivery_mode == "preview" and email_challenge.preview_code:
                    st.info(
                        f"{email_challenge.delivery_note} Code for **{masked}** (valid ~{mins_left} min):",
                        icon=":material/info:",
                        title="Preview OTP mode",
                    )
                    st.code(email_challenge.preview_code, language=None)
                else:
                    st.success(
                        f"{email_challenge.delivery_note} Valid for ~{mins_left} min.",
                        icon=":material/check_circle:",
                    )

                with st.form("email_otp_verify_form", border=False):
                    otp_input = st.text_input(
                        "6-digit verification code",
                        max_chars=6,
                        placeholder="Enter 6-digit OTP",
                        key="login_email_otp_code",
                    )
                    verify_clicked = st.form_submit_button(
                        "Verify & sign in",
                        type="primary",
                        icon=":material/verified:",
                        width="stretch",
                    )

                if verify_clicked:
                    ok, msg = auth.verify_otp(email_challenge, otp_input)
                    if ok:
                        pending_name = str(st.session_state.get("pending_display_name") or "").strip()
                        default_name = email_challenge.destination.split("@")[0]
                        st.session_state["auth_user"] = auth.AuthUser(
                            identifier=email_challenge.destination,
                            display_name=pending_name or default_name,
                            method="email_otp",
                            email=email_challenge.destination,
                        )
                        st.session_state.pop("otp_challenge", None)
                        st.session_state.pop("pending_display_name", None)
                        st.session_state.pop("research_history_loaded_for", None)
                        st.session_state.pop("chat_threads", None)
                        st.session_state.pop("active_thread_id", None)
                        st.session_state["_redirect_to_workspace"] = True
                        st.rerun()
                    else:
                        st.error(msg)

                with st.container(horizontal=True, horizontal_alignment="distribute"):
                    if st.button(
                        "Resend OTP",
                        icon=":material/refresh:",
                        key="email_resend_otp_btn",
                    ):
                        try:
                            reissued = auth.issue_otp(
                                channel="email",
                                destination=email_challenge.destination,
                                existing_challenge=email_challenge,
                                secrets_obj=secrets_obj,
                                env=os.environ,
                            )
                            st.session_state["otp_challenge"] = reissued
                            st.rerun()
                        except Exception as exc:
                            st.warning(str(exc))

                    if st.button(
                        "Change email",
                        icon=":material/edit:",
                        key="email_change_btn",
                    ):
                        st.session_state.pop("otp_challenge", None)
                        st.rerun()

        elif active_tab == "Mobile Number OTP":
            st.badge(
                f"SMS delivery: {capabilities['sms']}",
                icon=":material/sms:",
                color="blue" if capabilities["sms"] != "Demo Preview OTP" else "orange",
            )

            phone_challenge = challenge if (challenge and challenge.channel == "phone") else None

            if phone_challenge is None:
                with st.form("phone_otp_request_form", border=False):
                    cc_col, num_col = st.columns([1.2, 1.8])
                    selected_country = cc_col.selectbox(
                        "Country code",
                        list(auth.COUNTRY_CODES.keys()),
                        key="login_phone_country",
                    )
                    phone_val = num_col.text_input(
                        "Mobile number",
                        placeholder="9876543210 (or +country...)",
                        key="login_phone_number",
                    )
                    phone_name_val = st.text_input(
                        "Display name (optional)",
                        placeholder="Your name",
                        key="login_phone_name",
                    )
                    send_sms_clicked = st.form_submit_button(
                        "Send OTP via SMS",
                        type="primary",
                        icon=":material/sms:",
                        width="stretch",
                    )

                if send_sms_clicked:
                    cc_prefix = auth.COUNTRY_CODES[selected_country]
                    ok, normalized_phone, err = auth.validate_phone(phone_val, country_code=cc_prefix)
                    if not ok:
                        st.error(err)
                    else:
                        try:
                            issued = auth.issue_otp(
                                channel="phone",
                                destination=normalized_phone,
                                existing_challenge=challenge,
                                secrets_obj=secrets_obj,
                                env=os.environ,
                            )
                            st.session_state["otp_challenge"] = issued
                            st.session_state["pending_display_name"] = phone_name_val.strip()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not send SMS OTP: {exc}")
            else:
                masked_phone = auth.mask_destination("phone", phone_challenge.destination)
                mins_left = max(1, int((phone_challenge.expires_at - time.time() + 59) // 60))
                if phone_challenge.delivery_mode == "preview" and phone_challenge.preview_code:
                    st.info(
                        f"{phone_challenge.delivery_note} Code for **{masked_phone}** (valid ~{mins_left} min):",
                        icon=":material/info:",
                        title="Preview OTP mode",
                    )
                    st.code(phone_challenge.preview_code, language=None)
                else:
                    st.success(
                        f"{phone_challenge.delivery_note} Valid for ~{mins_left} min.",
                        icon=":material/check_circle:",
                    )

                with st.form("phone_otp_verify_form", border=False):
                    phone_otp_input = st.text_input(
                        "6-digit SMS code",
                        max_chars=6,
                        placeholder="Enter 6-digit OTP",
                        key="login_phone_otp_code",
                    )
                    verify_sms_clicked = st.form_submit_button(
                        "Verify & sign in",
                        type="primary",
                        icon=":material/verified:",
                        width="stretch",
                    )

                if verify_sms_clicked:
                    ok, msg = auth.verify_otp(phone_challenge, phone_otp_input)
                    if ok:
                        pending_name = str(st.session_state.get("pending_display_name") or "").strip()
                        st.session_state["auth_user"] = auth.AuthUser(
                            identifier=phone_challenge.destination,
                            display_name=pending_name or auth.mask_destination("phone", phone_challenge.destination),
                            method="phone_otp",
                            phone=phone_challenge.destination,
                        )
                        st.session_state.pop("otp_challenge", None)
                        st.session_state.pop("pending_display_name", None)
                        st.session_state.pop("research_history_loaded_for", None)
                        st.session_state.pop("chat_threads", None)
                        st.session_state.pop("active_thread_id", None)
                        st.session_state["_redirect_to_workspace"] = True
                        st.rerun()
                    else:
                        st.error(msg)

                with st.container(horizontal=True, horizontal_alignment="distribute"):
                    if st.button(
                        "Resend OTP",
                        icon=":material/refresh:",
                        key="phone_resend_otp_btn",
                    ):
                        try:
                            reissued = auth.issue_otp(
                                channel="phone",
                                destination=phone_challenge.destination,
                                existing_challenge=phone_challenge,
                                secrets_obj=secrets_obj,
                                env=os.environ,
                            )
                            st.session_state["otp_challenge"] = reissued
                            st.rerun()
                        except Exception as exc:
                            st.warning(str(exc))

                    if st.button(
                        "Change number",
                        icon=":material/edit:",
                        key="phone_change_btn",
                    ):
                        st.session_state.pop("otp_challenge", None)
                        st.rerun()

        else:
            with st.container(border=True):
                st.markdown("**Google Sign-In (OIDC)**")
                if oidc_ready:
                    st.caption("Signed Google identity via Streamlit OIDC.")
                    if st.button(
                        "Continue with Google",
                        type="primary",
                        icon=":material/login:",
                        key="google_oidc_login_btn",
                        width="stretch",
                    ):
                        if oidc_provider:
                            st.login(oidc_provider)
                        else:
                            st.login()
                else:
                    st.info(
                        "Configure `[auth]` in Streamlit Secrets or `.streamlit/secrets.toml` to enable one-click Google OIDC login.",
                        icon=":material/info:",
                        title="Google OIDC not configured yet",
                    )
                    with st.expander("View Google OIDC secrets template", icon=":material/key:"):
                        st.code(
                            '[auth]\n'
                            'redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"\n'
                            'cookie_secret = "<random-32-byte-secret>"\n'
                            'client_id = "<google-oauth-client-id>"\n'
                            'client_secret = "<google-oauth-client-secret>"\n'
                            'server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"',
                            language="toml",
                        )

            if guest_allowed:
                with st.container(border=True):
                    st.markdown("**Quick guest access**")
                    st.caption("Explore the multi-agent research workspace immediately without an OTP.")
                    guest_name = st.text_input(
                        "Guest display name (optional)",
                        placeholder="Guest researcher",
                        key="login_guest_name",
                    )
                    if st.button(
                        "Continue as guest",
                        icon=":material/person:",
                        key="login_guest_btn",
                        width="stretch",
                    ):
                        st.session_state["auth_user"] = auth.create_guest_user(guest_name)
                        st.session_state.pop("otp_challenge", None)
                        st.session_state.pop("research_history_loaded_for", None)
                        st.session_state.pop("chat_threads", None)
                        st.session_state.pop("active_thread_id", None)
                        st.session_state["_redirect_to_workspace"] = True
                        st.rerun()
