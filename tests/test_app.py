import os
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

from langchain.messages import AIMessage, ToolMessage
import pytest
from streamlit.testing.v1 import AppTest
from tavily.errors import InvalidAPIKeyError, MissingAPIKeyError, UsageLimitExceededError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agents
import auth
import run_pipeline
import tools


def test_clean_api_key_normalizes_and_rejects_placeholders():
    assert tools.clean_api_key(None) == ""
    assert tools.clean_api_key("  '\"tvly-abc123\"'  ") == "tvly-abc123"
    assert tools.clean_api_key("Bearer tvly-abc123") == "tvly-abc123"
    assert tools.clean_api_key("Configured") == ""
    assert tools.clean_api_key("your_tavily_api_key") == ""
    assert tools.clean_api_key("Enter TAVILY_API_KEY") == ""


def test_is_llm_unavailable_error_excludes_tavily_errors():
    assert not run_pipeline._is_llm_unavailable_error(
        InvalidAPIKeyError("Unauthorized: missing or invalid API key.")
    )
    assert not run_pipeline._is_llm_unavailable_error(MissingAPIKeyError())
    assert not run_pipeline._is_llm_unavailable_error(UsageLimitExceededError("quota exceeded"))
    assert not run_pipeline._is_llm_unavailable_error(ValueError("TAVILY_API_KEY is not set."))

    assert run_pipeline._is_llm_unavailable_error(ValueError("MISTRAL_API_KEY is not set."))
    assert run_pipeline._is_llm_unavailable_error(
        RuntimeError("Error response 402: billing_no_api_budget_configured")
    )
    assert run_pipeline._is_llm_unavailable_error(RuntimeError("Error response 401 Unauthorized"))


def test_email_and_phone_validation_and_masking():
    ok, email, err = auth.validate_email("  Kusuma.P@Gmail.com ")
    assert ok and email == "kusuma.p@gmail.com" and err == ""
    assert auth.mask_destination("email", email) == "ku*****p@gmail.com"

    ok_bad, _, msg_bad = auth.validate_email("not-an-email")
    assert not ok_bad and "valid email" in msg_bad.lower()

    ok_in, phone_in, err_in = auth.validate_phone("98765 43210", country_code="+91")
    assert ok_in and phone_in == "+919876543210" and err_in == ""
    assert auth.mask_destination("phone", phone_in) == "+91****3210"

    ok_us, phone_us, _ = auth.validate_phone("(415) 555-0199", country_code="+1")
    assert ok_us and phone_us == "+14155550199"

    ok_short, _, _ = auth.validate_phone("12345", country_code="+91")
    assert not ok_short


def test_otp_issue_verify_cooldown_attempts_and_expiry():
    challenge = auth.issue_otp("email", "user@gmail.com", now=1000.0, env={})
    assert challenge.delivery_mode == "preview"
    assert challenge.preview_code is not None and len(challenge.preview_code) == 6
    assert challenge.preview_code not in challenge.code_hash

    with pytest.raises(ValueError, match="wait"):
        auth.issue_otp(
            "email",
            "user@gmail.com",
            existing_challenge=challenge,
            now=1005.0,
            env={},
        )

    ok_bad, msg_bad = auth.verify_otp(challenge, "000000" if challenge.preview_code != "000000" else "111111", now=1010.0)
    assert not ok_bad and "attempt(s) remaining" in msg_bad

    ok_exp, msg_exp = auth.verify_otp(challenge, challenge.preview_code, now=1500.0)
    assert not ok_exp and "expired" in msg_exp.lower()

    ok_good, _ = auth.verify_otp(challenge, challenge.preview_code, now=1020.0)
    assert ok_good


def test_otp_live_delivery_backends_hide_preview_code():
    with patch("auth._send_email_via_smtp") as mock_smtp:
        ch = auth.issue_otp(
            "email",
            "user@gmail.com",
            env={"SMTP_USER": "sender@gmail.com", "SMTP_PASSWORD": "app-password"},
        )
    assert mock_smtp.called
    assert ch.delivery_mode == "email"
    assert ch.preview_code is None

    with patch("auth._send_sms_via_twilio") as mock_twilio:
        sms_ch = auth.issue_otp(
            "phone",
            "+919876543210",
            env={
                "TWILIO_ACCOUNT_SID": "AC123",
                "TWILIO_AUTH_TOKEN": "tok123",
                "TWILIO_FROM_NUMBER": "+15005550006",
            },
        )
    assert mock_twilio.called
    assert sms_ch.delivery_mode == "sms"
    assert sms_ch.preview_code is None

    with pytest.raises(RuntimeError, match="not configured"):
        auth.issue_otp("email", "user@gmail.com", env={"OTP_DEMO_MODE": "false"})


def test_oidc_detection_helper():
    assert auth.is_oidc_configured(None) == (False, None)
    assert auth.is_oidc_configured({"auth": {"redirect_uri": "http://localhost:8501/oauth2callback"}}) == (False, None)
    assert auth.is_oidc_configured(
        {
            "auth": {
                "redirect_uri": "http://localhost:8501/oauth2callback",
                "cookie_secret": "secret",
                "google": {
                    "client_id": "cid",
                    "client_secret": "csec",
                    "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
                },
            }
        }
    ) == (True, "google")


def test_search_web_with_fallback_uses_keyless_when_tavily_key_rejected(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-bad-env-key")
    calls = []

    def fake_tavily_client(query, max_results, api_key):
        calls.append(api_key)
        if api_key:
            raise InvalidAPIKeyError("Unauthorized: missing or invalid API key.")
        return [{"title": "TCP RFC 9293", "url": "https://example.com/tcp", "content": "TCP details"}]

    with patch("tools._search_tavily_client", side_effect=fake_tavily_client):
        results, warning = tools.search_web_with_fallback("TCP", max_results=3, api_key='"tvly-bad"')

    assert calls == ["tvly-bad", ""]
    assert len(results) == 1
    assert warning is not None
    assert "TAVILY_API_KEY" in warning
    assert "Unauthorized: missing or invalid API key." in warning


def test_search_web_with_fallback_uses_duckduckgo_or_wikipedia_when_keyless_fails():
    with (
        patch("tools._search_tavily_client", side_effect=InvalidAPIKeyError("Unauthorized: missing or invalid API key.")),
        patch("tools._search_duckduckgo_html", side_effect=RuntimeError("blocked")),
        patch(
            "tools._search_wikipedia",
            return_value=[
                {
                    "title": "Transmission Control Protocol",
                    "url": "https://en.wikipedia.org/wiki/Transmission_Control_Protocol",
                    "content": "TCP summary",
                }
            ],
        ),
    ):
        results, warning = tools.search_web_with_fallback("TCP", max_results=3, api_key="tvly-bad")

    assert results[0]["title"] == "Transmission Control Protocol"
    assert warning is not None
    assert "TAVILY_API_KEY" in warning


def test_pipeline_recovers_when_both_llm_and_tavily_key_fail():
    mock_agent = MagicMock()
    mock_agent.invoke.side_effect = RuntimeError("401 Unauthorized from Mistral")
    mock_scrape = MagicMock()
    mock_scrape.invoke.return_value = "TCP provides reliable, ordered delivery."
    stages = []

    with (
        patch("run_pipeline.build_web_search", return_value=mock_agent),
        patch("tools._search_tavily_client", side_effect=InvalidAPIKeyError("Unauthorized: missing or invalid API key.")),
        patch(
            "tools._search_duckduckgo_html",
            return_value=[{"title": "TCP Overview", "url": "https://example.com/tcp", "content": "TCP is reliable."}],
        ),
        patch("run_pipeline.web_scrape", mock_scrape),
    ):
        result = run_pipeline.run_research_pipeline(
            "TCP IN COMPUTER NETWORK",
            provider="mistral",
            llm_api_key="bad-mistral",
            tavily_api_key="bad-tavily",
            depth="Deep Dive",
            progress_callback=lambda stage, msg: stages.append(stage),
        )

    assert "TCP Overview" in result["search_results"]
    assert "TCP provides reliable" in result["scraped_content"]
    assert "TCP IN COMPUTER NETWORK" in result["report"]
    assert result["critic_score"] == "7/10"
    assert result["source_count"] == 1
    assert "search_warning" in result
    assert "llm_warning" in result
    assert "done" in stages


def test_pipeline_raises_tavily_error_when_all_search_backends_fail():
    mock_agent = MagicMock()
    mock_agent.invoke.side_effect = lambda payload: tools.search_web_with_fallback(
        "TCP",
        api_key="bad-tavily",
    )

    with (
        patch("run_pipeline.build_web_search", return_value=mock_agent),
        patch("tools._search_tavily_client", side_effect=InvalidAPIKeyError("Unauthorized: missing or invalid API key.")),
        patch("tools._search_duckduckgo_html", side_effect=RuntimeError("offline")),
        patch("tools._search_wikipedia", side_effect=RuntimeError("offline")),
    ):
        with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
            run_pipeline.run_research_pipeline(
                "TCP",
                provider="mistral",
                llm_api_key="mistral-key",
                tavily_api_key="bad-tavily",
            )


def test_pipeline_llm_success_with_bound_search_fallback():
    def fake_build_search(
        provider=None,
        llm_api_key=None,
        tavily_api_key=None,
        warnings_out=None,
        results_out=None,
        backend_out=None,
        max_results=5,
    ):
        assert provider == "groq"
        assert llm_api_key == "gsk_test"
        assert tavily_api_key == "tvly-bad"
        if warnings_out is not None:
            warnings_out.append("Configured TAVILY_API_KEY was rejected.")
        if results_out is not None:
            results_out.append({"title": "TCP", "url": "https://example.com", "content": "Reliable"})
        if backend_out is not None:
            backend_out.append("DuckDuckGo")
        agent = MagicMock()
        agent.invoke.return_value = {
            "messages": [
                ToolMessage(content="TITLE: TCP\nURL: https://example.com\nSNIPPET: Reliable", tool_call_id="1"),
                AIMessage(content="Done"),
            ]
        }
        return agent

    mock_scrape_agent = MagicMock()
    mock_scrape_agent.invoke.return_value = {"messages": [AIMessage(content="Scraped TCP content")]}

    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = ["Final TCP Report", "Score: 9/10\nStrong work."]

    with (
        patch("run_pipeline.build_web_search", side_effect=fake_build_search),
        patch("run_pipeline.build_web_scrape", return_value=mock_scrape_agent),
        patch("run_pipeline.get_writer_chain", return_value=mock_chain),
        patch("run_pipeline.get_critic_chain", return_value=mock_chain),
    ):
        result = run_pipeline.run_research_pipeline(
            "TCP",
            provider="groq",
            llm_api_key="gsk_test",
            tavily_api_key="tvly-bad",
        )

    assert result["report"] == "Final TCP Report"
    assert result["critic_score"] == "9/10"
    assert result["search_backend"] == "DuckDuckGo"
    assert result["search_warning"] == "Configured TAVILY_API_KEY was rejected."


def test_extract_message_text_handles_block_lists():
    content = [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]
    assert run_pipeline._extract_message_text(content) == "Part 1\nPart 2"


def test_web_scrape_uses_wikipedia_summary_when_html_blocked():
    html_resp = MagicMock()
    html_resp.raise_for_status.side_effect = RuntimeError("403 Forbidden")
    wiki_resp = MagicMock()
    wiki_resp.raise_for_status.return_value = None
    wiki_resp.json.return_value = {"extract": "Transmission Control Protocol is a core transport protocol."}

    with patch("tools.requests.get", side_effect=[html_resp, wiki_resp]):
        text = tools.web_scrape.invoke("https://en.wikipedia.org/wiki/Transmission_Control_Protocol")

    assert "Transmission Control Protocol" in text


def test_summarize_llm_error_removes_raw_json_and_explains_402():
    summary = run_pipeline._summarize_llm_error(
        RuntimeError(
            'Error response 402 while fetching https://api.mistral.ai/v1/chat/completions: '
            '{"object":"error","message":"You need a subscription to access this API.",'
            '"type":"billing_no_api_budget_configured","code":"2314"}'
        ),
        provider="mistral",
    )
    assert "Mistral AI API requires an active billing plan or credits (HTTP 402)." == summary
    assert "billing_no_api_budget_configured" not in summary


def test_clean_excerpt_sentences_avoids_midword_cutoff():
    text = "TCP ensures reliable delivery across IP networks. It uses three-way handshakes for connection setup and sequence numbers."
    trimmed = run_pipeline._clean_excerpt_sentences(text, max_chars=70)
    assert trimmed == "TCP ensures reliable delivery across IP networks."


def test_pick_mistral_model_selects_active_chat_model():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [
            {"id": "mistral-embed"},
            {"id": "mistral-small-2506"},
            {"id": "mistral-small-latest"},
        ]
    }
    with patch("agents.httpx.get", return_value=mock_resp):
        assert agents._pick_mistral_model("valid-key") == "mistral-small-latest"


def test_pipeline_fails_over_from_mistral_402_to_configured_groq():
    calls = []

    def fake_llm_pipeline(
        topic,
        provider=None,
        llm_api_key=None,
        tavily_api_key=None,
        depth="Standard",
        max_sources=5,
        progress_callback=None,
    ):
        calls.append((provider, llm_api_key))
        if provider == "mistral":
            raise RuntimeError("Error response 402 billing_no_api_budget_configured")
        return {
            "search_results": "Groq search results",
            "scraped_content": "Groq scraped content",
            "report": "AI synthesized report via Groq",
            "feedback": "Score: 9/10",
        }

    with patch("run_pipeline._run_llm_pipeline", side_effect=fake_llm_pipeline):
        result = run_pipeline.run_research_pipeline(
            "computer network",
            provider="mistral",
            llm_api_key="mistral-key",
            tavily_api_key="tavily-key",
            fallback_llm_keys={"mistral": "mistral-key", "groq": "gsk_valid"},
        )

    assert calls == [("mistral", "mistral-key"), ("groq", "gsk_valid")]
    assert result["report"] == "AI synthesized report via Groq"
    assert "Automatically switched to Groq" in result["llm_warning"]


def test_app_email_and_phone_otp_login_flows(monkeypatch):
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("FAST2SMS_API_KEY", raising=False)
    monkeypatch.delenv("SMS_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("OTP_DEMO_MODE", "true")

    # 1. Email OTP sign-in flow
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at.exception
    assert any("Sign in to your workspace" in s.value for s in at.subheader)
    assert not at.sidebar.button  # Workspace sidebar hidden before login

    at.text_input(key="login_email_input").set_value("kusuma@gmail.com")
    at.text_input(key="login_email_name").set_value("Kusuma")
    at.form_submit_button[0].click().run()
    assert not at.exception
    preview_code = at.code[0].value.strip()
    assert len(preview_code) == 6

    at.text_input(key="login_email_otp_code").set_value(preview_code)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_user"].identifier == "kusuma@gmail.com"
    assert at.session_state["auth_user"].display_name == "Kusuma"
    assert at.button(key="generate_report_btn")

    # Sign out returns to login page
    at.sidebar.button(key="sidebar_sign_out_btn").click().run()
    assert not at.exception
    assert any("Sign in to your workspace" in s.value for s in at.subheader)

    # 2. Phone OTP sign-in flow
    at.segmented_control(key="login_method_selector").set_value("Mobile Number OTP").run()
    at.text_input(key="login_phone_number").set_value("9876543210")
    at.form_submit_button[0].click().run()
    assert not at.exception
    sms_code = at.code[0].value.strip()
    assert len(sms_code) == 6

    at.text_input(key="login_phone_otp_code").set_value(sms_code)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_user"].identifier == "+919876543210"
    assert at.session_state["auth_user"].method == "phone_otp"


def test_app_workspace_history_account_and_key_isolation(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-key")

    captured = {}

    def fake_pipeline(
        topic,
        provider=None,
        llm_api_key=None,
        tavily_api_key=None,
        fallback_llm_keys=None,
        depth="Standard",
        max_sources=5,
        progress_callback=None,
    ):
        captured["topic"] = topic
        captured["provider"] = provider
        captured["llm_api_key"] = llm_api_key
        captured["tavily_api_key"] = tavily_api_key
        captured["fallback_llm_keys"] = fallback_llm_keys
        captured["depth"] = depth
        captured["max_sources"] = max_sources
        if progress_callback:
            progress_callback("search", "Searching...")
            progress_callback("done", "Done")
        return {
            "topic": topic,
            "search_results": "TITLE: TCP\nURL: https://example.com/tcp\nSNIPPET: Reliable",
            "scraped_content": "Scraped body",
            "report": "## Introduction\nReport body",
            "feedback": "Score: 8/10",
            "sources": [{"title": "TCP", "url": "https://example.com/tcp", "content": "Reliable"}],
            "source_count": 1,
            "scraped_count": 1,
            "critic_score": "8/10",
            "provider_used": "Mistral AI",
            "search_backend": "Tavily Search",
            "duration_seconds": 1.2,
            "search_warning": "Fallback search used.",
            "llm_warning": "Fallback LLM mode used.",
        }

    with (
        patch("run_pipeline.run_research_pipeline", side_effect=fake_pipeline),
        patch("tools.validate_tavily_key", return_value=(False, "Tavily rejected the key (HTTP 401).")),
        patch("agents.validate_llm_key", return_value=(True, "Mistral AI API key is valid.")),
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
        at.segmented_control(key="login_method_selector").set_value("Google & Guest").run()
        at.text_input(key="login_guest_name").set_value("Kusuma")
        at.button(key="login_guest_btn").click().run()
        assert not at.exception

        # Empty topic triggers warning without running pipeline
        at.button(key="generate_report_btn").click().run()
        assert any("Please enter a research topic" in w.value for w in at.warning)

        # Override keys in sidebar and verify os.environ is not mutated
        at.sidebar.text_input(key="llm_key_mistral").set_value(' "mistral-override" ')
        at.sidebar.text_input(key="tavily_api_key_input").set_value("tvly-override")
        at.sidebar.button(key="test_api_keys_btn").click().run()
        assert any("Tavily rejected the key" in e.value for e in at.sidebar.error)
        assert any("Mistral AI API key is valid." in s.value for s in at.sidebar.success)

        at.text_input(key="research_topic").set_value("TCP IN COMPUTER NETWORK")
        at.segmented_control(key="research_depth").set_value("Deep Dive")
        at.number_input(key="research_max_sources").set_value(6)
        at.button(key="generate_report_btn").click().run()

        assert not at.exception
        assert captured["topic"] == "TCP IN COMPUTER NETWORK"
        assert captured["provider"] == "mistral"
        assert captured["llm_api_key"] == "mistral-override"
        assert captured["tavily_api_key"] == "tvly-override"
        assert captured["depth"] == "Deep Dive"
        assert captured["max_sources"] == 6
        assert os.environ["TAVILY_API_KEY"] == "tvly-env-key"
        assert os.environ["MISTRAL_API_KEY"] == "mistral-env-key"
        assert any("Fallback search used." in w.value for w in at.warning)
        assert any("Fallback LLM mode used." in i.value for i in at.info)
        assert any("Report body" in m.value for m in at.markdown)

        # Switch to History and Account pages
        at.switch_page("app_pages/history.py").run()
        assert not at.exception
        assert len(at.dataframe) == 1

        at.switch_page("app_pages/account.py").run()
        assert not at.exception
        assert len(at.table) == 2
