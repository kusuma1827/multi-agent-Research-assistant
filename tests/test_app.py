import os
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest
from tavily.errors import InvalidAPIKeyError, MissingAPIKeyError, UsageLimitExceededError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agents
import auth
import memory_store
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
    assert run_pipeline._is_llm_unavailable_error(RuntimeError("400 tool_use_failed"))
    assert run_pipeline._is_llm_unavailable_error(RuntimeError("503 Service Unavailable"))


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
    # Preview OTP works by default when no live provider is configured, and is blocked when OTP_DEMO_MODE="false"
    strict_env = {"OTP_DEMO_MODE": "false"}
    with pytest.raises(RuntimeError, match="not configured"):
        auth.issue_otp("email", "user@gmail.com", now=1000.0, env=strict_env)
    with pytest.raises(RuntimeError, match="not configured"):
        auth.issue_otp("phone", "+919876543210", now=1000.0, env=strict_env)

    demo_env = {}
    challenge = auth.issue_otp("email", "user@gmail.com", now=1000.0, env=demo_env)
    assert challenge.delivery_mode == "preview"
    assert challenge.preview_code is not None and len(challenge.preview_code) == 6
    assert challenge.preview_code not in challenge.code_hash

    with pytest.raises(ValueError, match="wait"):
        auth.issue_otp(
            "email",
            "user@gmail.com",
            existing_challenge=challenge,
            now=1005.0,
            env=demo_env,
        )

    wrong = "000000" if challenge.preview_code != "000000" else "111111"
    ok_bad, msg_bad = auth.verify_otp(challenge, wrong, now=1010.0)
    assert not ok_bad and "attempt(s) remaining" in msg_bad

    ok_exp, msg_exp = auth.verify_otp(challenge, challenge.preview_code, now=1500.0)
    assert not ok_exp and "expired" in msg_exp.lower()

    ok_good, _ = auth.verify_otp(challenge, challenge.preview_code, now=1020.0)
    assert ok_good


def test_otp_live_delivery_backends_hide_preview_code():
    assert auth._normalize_smtp_password("abcd efgh ijkl mnop", "smtp.gmail.com") == "abcdefghijklmnop"

    with patch("auth._send_email_via_smtp") as mock_smtp:
        ch = auth.issue_otp(
            "email",
            "user@gmail.com",
            env={"SMTP_USER": "sender@gmail.com", "SMTP_PASSWORD": "abcd efgh ijkl mnop"},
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
                "TWILIO_MESSAGING_SERVICE_SID": "MG123",
            },
        )
    assert mock_twilio.called
    assert sms_ch.delivery_mode == "sms"
    assert sms_ch.preview_code is None

    # Fast2SMS rejects JSON return=false even on HTTP 200 and non-+91 numbers
    bad_fast2sms = MagicMock(ok=True, status_code=200)
    bad_fast2sms.json.return_value = {"return": False, "message": "Invalid authentication key"}
    with patch("auth.requests.post", return_value=bad_fast2sms):
        with pytest.raises(RuntimeError, match="Invalid authentication key"):
            auth.issue_otp("phone", "+919876543210", env={"FAST2SMS_API_KEY": "bad-f2s"})

    with pytest.raises(RuntimeError, match="Indian \\+91"):
        auth.issue_otp("phone", "+14155550199", env={"FAST2SMS_API_KEY": "f2s-key"})

    # Textbelt single-key SMS gateway sends when configured
    ok_tb = MagicMock(ok=True, status_code=200)
    ok_tb.json.return_value = {"success": True, "textId": "12345"}
    with patch("auth.requests.post", return_value=ok_tb) as mock_tb:
        tb_ch = auth.issue_otp("phone", "+14155550199", env={"TEXTBELT_API_KEY": "tb-key"})
    assert mock_tb.called
    assert tb_ch.delivery_mode == "sms" and tb_ch.preview_code is None

    caps = auth.get_delivery_capabilities(env={})
    assert caps["email"] == "Demo Preview OTP" and caps["sms"] == "Demo Preview OTP"
    strict_caps = auth.get_delivery_capabilities(env={"OTP_DEMO_MODE": "false"})
    assert strict_caps["email"] == "Not Configured" and strict_caps["sms"] == "Not Configured"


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


def test_mcp_manifest_and_arxiv_parser():
    manifest = tools.get_mcp_tool_manifest()
    names = [item["name"] for item in manifest]
    assert names == ["web_search", "arxiv_search", "wikipedia_search", "web_scrape"]
    for item in manifest:
        assert "properties" in item["inputSchema"]
        assert item["annotations"]["readOnlyHint"] is True

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <published>2024-01-01T00:00:00Z</published>
        <title>Multi-Agent TCP Congestion Analysis</title>
        <summary>Evaluates congestion windows across multi-agent networks.</summary>
      </entry>
    </feed>"""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.text = atom_xml
    with patch("tools.requests.get", return_value=mock_resp):
        papers = tools.search_arxiv_raw("TCP congestion", max_results=2)
    assert len(papers) == 1
    assert papers[0]["source_type"] == "arXiv"
    assert "2024" in papers[0]["title"]


def test_sqlite_memory_store_save_list_related_delete(tmp_path):
    db_file = tmp_path / "memory.db"
    memory_store.init_db(db_file)

    rid = memory_store.save_report(
        {
            "topic": "TCP congestion control",
            "domain": "Technical / Academic",
            "depth": "Standard",
            "provider_used": "Groq",
            "search_backend": "Tavily Search",
            "critic_score": "8.5/10",
            "rubric": {"Accuracy & Grounding": 9.0, "Depth & Coverage": 8.0},
            "source_count": 4,
            "scraped_count": 3,
            "duration_seconds": 2.4,
            "report": "## Introduction\nTCP report",
            "feedback": "Score: 8.5/10",
            "sources": [{"title": "RFC", "url": "https://example.com", "content": "Details"}],
            "execution_trace": [{"step": 1, "agent": "Router Agent", "latency_ms": 10.0}],
            "sub_queries": ["TCP congestion control"],
        },
        user_id="kusuma@gmail.com",
        db_path=db_file,
    )
    rows = memory_store.list_reports(user_id="kusuma@gmail.com", db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["id"] == rid
    assert rows[0]["rubric"]["Accuracy & Grounding"] == 9.0

    related = memory_store.find_related_reports("congestion avoidance in TCP", user_id="kusuma@gmail.com", db_path=db_file)
    assert len(related) == 1

    memory_store.delete_report(rid, db_path=db_file)
    assert memory_store.list_reports(user_id="kusuma@gmail.com", db_path=db_file) == []

    # Verify persistent search bar history save/list/delete/clear
    hist = memory_store.record_search_query("TCP congestion", user_id="kusuma@gmail.com", db_path=db_file)
    hist = memory_store.record_search_query("Zero trust network", user_id="kusuma@gmail.com", db_path=db_file)
    assert hist == ["Zero trust network", "TCP congestion"]
    memory_store.delete_search_query("Zero trust network", user_id="kusuma@gmail.com", db_path=db_file)
    assert memory_store.list_search_history(user_id="kusuma@gmail.com", db_path=db_file) == ["TCP congestion"]
    memory_store.clear_search_history(user_id="kusuma@gmail.com", db_path=db_file)
    assert memory_store.list_search_history(user_id="kusuma@gmail.com", db_path=db_file) == []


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


def test_langgraph_pipeline_recovers_with_extractive_nlp_when_llms_fail():
    stages = []
    mock_scrape = MagicMock()
    mock_scrape.invoke.return_value = (
        "Transmission Control Protocol ensures reliable ordered delivery. "
        "Congestion control adjusts the sender window dynamically using AIMD and slow start."
    )
    with (
        patch("agents.invoke_prompt_with_resilience", side_effect=RuntimeError("Error response 402 billing_no_api_budget_configured")),
        patch("run_pipeline.invoke_prompt_with_resilience", side_effect=RuntimeError("Error response 402 billing_no_api_budget_configured")),
        patch("tools._search_tavily_client", side_effect=InvalidAPIKeyError("Unauthorized: missing or invalid API key.")),
        patch(
            "tools._search_duckduckgo_html",
            return_value=[
                {
                    "title": "TCP Congestion Control Overview",
                    "url": "https://example.com/tcp",
                    "content": "TCP uses slow start and congestion avoidance to prevent packet loss across routers.",
                }
            ],
        ),
        patch("tools.search_arxiv_raw", return_value=[]),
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

    assert "TCP Congestion Control Overview" in result["search_results"]
    assert "[1]" in result["report"]
    assert "## References" in result["report"]
    assert len(result["rubric"]) == 4
    assert len(result["execution_trace"]) >= 5
    assert "search_warning" in result
    assert "llm_warning" in result
    assert "done" in stages


def test_langgraph_pipeline_raises_when_all_search_backends_fail():
    with (
        patch("agents.invoke_prompt_with_resilience", side_effect=RuntimeError("401 Unauthorized")),
        patch("run_pipeline.invoke_prompt_with_resilience", side_effect=RuntimeError("401 Unauthorized")),
        patch("tools._search_tavily_client", side_effect=InvalidAPIKeyError("Unauthorized: missing or invalid API key.")),
        patch("tools._search_duckduckgo_html", side_effect=RuntimeError("offline")),
        patch("tools._search_wikipedia", side_effect=RuntimeError("offline")),
        patch("tools.search_arxiv_raw", side_effect=RuntimeError("offline")),
    ):
        with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
            run_pipeline.run_research_pipeline(
                "TCP",
                provider="mistral",
                llm_api_key="mistral-key",
                tavily_api_key="bad-tavily",
            )


def test_langgraph_pipeline_llm_failover_and_conditional_refinement():
    calls = []

    def fake_invoke(prompt, inputs, provider=None, api_key=None, max_retries=2):
        calls.append((provider, api_key))
        if provider == "mistral":
            raise RuntimeError("Error response 402 billing_no_api_budget_configured")
        if "draft" in inputs:
            return "## Introduction\nRefined TCP report [1]\n## References\n1. [TCP](https://example.com)", "llama-3.3-70b-versatile"
        if "domain" in inputs and "report" in inputs:
            return "## Introduction\nInitial draft [1]", "llama-3.3-70b-versatile"
        if "report" in inputs:
            # First critic score < 7.5 triggers refinement; second critic score >= 8.5 ends loop
            critic_calls = [c for c in calls if c[0] == "groq"]
            if len(critic_calls) <= 2:
                return (
                    "Score: 6.5/10\n\nRubric Breakdown:\n"
                    "- Accuracy & Grounding: 7/10\n- Depth & Coverage: 6/10\n"
                    "- Citation Quality: 6/10\n- Clarity & Structure: 7/10\n\nFinal Verdict: Needs expansion.",
                    "llama-3.3-70b-versatile",
                )
            return (
                "Score: 9.0/10\n\nRubric Breakdown:\n"
                "- Accuracy & Grounding: 9/10\n- Depth & Coverage: 9/10\n"
                "- Citation Quality: 9/10\n- Clarity & Structure: 9/10\n\nFinal Verdict: Strong report.",
                "llama-3.3-70b-versatile",
            )
        return '{"domain": "Technical / Academic", "queries": ["TCP congestion"]}', "llama-3.3-70b-versatile"

    mock_scrape = MagicMock()
    mock_scrape.invoke.return_value = "TCP congestion control body"
    with (
        patch("agents.invoke_prompt_with_resilience", side_effect=fake_invoke),
        patch("run_pipeline.invoke_prompt_with_resilience", side_effect=fake_invoke),
        patch(
            "run_pipeline.parallel_multi_search",
            return_value=(
                [{"title": "TCP", "url": "https://example.com", "content": "Reliable protocol", "source_type": "Tavily Search"}],
                [],
                ["Tavily Search"],
            ),
        ),
        patch("run_pipeline.web_scrape", mock_scrape),
    ):
        result = run_pipeline.run_research_pipeline(
            "TCP congestion",
            provider="mistral",
            llm_api_key="bad-mistral",
            tavily_api_key="tvly-good",
            fallback_llm_keys={"mistral": "bad-mistral", "groq": "gsk_good"},
        )

    assert "Refined TCP report" in result["report"]
    assert result["refinement_count"] == 1
    assert result["critic_score"] == "9.0/10"
    assert "Automatically switched to Groq" in result["llm_warning"]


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


def test_app_email_and_phone_otp_login_flows(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", tmp_path / "app_test.db")
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("FAST2SMS_API_KEY", raising=False)
    monkeypatch.delenv("SMS_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("OTP_DEMO_MODE", "true")
    monkeypatch.setenv("REQUIRE_LOGIN", "true")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at.exception
    assert any("Sign in to your workspace" in s.value for s in at.subheader)

    at.segmented_control(key="login_method_selector").set_value("Gmail / Email OTP").run()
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
    assert at.chat_input(key="chat_prompt_input")

    at.sidebar.button(key="sidebar_sign_out_btn").click().run()
    assert not at.exception
    assert any("Sign in to your workspace" in s.value for s in at.subheader)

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


def test_public_open_chat_guest_isolation_and_followup_flow(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", tmp_path / "public_chat.db")
    monkeypatch.setenv("REQUIRE_LOGIN", "false")
    monkeypatch.setenv("ALLOW_GUEST_LOGIN", "true")

    at_a = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    at_b = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at_a.exception
    assert not at_b.exception
    user_a = at_a.session_state["auth_user"]
    user_b = at_b.session_state["auth_user"]
    assert user_a.method == "guest" and user_b.method == "guest"
    assert user_a.identifier.startswith("guest:")
    assert user_a.identifier != user_b.identifier
    assert at_a.chat_input(key="chat_prompt_input")

    fake_result = {
        "topic": "Zero trust architecture",
        "domain": "Technical / Academic",
        "sub_queries": ["Zero trust architecture"],
        "search_results": "TITLE: NIST 800-207\nURL: https://example.com/zt\nSNIPPET: Never trust, always verify.",
        "scraped_content": "Zero trust removes implicit network trust.",
        "report": "## Introduction\nZero trust verifies every request [1].\n## References\n1. [NIST](https://example.com/zt)",
        "feedback": "Score: 8.8/10",
        "rubric": {
            "Accuracy & Grounding": 9.0,
            "Depth & Coverage": 8.5,
            "Citation Quality": 9.0,
            "Clarity & Structure": 8.5,
        },
        "sources": [{"title": "NIST 800-207", "url": "https://example.com/zt", "content": "Never trust, always verify.", "source_type": "Web"}],
        "source_count": 1,
        "scraped_count": 1,
        "critic_score": "8.8/10",
        "provider_used": "Groq (llama-3.3-70b-versatile)",
        "search_backend": "DuckDuckGo",
        "duration_seconds": 1.1,
        "execution_trace": [{"step": 1, "agent": "Router Agent", "status": "success", "backend": "Heuristic", "latency_ms": 2.0, "detail": "OK"}],
    }

    with (
        patch("run_pipeline.run_research_pipeline", return_value=fake_result) as mock_pipe,
        patch(
            "run_pipeline.answer_followup_question",
            return_value={
                "answer": "In simple terms, Zero Trust verifies identity and device posture on every request [1].",
                "provider_used": "Groq (llama-3.3-70b-versatile)",
                "duration_seconds": 0.4,
            },
        ) as mock_follow,
    ):
        at_a.chat_input(key="chat_prompt_input").set_value("Zero trust architecture").run()
        assert not at_a.exception
        assert mock_pipe.call_count == 1
        assert any("Zero trust verifies every request" in m.value for m in at_a.markdown)

        at_a.chat_input(key="chat_prompt_input").set_value("Explain that simply").run()
        assert not at_a.exception
        assert mock_follow.call_count == 1
        assert any("verifies identity and device posture" in m.value for m in at_a.markdown)

    # Guest B must not see Guest A's saved reports or chat threads
    assert memory_store.list_reports(user_id=user_b.identifier, db_path=tmp_path / "public_chat.db") == []
    assert memory_store.list_chat_threads(user_id=user_b.identifier, db_path=tmp_path / "public_chat.db") == []


def test_app_multipage_workspace_history_architecture_account(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", tmp_path / "multipage.db")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-key")
    monkeypatch.setenv("REQUIRE_LOGIN", "true")

    captured = {}

    def fake_pipeline(
        topic,
        provider=None,
        llm_api_key=None,
        tavily_api_key=None,
        fallback_llm_keys=None,
        depth="Standard",
        max_sources=5,
        include_arxiv=False,
        progress_callback=None,
    ):
        captured["topic"] = topic
        captured["provider"] = provider
        captured["llm_api_key"] = llm_api_key
        captured["tavily_api_key"] = tavily_api_key
        captured["depth"] = depth
        captured["max_sources"] = max_sources
        captured["include_arxiv"] = include_arxiv
        if progress_callback:
            progress_callback("router", "Routing...")
            progress_callback("done", "Done")
        return {
            "topic": topic,
            "domain": "Technical / Academic",
            "sub_queries": [topic],
            "search_results": "TITLE: TCP\nURL: https://example.com/tcp\nSNIPPET: Reliable",
            "scraped_content": "Scraped body",
            "report": "## Introduction\nReport body [1]",
            "feedback": "Score: 8.5/10",
            "rubric": {
                "Accuracy & Grounding": 8.5,
                "Depth & Coverage": 8.5,
                "Citation Quality": 8.5,
                "Clarity & Structure": 8.5,
            },
            "sources": [{"title": "TCP", "url": "https://example.com/tcp", "content": "Reliable", "source_type": "Tavily Search"}],
            "source_count": 1,
            "scraped_count": 1,
            "critic_score": "8.5/10",
            "provider_used": "Mistral AI",
            "search_backend": "Tavily Search",
            "duration_seconds": 1.2,
            "execution_trace": [
                {"step": 1, "agent": "Router Agent", "status": "success", "backend": "Heuristic", "latency_ms": 5.0, "detail": "OK"}
            ],
            "search_warning": "Fallback search used.",
            "llm_warning": "Fallback LLM mode used.",
        }

    with (
        patch("run_pipeline.run_research_pipeline", side_effect=fake_pipeline),
        patch("tools.validate_tavily_key", return_value=(False, "Tavily rejected the key (HTTP 401).")),
        patch("agents.validate_llm_key", return_value=(True, "Mistral AI API key is valid.")),
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
        at.segmented_control(key="login_password_mode").set_value("Create account").run()
        at.text_input(key="signup_name").set_value("Kusuma")
        at.text_input(key="signup_email").set_value("kusuma@example.com")
        at.text_input(key="signup_password").set_value("StrongPass123!")
        at.text_input(key="signup_confirm_password").set_value("StrongPass123!")
        at.form_submit_button[0].click().run()
        assert not at.exception

        at.sidebar.text_input(key="llm_key_mistral").set_value(' "mistral-override" ')
        at.sidebar.text_input(key="tavily_api_key_input").set_value("tvly-override")
        at.sidebar.button(key="test_api_keys_btn").click().run()
        assert any("Tavily rejected the key" in e.value for e in at.sidebar.error)
        assert any("Mistral AI API key is valid." in s.value for s in at.sidebar.success)

        at.segmented_control(key="workspace_mode").set_value("Report studio").run()
        at.text_input(key="research_topic").set_value("TCP IN COMPUTER NETWORK")
        at.segmented_control(key="research_depth").set_value("Deep Dive")
        at.number_input(key="research_max_sources").set_value(6)
        at.toggle(key="research_include_arxiv").set_value(True)
        at.button(key="generate_report_btn").click().run()

        assert not at.exception
        assert captured["topic"] == "TCP IN COMPUTER NETWORK"
        assert captured["llm_api_key"] == "mistral-override"
        assert captured["tavily_api_key"] == "tvly-override"
        assert captured["depth"] == "Deep Dive"
        assert captured["max_sources"] == 6
        assert captured["include_arxiv"] is True
        assert os.environ["TAVILY_API_KEY"] == "tvly-env-key"
        assert any("Report body" in m.value for m in at.markdown)
        assert not at.warning  # No noisy fallback warning banner above report
        assert any("Report ready" in m.value for m in at.markdown)
        assert "TCP IN COMPUTER NETWORK" in at.session_state["search_history"]
        assert "TCP IN COMPUTER NETWORK" in at.selectbox(key="search_history_picker").options

        # Selecting from saved search history populates the search bar
        at.text_input(key="research_topic").set_value("")
        at.selectbox(key="search_history_picker").select("TCP IN COMPUTER NETWORK").run()
        assert at.text_input(key="research_topic").value == "TCP IN COMPUTER NETWORK"

        at.switch_page("app_pages/history.py").run()
        assert not at.exception
        assert len(at.dataframe) == 1

        at.switch_page("app_pages/architecture.py").run()
        assert not at.exception
        assert len(at.dataframe) == 2

        at.switch_page("app_pages/account.py").run()
        assert not at.exception
        assert len(at.table) == 2


def test_reload_safe_auth_user_and_workspace_legacy_pipeline_signature(monkeypatch, tmp_path):
    import importlib

    import ui_helpers

    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", tmp_path / "reload.db")
    legacy_calls = []

    def legacy_pipeline(topic, provider=None, llm_api_key=None, tavily_api_key=None):
        legacy_calls.append(topic)
        return {
            "topic": topic,
            "search_results": "Results",
            "scraped_content": "Scraped",
            "report": "Legacy OK",
            "feedback": "Score: 8/10",
            "sources": [],
            "source_count": 0,
            "scraped_count": 0,
            "critic_score": "8/10",
            "provider_used": "Mistral AI",
            "search_backend": "Tavily Search",
            "duration_seconds": 0.5,
        }

    # Verify AuthUser survives auth reload without losing session login
    stale_user = auth.AuthUser(
        identifier="kusuma@gmail.com",
        display_name="Kusuma",
        method="email_otp",
        email="kusuma@gmail.com",
    )
    importlib.reload(auth)
    assert not isinstance(stale_user, auth.AuthUser)

    # Simulate a legacy Streamlit Cloud run_pipeline module (missing include_arxiv)
    # and confirm workspace filtering still calls it without TypeError
    with patch("run_pipeline.run_research_pipeline", legacy_pipeline):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10)
        at.session_state["auth_user"] = stale_user
        at.session_state["workspace_mode"] = "Report studio"
        at.run()
        assert not at.exception
        assert at.button(key="generate_report_btn")

        at.text_input(key="research_topic").set_value("TCP")
        at.button(key="generate_report_btn").click().run()

    assert not at.exception
    assert legacy_calls == ["TCP"]
    assert any("Legacy OK" in m.value for m in at.markdown)

    # Also verify app._sync_project_modules reloads modules from an older version (0)
    run_pipeline._MODULE_API_VERSION = 0
    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at2.exception
    assert run_pipeline._MODULE_API_VERSION == 2


def test_followup_qa_and_chat_thread_persistence(monkeypatch, tmp_path):
    for env_var in ("MISTRAL_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)
    db_file = tmp_path / "threads.db"
    memory_store.init_db(db_file)
    msgs = [
        {"id": "u1", "role": "user", "content": "Quantum error correction"},
        {"id": "a1", "role": "assistant", "content": "Surface codes protect qubits [1]."},
    ]
    tid = memory_store.save_chat_thread(
        thread_id="thread-1",
        user_id="guest:abc123",
        title="Quantum error correction",
        messages=msgs,
        latest_result={"topic": "Quantum error correction", "report": "Surface codes use parity checks [1]."},
        db_path=db_file,
    )
    assert tid == "thread-1"
    loaded = memory_store.list_chat_threads(user_id="guest:abc123", db_path=db_file)
    assert len(loaded) == 1
    assert loaded[0]["messages"][1]["content"] == "Surface codes protect qubits [1]."

    # Follow-up falls back cleanly to extractive QA when no LLM key is active
    reply = run_pipeline.answer_followup_question(
        question="How do surface codes work?",
        research_context={
            "topic": "Quantum error correction",
            "report": "Surface codes detect bit-flip and phase-flip errors using syndrome measurements [1].",
            "sources": [{"title": "Quantum Paper", "url": "https://example.com/q", "content": "Surface codes use stabilizer parity checks."}],
        },
        provider="mistral",
        llm_api_key="",
        fallback_llm_keys={},
    )
    assert "Surface codes" in reply["answer"]
    assert reply["provider_used"] == "Extractive QA Fallback"

    # Follow-up uses LLM when available
    with patch("run_pipeline.invoke_prompt_with_resilience", return_value=("Parity checks detect errors [1].", "llama-3.3-70b-versatile")):
        llm_reply = run_pipeline.answer_followup_question(
            question="Explain parity checks",
            research_context={"topic": "Quantum error correction", "report": "Report", "sources": []},
            provider="groq",
            llm_api_key="gsk_test",
        )
    assert "Parity checks detect errors [1]." in llm_reply["answer"]
    assert "Groq" in llm_reply["provider_used"]

    # DbHandle converts placeholders cleanly for PostgreSQL mode
    fake_pg = MagicMock()
    handle = memory_store._DbHandle(fake_pg, is_postgres=True)
    handle.execute("SELECT * FROM chat_threads WHERE user_id = ? LIMIT ?", ("u1", 5))
    fake_pg.execute.assert_called_once_with(
        "SELECT * FROM chat_threads WHERE user_id = %s LIMIT %s",
        ("u1", 5),
    )

    memory_store.delete_chat_thread("thread-1", db_path=db_file)
    assert memory_store.get_chat_thread("thread-1", db_path=db_file) is None


def test_history_delete_last_report_sidebar_new_chat_and_oidc_guest_upgrade(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", tmp_path / "delete_nav.db")
    monkeypatch.setenv("REQUIRE_LOGIN", "false")
    monkeypatch.setenv("ALLOW_GUEST_LOGIN", "true")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    guest_id = at.session_state["auth_user"].identifier
    memory_store.save_report(
        {
            "id": "rep-only",
            "topic": "Single saved topic",
            "report": "## Introduction\nBody [1]",
            "feedback": "Score: 8.5/10",
            "sources": [],
            "source_count": 0,
            "scraped_count": 0,
            "critic_score": "8.5/10",
            "duration_seconds": 0.5,
        },
        user_id=guest_id,
    )

    at.switch_page("app_pages/history.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1

    # Deleting the only saved report must clear the history view instead of restoring stale state
    at.button(key="history_delete_one_btn").click().run()
    assert not at.exception
    assert len(at.dataframe) == 0
    assert any("No saved reports yet" in info.value for info in at.info)

    # Clicking "New chat" from History navigates back to the Research chat workspace
    at.sidebar.button(key="sidebar_new_chat_btn").click().run()
    assert not at.exception
    assert at.chat_input(key="chat_prompt_input")

    # Signed-in OIDC user upgrades an existing guest session cleanly
    at.user = {"is_logged_in": True, "name": "Kusuma", "email": "kusuma@gmail.com"}
    at.run()
    assert not at.exception
    assert at.session_state["auth_user"].method == "google_oidc"
    assert at.session_state["auth_user"].identifier == "kusuma@gmail.com"


def test_mandatory_login_gate_and_password_auth_flow(monkeypatch, tmp_path):
    db_file = tmp_path / "mandatory_auth.db"
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", db_file)
    monkeypatch.delenv("REQUIRE_LOGIN", raising=False)
    monkeypatch.delenv("ALLOW_GUEST_LOGIN", raising=False)
    monkeypatch.setenv("OTP_DEMO_MODE", "false")

    # 1. Default behavior: unauthenticated visitors see ONLY Login and cannot access workspace or guest mode
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at.exception
    assert any("Sign in to your workspace" in s.value for s in at.subheader)
    assert "auth_user" not in at.session_state
    assert len(at.chat_input) == 0
    assert "Google & Guest" not in at.segmented_control(key="login_method_selector").options
    assert "Google Sign-In" in at.segmented_control(key="login_method_selector").options

    # Direct access to protected pages without authentication is blocked cleanly
    for page_path in (
        "app_pages/workspace.py",
        "app_pages/history.py",
        "app_pages/architecture.py",
        "app_pages/account.py",
    ):
        direct = AppTest.from_file(str(PROJECT_ROOT / page_path), default_timeout=10).run()
        assert not direct.exception
        assert len(direct.chat_input) == 0
        assert any("Please sign in" in w.value for w in direct.warning)

    # When OTP_DEMO_MODE="false" and no live SMS/email keys exist, OTP tabs refuse preview fallback
    at.segmented_control(key="login_method_selector").set_value("Mobile Number OTP").run()
    assert any("SMS delivery not configured" in w.value or "Live SMS delivery is not configured" in w.value for w in at.warning)
    at.text_input(key="login_phone_number").set_value("9876543210")
    at.form_submit_button[0].click().run()
    assert any("not configured" in e.value.lower() for e in at.error)
    assert "otp_challenge" not in at.session_state
    at.segmented_control(key="login_method_selector").set_value("Email & Password").run()

    # 2. Create account validation (password mismatch)
    at.segmented_control(key="login_password_mode").set_value("Create account").run()
    at.text_input(key="signup_name").set_value("Kusuma")
    at.text_input(key="signup_email").set_value("kusuma@example.com")
    at.text_input(key="signup_password").set_value("StrongPass123!")
    at.text_input(key="signup_confirm_password").set_value("DifferentPass!")
    at.form_submit_button[0].click().run()
    assert any("do not match" in e.value for e in at.error)
    assert "auth_user" not in at.session_state

    # 3. Successful account creation signs user into workspace and hashes password
    at.text_input(key="signup_password").set_value("StrongPass123!")
    at.text_input(key="signup_confirm_password").set_value("StrongPass123!")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_user"].identifier == "kusuma@example.com"
    assert at.session_state["auth_user"].method == "password"
    assert at.chat_input(key="chat_prompt_input")

    stored_user = memory_store.get_user_by_email("kusuma@example.com", db_path=db_file)
    assert stored_user is not None
    assert stored_user["password_hash"] != "StrongPass123!"

    # 4. Duplicate registration with same email fails
    with pytest.raises(ValueError, match="already exists"):
        auth.register_password_account("kusuma@example.com", "AnotherPass123!", db_path=db_file)

    # 5. Sign out locks workspace again
    at.sidebar.button(key="sidebar_sign_out_btn").click().run()
    assert not at.exception
    assert "auth_user" not in at.session_state
    assert any("Sign in to your workspace" in s.value for s in at.subheader)

    # 6. Wrong password is rejected; correct password unlocks workspace
    at.text_input(key="login_pwd_email").set_value("kusuma@example.com")
    at.text_input(key="login_pwd_password").set_value("WrongPass999!")
    at.form_submit_button[0].click().run()
    assert any("Invalid email or password" in e.value for e in at.error)
    assert "auth_user" not in at.session_state

    at.text_input(key="login_pwd_email").set_value("kusuma@example.com")
    at.text_input(key="login_pwd_password").set_value("StrongPass123!")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_user"].identifier == "kusuma@example.com"
    assert at.chat_input(key="chat_prompt_input")


def test_default_login_first_and_demo_otp_then_workspace(monkeypatch, tmp_path):
    db_file = tmp_path / "login_first_demo_otp.db"
    monkeypatch.setattr(memory_store, "DEFAULT_DB_PATH", db_file)
    for var in (
        "REQUIRE_LOGIN",
        "ALLOW_GUEST_LOGIN",
        "OTP_DEMO_MODE",
        "TWILIO_ACCOUNT_SID",
        "FAST2SMS_API_KEY",
        "TEXTBELT_API_KEY",
        "SMS_WEBHOOK_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Visitors must sign in first; workspace topic search is locked before login
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
    assert not at.exception
    assert "auth_user" not in at.session_state
    assert any("Sign in to your workspace" in s.value for s in at.subheader)
    assert len(at.chat_input) == 0

    # 2. Mobile Number OTP works out of the box via Demo Preview OTP (no "Not Configured" block)
    at.segmented_control(key="login_method_selector").set_value("Mobile Number OTP").run()
    assert not at.warning
    at.text_input(key="login_phone_number").set_value("9876543210")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert not at.error
    sms_code = at.code[0].value.strip()
    assert len(sms_code) == 6
    at.text_input(key="login_phone_otp_code").set_value(sms_code)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_user"].identifier == "+919876543210"
    assert at.session_state["auth_user"].method == "phone_otp"

    # 3. After logging in, user reaches the workspace and can search for a topic
    assert at.chat_input(key="chat_prompt_input")
    at.segmented_control(key="workspace_mode").set_value("Report studio").run()
    assert at.text_input(key="research_topic")



