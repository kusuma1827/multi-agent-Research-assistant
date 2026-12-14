import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain.messages import AIMessage, ToolMessage
from streamlit.testing.v1 import AppTest
from tavily.errors import InvalidAPIKeyError, MissingAPIKeyError, UsageLimitExceededError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agents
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
    assert run_pipeline._is_llm_unavailable_error(RuntimeError("Error response 402: billing_no_api_budget_configured"))
    assert run_pipeline._is_llm_unavailable_error(RuntimeError("Error response 401 Unauthorized"))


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
            return_value=[{"title": "Transmission Control Protocol", "url": "https://en.wikipedia.org/wiki/Transmission_Control_Protocol", "content": "TCP summary"}],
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
        )

    assert "TCP Overview" in result["search_results"]
    assert "TCP provides reliable" in result["scraped_content"]
    assert "TCP IN COMPUTER NETWORK" in result["report"]
    assert "Score: 7/10" in result["feedback"]
    assert "search_warning" in result
    assert "llm_warning" in result


def test_pipeline_raises_tavily_error_when_all_search_backends_fail():
    import pytest

    mock_agent = MagicMock()

    def invoke_tool(payload):
        return {"messages": [ToolMessage(content=tools.format_search_results([]), tool_call_id="1")]}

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
    def fake_build_search(provider=None, llm_api_key=None, tavily_api_key=None, warnings_out=None):
        assert provider == "groq"
        assert llm_api_key == "gsk_test"
        assert tavily_api_key == "tvly-bad"
        if warnings_out is not None:
            warnings_out.append("Configured TAVILY_API_KEY was rejected.")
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
    mock_chain.invoke.side_effect = ["Final TCP Report", "Score: 9/10"]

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
    assert result["feedback"] == "Score: 9/10"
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

    def fake_llm_pipeline(topic, provider=None, llm_api_key=None, tavily_api_key=None):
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


def test_app_ui_does_not_leak_keys_and_renders_warnings_and_report(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-key")

    captured = {}

    def fake_pipeline(
        topic,
        provider=None,
        llm_api_key=None,
        tavily_api_key=None,
        fallback_llm_keys=None,
    ):
        captured["topic"] = topic
        captured["provider"] = provider
        captured["llm_api_key"] = llm_api_key
        captured["tavily_api_key"] = tavily_api_key
        captured["fallback_llm_keys"] = fallback_llm_keys
        return {
            "search_results": "Search snippet",
            "scraped_content": "Scraped body",
            "report": "Report body",
            "feedback": "Score: 8/10",
            "search_warning": "Fallback search used.",
            "llm_warning": "Fallback LLM mode used.",
        }

    with (
        patch("run_pipeline.run_research_pipeline", side_effect=fake_pipeline),
        patch("tools.validate_tavily_key", return_value=(False, "Tavily rejected the key (HTTP 401).")),
        patch("agents.validate_llm_key", return_value=(True, "Mistral AI API key is valid.")),
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10).run()
        assert not at.exception

        # Empty topic triggers warning without running pipeline
        at.button(key="generate_report_btn").click().run()
        assert any("Please enter a topic." in w.value for w in at.warning)

        # Override keys in sidebar and verify os.environ is not mutated
        at.text_input(key="llm_key_mistral").set_value(' "mistral-override" ')
        at.text_input(key="tavily_api_key_input").set_value("tvly-override")
        at.button(key="test_api_keys_btn").click().run()
        assert any("Tavily rejected the key" in e.value for e in at.error)
        assert any("Mistral AI API key is valid." in s.value for s in at.success)

        at.text_input(key="research_topic").set_value("TCP IN COMPUTER NETWORK")
        at.button(key="generate_report_btn").click().run()

    assert not at.exception
    assert captured["topic"] == "TCP IN COMPUTER NETWORK"
    assert captured["provider"] == "mistral"
    assert captured["llm_api_key"] == "mistral-override"
    assert captured["tavily_api_key"] == "tvly-override"
    assert captured["fallback_llm_keys"]["mistral"] == "mistral-override"
    assert os.environ["TAVILY_API_KEY"] == "tvly-env-key"
    assert os.environ["MISTRAL_API_KEY"] == "mistral-env-key"
    assert any("Fallback search used." in w.value for w in at.warning)
    assert any("Fallback LLM mode used." in i.value for i in at.info)
    assert any("Report body" in m.value for m in at.markdown)
