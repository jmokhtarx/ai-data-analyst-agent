from unittest.mock import Mock

import pytest

from tools import llm_client


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_client, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-token")
    monkeypatch.setenv("LLM_PROVIDER", "freellmapi")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:31415/v1/")
    monkeypatch.setenv("LLM_MODEL", "auto")


def test_completion_request(configured, monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "answer"}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(llm_client.requests, "post", post)
    assert llm_client.ask_llm("question", system="instructions") == "answer"
    args, kwargs = post.call_args
    assert args[0] == "http://localhost:31415/v1/chat/completions"
    assert kwargs["json"]["model"] == "auto"
    assert kwargs["json"]["messages"][0]["role"] == "system"
    assert kwargs["headers"]["Authorization"] == "Bearer test-token"
    assert "reasoning_effort" not in kwargs["json"]


@pytest.mark.parametrize(("status", "message"), [(401, "credential"), (404, "LLM_MODEL"), (500, "HTTP 500")])
def test_completion_errors(configured, monkeypatch, status, message):
    monkeypatch.setattr(llm_client.requests, "post", Mock(return_value=Mock(status_code=status)))
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    with pytest.raises(llm_client.LLMError, match=message) as exc:
        llm_client.ask_llm("question")
    assert "test-token" not in str(exc.value)


def test_missing_key(configured, monkeypatch):
    monkeypatch.delenv("FREELLMAPI_API_KEY")
    with pytest.raises(llm_client.LLMError, match="FREELLMAPI_API_KEY"):
        llm_client.ask_llm("question")


def test_malformed_response(configured, monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"choices": []}
    monkeypatch.setattr(llm_client.requests, "post", Mock(return_value=response))
    with pytest.raises(llm_client.LLMError, match="unexpected completion format"):
        llm_client.ask_llm("question")


def test_http_error_retains_status_without_credential(configured, monkeypatch):
    response = Mock(status_code=422)
    response.json.return_value = {"error": {"message": "Rejected Bearer test-token", "code": "invalid"}}
    monkeypatch.setattr(llm_client.requests, "post", Mock(return_value=response))
    with pytest.raises(llm_client.LLMError) as exc:
        llm_client.ask_llm("question")
    assert exc.value.status_code == 422
    assert "invalid" in exc.value.response_body
    assert "test-token" not in str(exc.value)
