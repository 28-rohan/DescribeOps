import anthropic
import pytest

from describeops.llm import client as llm_client


class _FakeUsage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _FakeTextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text, input_tokens, output_tokens):
        self.content = [_FakeTextBlock(text)]
        self.usage = _FakeUsage(input_tokens, output_tokens)


class _FakeMessages:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


class _FakeAnthropicClient:
    def __init__(self, response):
        self.messages = _FakeMessages(response)


def _patch_anthropic(monkeypatch, text="hello", input_tokens=100, output_tokens=20):
    response = _FakeResponse(text, input_tokens, output_tokens)
    fake_client = _FakeAnthropicClient(response)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake_client)
    return fake_client


def test_complete_claude_backend_logs_call(tmp_path, monkeypatch):
    _patch_anthropic(monkeypatch, text="a description", input_tokens=1000, output_tokens=200)
    db_path = tmp_path / "costs.sqlite3"

    result = llm_client.complete(
        stage="s06_scenes",
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "describe this frame"}],
        backend="claude",
        db_path=db_path,
    )

    assert result == "a description"

    calls = llm_client.get_calls(db_path)
    assert len(calls) == 1
    call = calls[0]
    assert call["stage"] == "s06_scenes"
    assert call["backend"] == "claude"
    assert call["model"] == "claude-sonnet-5"
    assert call["prompt_tokens"] == 1000
    assert call["completion_tokens"] == 200
    # (1000/1e6)*3.00 + (200/1e6)*15.00
    assert call["cost_usd"] == pytest.approx(0.003 + 0.003)
    assert call["latency_sec"] >= 0.0


def test_complete_unknown_model_pricing_raises(tmp_path, monkeypatch):
    _patch_anthropic(monkeypatch)
    db_path = tmp_path / "costs.sqlite3"

    with pytest.raises(llm_client.LLMClientError):
        llm_client.complete(
            stage="s06_scenes",
            model="claude-unknown-model",
            messages=[{"role": "user", "content": "hi"}],
            backend="claude",
            db_path=db_path,
        )


def test_complete_local_backend_not_implemented(tmp_path):
    db_path = tmp_path / "costs.sqlite3"
    with pytest.raises(NotImplementedError):
        llm_client.complete(
            stage="s06_scenes",
            model="qwen2.5-vl-7b-instruct",
            messages=[{"role": "user", "content": "hi"}],
            backend="local",
            db_path=db_path,
        )


def test_complete_unknown_backend_raises(tmp_path):
    db_path = tmp_path / "costs.sqlite3"
    with pytest.raises(llm_client.LLMClientError):
        llm_client.complete(
            stage="s06_scenes",
            model="whatever",
            messages=[{"role": "user", "content": "hi"}],
            backend="bogus",
            db_path=db_path,
        )


def test_get_calls_empty_when_no_db(tmp_path):
    assert llm_client.get_calls(tmp_path / "does_not_exist.sqlite3") == []


def test_multiple_calls_accumulate(tmp_path, monkeypatch):
    _patch_anthropic(monkeypatch, text="x", input_tokens=500, output_tokens=50)
    db_path = tmp_path / "costs.sqlite3"

    llm_client.complete(
        stage="s06_scenes",
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "a"}],
        backend="claude",
        db_path=db_path,
    )
    llm_client.complete(
        stage="s08_drafts",
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "b"}],
        backend="claude",
        db_path=db_path,
    )

    calls = llm_client.get_calls(db_path)
    assert [c["stage"] for c in calls] == ["s06_scenes", "s08_drafts"]
