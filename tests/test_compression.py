from describeops.agents import compression
from describeops.llm import client as llm_client


def test_compress_text_returns_stripped_response(monkeypatch):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return "  a shorter sentence.  "

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = compression.compress_text("a long original sentence", target_duration=2.5)

    assert result == "a shorter sentence."
    assert len(calls) == 1
    assert calls[0]["backend"] == "local"
    assert calls[0]["model"] == llm_client.DEFAULT_LOCAL_VLM_MODEL
    assert "4 words" in calls[0]["messages"][0]["content"]
    assert "2.5" in calls[0]["messages"][0]["content"]
    assert "a long original sentence" in calls[0]["messages"][0]["content"]


def test_compress_text_backend_default_models(monkeypatch):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: "short")

    compression.compress_text("text", 2.0, backend="claude")
    compression.compress_text("text", 2.0, backend="gemini")


def test_compress_text_uses_given_model_and_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: calls.append(kwargs) or "short")

    compression.compress_text("text", 2.0, backend="claude", model="claude-haiku-4-5")

    assert calls[0]["backend"] == "claude"
    assert calls[0]["model"] == "claude-haiku-4-5"
