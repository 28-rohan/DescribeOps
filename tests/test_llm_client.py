import anthropic
import google.genai as genai
import pytest
import qwen_vl_utils
import torch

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


def test_unknown_model_pricing_raises_before_the_api_call(tmp_path, monkeypatch):
    # Pricing must be validated before any API call is made -- otherwise a
    # real request could be sent (and billed) but never logged, because the
    # failure only surfaces after the response comes back.
    fake_client = _patch_anthropic(monkeypatch)
    db_path = tmp_path / "costs.sqlite3"

    with pytest.raises(llm_client.LLMClientError):
        llm_client.complete(
            stage="s06_scenes",
            model="claude-unknown-model",
            messages=[{"role": "user", "content": "hi"}],
            backend="claude",
            db_path=db_path,
        )

    assert len(fake_client.messages.calls) == 0
    assert llm_client.get_calls(db_path) == []


class _FakeInputs(dict):
    """Mimics transformers' BatchFeature: dict-like (for **inputs) with
    attribute access (for inputs.input_ids)."""

    def __init__(self, input_ids):
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids

    def to(self, device):
        return self


class _FakeProcessor:
    def __init__(self, prompt_len=5):
        self._prompt_len = prompt_len

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "FAKE_PROMPT"

    def __call__(self, text, images, videos, padding=True, return_tensors="pt"):
        return _FakeInputs(torch.arange(self._prompt_len).unsqueeze(0))

    def batch_decode(self, ids_list, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [self._decoded_text]


class _FakeVLM:
    device = "cpu"

    def __init__(self, new_tokens=3):
        self._new_tokens = new_tokens

    def generate(self, **inputs):
        prompt_len = inputs["input_ids"].shape[1]
        total_len = prompt_len + self._new_tokens
        return torch.arange(total_len).unsqueeze(0)


def _patch_local_vlm(monkeypatch, decoded_text="a fake local description", prompt_len=5, new_tokens=3):
    fake_processor = _FakeProcessor(prompt_len=prompt_len)
    fake_processor._decoded_text = decoded_text
    fake_vlm = _FakeVLM(new_tokens=new_tokens)
    monkeypatch.setattr(llm_client, "_load_local_vlm", lambda model: (fake_vlm, fake_processor))
    monkeypatch.setattr(qwen_vl_utils, "process_vision_info", lambda messages: ([], []))


def test_complete_local_backend_logs_call(tmp_path, monkeypatch):
    _patch_local_vlm(monkeypatch, decoded_text="a local description", prompt_len=10, new_tokens=4)
    db_path = tmp_path / "costs.sqlite3"

    result = llm_client.complete(
        stage="s06_scenes",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        messages=[{"role": "user", "content": "hi"}],
        backend="local",
        db_path=db_path,
    )

    assert result == "a local description"

    calls = llm_client.get_calls(db_path)
    assert len(calls) == 1
    call = calls[0]
    assert call["backend"] == "local"
    assert call["prompt_tokens"] == 10
    assert call["completion_tokens"] == 4
    assert call["cost_usd"] == 0.0


def test_describe_image_local_backend(tmp_path, monkeypatch):
    _patch_local_vlm(monkeypatch, decoded_text='{"setting": "a room"}')
    db_path = tmp_path / "costs.sqlite3"
    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"fake jpeg bytes")

    result = llm_client.describe_image(
        stage="s06_scenes",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        image_path=image_path,
        prompt="describe this frame as JSON",
        backend="local",
        db_path=db_path,
    )

    assert result == '{"setting": "a room"}'
    calls = llm_client.get_calls(db_path)
    assert calls[0]["backend"] == "local"


def test_describe_image_claude_backend(tmp_path, monkeypatch):
    fake_client = _patch_anthropic(
        monkeypatch, text='{"setting": "outdoors"}', input_tokens=800, output_tokens=50
    )
    db_path = tmp_path / "costs.sqlite3"
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"fake png bytes")

    result = llm_client.describe_image(
        stage="s06_scenes",
        model="claude-sonnet-5",
        image_path=image_path,
        prompt="describe this frame as JSON",
        backend="claude",
        db_path=db_path,
    )

    assert result == '{"setting": "outdoors"}'
    sent_kwargs = fake_client.messages.calls[0]
    content_blocks = sent_kwargs["messages"][0]["content"]
    assert content_blocks[0]["type"] == "image"
    assert content_blocks[0]["source"]["media_type"] == "image/png"
    assert content_blocks[1] == {"type": "text", "text": "describe this frame as JSON"}


class _FakeGeminiUsageMetadata:
    def __init__(self, prompt_token_count, candidates_token_count):
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count


class _FakeGeminiCandidate:
    def __init__(self, finish_reason):
        self.finish_reason = finish_reason


class _FakeGeminiResponse:
    def __init__(self, text, prompt_tokens, completion_tokens, finish_reason="STOP"):
        self.text = text
        self.usage_metadata = _FakeGeminiUsageMetadata(prompt_tokens, completion_tokens)
        self.candidates = [_FakeGeminiCandidate(finish_reason)] if finish_reason else []
        self.prompt_feedback = None


class _FakeGeminiModels:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


class _FakeGeminiClient:
    def __init__(self, response):
        self.models = _FakeGeminiModels(response)


def _patch_gemini(monkeypatch, text="hello", prompt_tokens=100, completion_tokens=20):
    response = _FakeGeminiResponse(text, prompt_tokens, completion_tokens)
    fake_client = _FakeGeminiClient(response)
    monkeypatch.setattr(genai, "Client", lambda: fake_client)
    return fake_client


def test_complete_gemini_backend_logs_call(tmp_path, monkeypatch):
    _patch_gemini(monkeypatch, text="a gemini description", prompt_tokens=600, completion_tokens=80)
    db_path = tmp_path / "costs.sqlite3"

    result = llm_client.complete(
        stage="s08_drafts",
        model="gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "describe this frame"}],
        backend="gemini",
        db_path=db_path,
    )

    assert result == "a gemini description"

    calls = llm_client.get_calls(db_path)
    assert len(calls) == 1
    call = calls[0]
    assert call["backend"] == "gemini"
    assert call["model"] == "gemini-2.5-flash-lite"
    assert call["prompt_tokens"] == 600
    assert call["completion_tokens"] == 80
    # (600/1e6)*0.10 + (80/1e6)*0.40
    assert call["cost_usd"] == pytest.approx(0.00006 + 0.000032)


def test_describe_image_gemini_backend(tmp_path, monkeypatch):
    fake_client = _patch_gemini(monkeypatch, text='{"setting": "a lab"}')
    db_path = tmp_path / "costs.sqlite3"
    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"fake jpeg bytes")

    result = llm_client.describe_image(
        stage="s06_scenes",
        model="gemini-2.5-flash-lite",
        image_path=image_path,
        prompt="describe this frame as JSON",
        backend="gemini",
        db_path=db_path,
    )

    assert result == '{"setting": "a lab"}'
    sent_kwargs = fake_client.models.calls[0]
    contents = sent_kwargs["contents"]
    assert contents[1] == "describe this frame as JSON"


def test_complete_gemini_unknown_model_pricing_raises(tmp_path, monkeypatch):
    _patch_gemini(monkeypatch)
    db_path = tmp_path / "costs.sqlite3"

    with pytest.raises(llm_client.LLMClientError):
        llm_client.complete(
            stage="s08_drafts",
            model="gemini-unknown-model",
            messages=[{"role": "user", "content": "hi"}],
            backend="gemini",
            db_path=db_path,
        )


def test_complete_gemini_blocked_response_raises(tmp_path, monkeypatch):
    response = _FakeGeminiResponse(text=None, prompt_tokens=50, completion_tokens=0,
                                    finish_reason="SAFETY")
    fake_client = _FakeGeminiClient(response)
    monkeypatch.setattr(genai, "Client", lambda: fake_client)
    db_path = tmp_path / "costs.sqlite3"

    with pytest.raises(llm_client.LLMClientError, match="SAFETY"):
        llm_client.complete(
            stage="s06_scenes",
            model="gemini-2.5-flash-lite",
            messages=[{"role": "user", "content": "hi"}],
            backend="gemini",
            db_path=db_path,
        )

    # A raised call must not be logged as a successful (and free/priced) call.
    assert llm_client.get_calls(db_path) == []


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


@pytest.mark.parametrize("count", [1, 3, 5])
def test_local_frame_budget_and_order(tmp_path, monkeypatch, count):
    paths = [f"{i}.jpg" for i in range(count)]

    def inspect(model, messages, **kwargs):
        images = messages[0]["content"][:-1]
        assert [item["image"] for item in images] == paths
        assert sum(item["max_pixels"] for item in images) <= 384 * 28**2
        return "ok", 1, 1

    monkeypatch.setattr(llm_client, "_call_local", inspect)
    llm_client.describe_image("vision", "model", paths, "prompt", db_path=tmp_path / "db")
