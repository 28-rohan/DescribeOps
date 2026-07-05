import pytest

from describeops.agents import critic
from describeops.llm import client as llm_client


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    persist_dir = tmp_path_factory.mktemp("chroma")
    return critic.build_index(persist_dir)


def test_build_index_populates_all_rules(collection):
    from describeops.agents.ad_guidelines import RULES

    assert collection.count() == len(RULES)


def test_build_index_is_idempotent(tmp_path):
    first = critic.build_index(tmp_path)
    count_after_first = first.count()
    second = critic.build_index(tmp_path)

    assert second.count() == count_after_first


def test_retrieve_relevant_rules_returns_requested_count(collection):
    rules = critic.retrieve_relevant_rules("He walks slowly down the street.", collection, n_results=3)

    assert len(rules) == 3
    for rule in rules:
        assert "rule_id" in rule
        assert "text" in rule
        assert "source" in rule


def test_retrieve_relevant_rules_surfaces_semantically_related_rule(collection):
    rules = critic.retrieve_relevant_rules(
        "She is so happy, jumping for joy.", collection, n_results=5
    )

    rule_ids = {r["rule_id"] for r in rules}
    assert "pv-3.2" in rule_ids  # "don't assign an emotion" rule


# --- review_description ---
# These isolate parsing/repair/loop logic from real embedding retrieval
# (already covered separately above) by stubbing retrieve_relevant_rules
# with a fixed candidate set.

_FIXED_CANDIDATES = [
    {"rule_id": "pv-3.2", "text": "Don't assign an emotion to a character.", "source": "Prime Video AD Style Guide", "section": "3.2"},
    {"rule_id": "pv-2.5", "text": "Physical characteristics.", "source": "Prime Video AD Style Guide", "section": "2.5"},
]


@pytest.fixture
def _stub_retrieval(monkeypatch):
    monkeypatch.setattr(critic, "retrieve_relevant_rules", lambda text, collection, n_results=3: _FIXED_CANDIDATES)


def test_review_pass(collection, monkeypatch, _stub_retrieval):
    monkeypatch.setattr(
        llm_client,
        "complete",
        lambda **kwargs: '{"verdict": "pass", "cited_rule": null, "reason": "fine"}',
    )

    result = critic.review_description("A man walks to the door.", "shot 3", collection)

    assert result == {"verdict": "pass", "cited_rule": None, "reason": "fine"}


def test_review_revise_with_cited_rule(collection, monkeypatch, _stub_retrieval):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return '{"verdict": "revise", "cited_rule": "pv-3.2", "reason": "assigns emotion"}'

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = critic.review_description("She is happy.", "shot 1", collection)

    assert result["verdict"] == "revise"
    assert result["cited_rule"] == "pv-3.2"
    assert len(calls) == 1


def test_review_malformed_response_gets_repaired(collection, monkeypatch, _stub_retrieval):
    responses = iter(["not json at all", '{"verdict": "pass", "cited_rule": null, "reason": "ok"}'])
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: next(responses))

    result = critic.review_description("A man walks.", "shot 0", collection)

    assert result["verdict"] == "pass"


def test_review_still_malformed_after_repair_raises(collection, monkeypatch, _stub_retrieval):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: "still not json")

    with pytest.raises(critic.CriticError):
        critic.review_description("A man walks.", "shot 0", collection)


def test_review_rejects_cited_rule_not_among_candidates(collection, monkeypatch, _stub_retrieval):
    responses = iter(
        [
            '{"verdict": "revise", "cited_rule": "not-a-real-rule-id", "reason": "bad"}',
            '{"verdict": "pass", "cited_rule": null, "reason": "ok after repair"}',
        ]
    )
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: next(responses))

    result = critic.review_description("A man walks.", "shot 0", collection)

    assert result["verdict"] == "pass"


# --- review_and_revise ---


def test_review_and_revise_pass_does_not_revise(collection, monkeypatch, _stub_retrieval):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return '{"verdict": "pass", "cited_rule": null, "reason": "fine"}'

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = critic.review_and_revise("A man walks to the door.", "shot 3", collection)

    assert result["revised"] is False
    assert result["text"] == "A man walks to the door."
    assert result["verdict"] == "pass"
    assert len(calls) == 1  # only the review call, no revise call


def test_review_and_revise_revises_once_on_revise_verdict(collection, monkeypatch, _stub_retrieval):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs["stage"])
        if kwargs["stage"] == "critic_review":
            if len(calls) == 1:
                return '{"verdict": "revise", "cited_rule": "pv-3.2", "reason": "assigns emotion"}'
            return '{"verdict": "pass", "cited_rule": null, "reason": "fixed"}'
        return "His eyes light up and a smile crosses his face."

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = critic.review_and_revise("He is happy.", "shot 1", collection)

    assert result["revised"] is True
    assert result["text"] == "His eyes light up and a smile crosses his face."
    assert result["verdict"] == "pass"
    assert calls == ["critic_review", "critic_revise", "critic_review"]


def test_review_and_revise_never_loops_a_third_time(collection, monkeypatch, _stub_retrieval):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs["stage"])
        if kwargs["stage"] == "critic_review":
            return '{"verdict": "revise", "cited_rule": "pv-3.2", "reason": "still bad"}'
        return "a revised but still-flawed line"

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = critic.review_and_revise("He is happy.", "shot 1", collection)

    assert result["revised"] is True
    assert result["verdict"] == "revise"  # second review can still fail -- no third attempt
    assert calls == ["critic_review", "critic_revise", "critic_review"]
