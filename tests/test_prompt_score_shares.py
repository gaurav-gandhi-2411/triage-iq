"""TRIAGE_PROMPT_SCORE_SHARES (D99.2): the prompt describes a softmax classifier's scores as shares
that sum to 1. Off, or with a one-vs-rest classifier, the prompt is unchanged (the byte-identity with
the recorded cassette is pinned by tests/test_prompt_config_parity.py). Network-free."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from tests.test_sig_v1_serving import calls  # noqa: F401  (fixture)
from tests.test_vscode_naive_point import K8S, VSCODE, _assistant, _issue

import triage_iq.models.triage as triage
from triage_iq.api import loader
from triage_iq.models.component_classifier import (
    FamilyV2Classifier,
    MultiLabelTFIDFComponentClassifier,
)
from triage_iq.prompts import triage_prompt as tp

FLAG = "TRIAGE_PROMPT_SCORE_SHARES"
INDEPENDENT = "independent per-component probabilities"
SHARES = "sum to 1"


def _asst(repo: str, on: bool, softmax: bool):
    a = _assistant(repo)
    assert a.prompt_score_shares is False, "the constructor default must be off"
    a.prompt_score_shares = on
    a.classifier.scores_sum_to_one = softmax
    return a


def _sent(asst, body: str | None = None) -> list[dict]:
    """The messages the assistant sends for one issue (Groq client mocked)."""
    signals = asst._collect_signals(_issue())
    if body is not None:
        signals["_body"] = body
    client = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="{}"), finish_reason="stop")]
    resp.usage = MagicMock(prompt_tokens=100, completion_tokens=10)
    client.chat.completions.create.return_value = resp
    with patch("groq.Groq", return_value=client):
        asst._call_llm_verbose(signals)
    return client.chat.completions.create.call_args_list[0].kwargs["messages"]


def test_only_the_softmax_classifiers_are_marked() -> None:
    assert FamilyV2Classifier.scores_sum_to_one is True
    assert not hasattr(MultiLabelTFIDFComponentClassifier, "scores_sum_to_one")


@pytest.mark.parametrize("repo", [K8S, VSCODE])
def test_no_message_calls_softmax_scores_independent_when_on(repo: str) -> None:
    messages = _sent(_asst(repo, on=True, softmax=True))
    text = "\n".join(m["content"] for m in messages)
    assert INDEPENDENT not in text and "own, so it is normal" not in text
    # system guidance, the clustered example, and the issue itself
    assert [i for i, m in enumerate(messages) if SHARES in m["content"]] == [0, 7, 9]


@pytest.mark.parametrize(("on", "softmax"), [(False, True), (True, False), (False, False)])
def test_prompt_is_unchanged_when_off_or_one_vs_rest(on: bool, softmax: bool) -> None:
    got = _sent(_asst(K8S, on, softmax))
    assert got[0]["content"] == tp.SYSTEM_PROMPT_PROSE
    assert got[1:-1] == tp.build_few_shot_examples()
    assert INDEPENDENT in got[-1]["content"] and SHARES not in got[-1]["content"]


@pytest.mark.parametrize("on", [True, False])
def test_shorter_retry_prompt_keeps_the_same_text(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    # Report too many tokens for the first prompt only, so that the token guard rebuilds the user turn.
    sizes = iter([7900])
    monkeypatch.setattr(triage, "_estimate_prompt_tokens", lambda m: next(sizes, 3000))
    last = _sent(_asst(K8S, on, softmax=True), body="MARKER " + "x" * 900)[-1]["content"]
    assert "MARKER" in last, "the prompt was not rebuilt from the signals"
    assert (SHARES in last, INDEPENDENT in last) == (on, not on)


def test_legacy_prompt_never_mixes_both_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_PROMPT_INCLUDE_ATTRIBUTION", "0")
    assert _sent(_asst(K8S, on=True, softmax=True)) == _sent(_asst(K8S, on=False, softmax=True))


def test_schema_is_in_the_prompt_when_structured_output_is_off() -> None:
    a = _asst(K8S, on=True, softmax=True)
    a.use_structured_output = False
    assert _sent(a)[0]["content"] == tp.SYSTEM_PROMPT_SHARES
    assert tp.SYSTEM_PROMPT_SHARES.endswith(tp._SCHEMA_BLOCK)


def test_only_the_clustered_example_changes_and_its_scores_can_be_shares() -> None:
    old, new = tp.build_few_shot_examples(), tp.build_few_shot_examples_shares()
    assert [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b] == [6, 7]
    for turn in new[::2]:
        scores = [float(x) for x in re.findall(r"\(confidence: ([\d.]+)\)", turn["content"])]
        assert len(scores) == 3 and sum(scores) <= 1 and scores == sorted(scores, reverse=True)
    # `scores` is now the clustered example's, the one whose answer quotes a shown score
    assert json.loads(new[7]["content"])["component_confidence"] == scores[0]


def test_swap_refuses_a_missing_or_repeated_anchor() -> None:
    for text in ("nothing", "a a"):
        with pytest.raises(ValueError, match="exactly one"):
            tp._swap(text, "a", "b") if text == "a a" else tp._swap(text, "zz", "b")


@pytest.mark.parametrize(("value", "want"), [(None, False), ("", False), ("1", True)])
def test_loader_passes_the_flag_to_both_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], value: str | None, want: bool  # noqa: F811
) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(
        triage, "TriageAssistant", lambda **kw: seen.append(kw["prompt_score_shares"])
    )
    monkeypatch.delenv(FLAG, raising=False)
    if value is not None:
        monkeypatch.setenv(FLAG, value)
    loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")
    assert seen == [want, want]


def test_bad_flag_value_stops_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]  # noqa: F811
) -> None:
    monkeypatch.setenv(FLAG, "yes")
    with pytest.raises(ValueError, match=FLAG):
        loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")
