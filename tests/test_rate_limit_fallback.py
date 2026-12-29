"""D97.3: with TRIAGE_RATE_LIMIT_FALLBACK=1 a 429 from the main model is answered by the fallback model.

Network-free: the fake clock and mocked Groq client of test_llm_time_budget, raising real groq errors.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import groq
import httpx
import pytest
from tests.test_llm_time_budget import _BUDGET_S, _VALID_PLAN_JSON, _Clock
from tests.test_provider_error_degrade import (
    _TPD_MSG,
    _TPM_MSG,
    _empty_cache,
    _make_assistant,
    _ok_response,
    _rate_limit,
    _signals,
)

from triage_iq.api import loader
from triage_iq.model_config import MODEL_PRICES_PER_MTOK, TRIAGE_FALLBACK_MODEL, TRIAGE_MODEL
from triage_iq.models.triage import (
    _RESPONSE_FORMAT_BY_MODEL,
    _TRIAGE_PLAN_RESPONSE_FORMAT,
    PROVIDER_DEGRADED_STATUS,
)

_FLAG = "TRIAGE_RATE_LIMIT_FALLBACK"


def _run(side_effect, fallback: str | None = TRIAGE_FALLBACK_MODEL):
    clock = _Clock()
    asst = _make_assistant()
    asst.llm_time_budget_s = _BUDGET_S
    asst.fallback_model = fallback
    asst._cache = _empty_cache()
    client = MagicMock()
    client.chat.completions.create.side_effect = side_effect
    with patch("groq.Groq", return_value=client), patch("triage_iq.models.triage.time", clock):
        out = asst._call_llm_verbose(_signals())
    models = [c.kwargs["model"] for c in client.chat.completions.create.call_args_list]
    return out, models, clock, asst


@pytest.mark.parametrize("message", [_TPM_MSG, _TPD_MSG])
def test_a_429_is_answered_by_the_fallback_model_at_once(message: str) -> None:
    (_, raw, usage, status, _), models, clock, asst = _run(
        [_rate_limit(message), _ok_response(_VALID_PLAN_JSON)]
    )
    assert models == [TRIAGE_MODEL, TRIAGE_FALLBACK_MODEL]
    assert status == "ok" and raw == _VALID_PLAN_JSON
    assert usage["fallback_model"] == TRIAGE_FALLBACK_MODEL
    assert clock.sleeps == []
    # the cache key names the main model, so an answer from another model must not be stored
    asst._cache.set.assert_not_called()


def test_no_429_never_calls_the_fallback_model() -> None:
    (_, _, usage, status, _), models, _, asst = _run([_ok_response(_VALID_PLAN_JSON)])
    assert models == [TRIAGE_MODEL] and status == "ok"
    assert "fallback_model" not in usage
    asst._cache.set.assert_called_once()


@pytest.mark.parametrize(("message", "calls"), [(_TPM_MSG, 3), (_TPD_MSG, 1)])
def test_off_keeps_todays_behaviour(message: str, calls: int) -> None:
    (_, _, usage, status, _), models, _, _ = _run(_rate_limit(message), fallback=None)
    assert models == [TRIAGE_MODEL] * calls
    assert status == PROVIDER_DEGRADED_STATUS and "fallback_model" not in usage


def test_both_models_limited_degrades_inside_the_budget() -> None:
    (_, _, usage, status, _), models, clock, _ = _run(_rate_limit(_TPM_MSG))
    assert models[0] == TRIAGE_MODEL and set(models[1:]) == {TRIAGE_FALLBACK_MODEL}
    assert status == PROVIDER_DEGRADED_STATUS and "fallback_model" not in usage
    assert clock.now - 1000.0 <= _BUDGET_S


def test_both_models_out_of_daily_quota_fails_fast() -> None:
    (_, _, usage, status, _), models, clock, _ = _run(_rate_limit(_TPD_MSG))
    assert models == [TRIAGE_MODEL, TRIAGE_FALLBACK_MODEL] and clock.sleeps == []
    assert status == PROVIDER_DEGRADED_STATUS
    assert usage["llm_status_reason"] == "rate_limited_tpd"


def _schema_rejection() -> groq.BadRequestError:
    body = {"error": {"code": "json_validate_failed", "message": "missing properties"}}
    response = httpx.Response(400, request=httpx.Request("POST", "http://x"), json=body)
    return groq.BadRequestError("json_validate_failed", response=response, body=body)


def _truncated() -> MagicMock:
    response = _ok_response("{")
    response.choices[0].finish_reason = "length"
    return response


@pytest.mark.parametrize("failure", [_schema_rejection, _truncated])
def test_an_unusable_fallback_answer_leaves_the_visitor_with_the_plain_429_result(failure) -> None:
    def limited() -> Exception:
        return _rate_limit(_TPD_MSG)

    with_fallback, models, clock, _ = _run([limited(), failure()])
    without, _, _, _ = _run([limited()], fallback=None)
    assert models == [TRIAGE_MODEL, TRIAGE_FALLBACK_MODEL] and clock.sleeps == []
    assert with_fallback == without
    assert with_fallback[3] == PROVIDER_DEGRADED_STATUS and with_fallback[0].similar_issues


def test_only_the_fallback_model_gets_the_reordered_schema() -> None:
    clock, sent = _Clock(), []

    def create(**kw):
        sent.append(kw["response_format"])
        if len(sent) == 1:
            raise _rate_limit(_TPM_MSG)
        return _ok_response(_VALID_PLAN_JSON)

    asst = _make_assistant()
    asst.use_structured_output = True
    asst.llm_time_budget_s, asst.fallback_model = _BUDGET_S, TRIAGE_FALLBACK_MODEL
    client = MagicMock()
    client.chat.completions.create.side_effect = create
    with patch("groq.Groq", return_value=client), patch("triage_iq.models.triage.time", clock):
        asst._call_llm_verbose(_signals())
    assert sent == [_TRIAGE_PLAN_RESPONSE_FORMAT, _RESPONSE_FORMAT_BY_MODEL[TRIAGE_FALLBACK_MODEL]]
    main, moved = (f["json_schema"]["schema"] for f in sent)
    assert main == moved | {"required": main["required"]}  # same fields and rules, other order
    assert sorted(main["required"]) == sorted(moved["required"])
    assert list(main["properties"])[-1] != "suggested_next_steps"
    assert list(moved["properties"])[-1] == moved["required"][-1] == "suggested_next_steps"


def test_the_fallback_call_gets_only_the_time_that_is_left() -> None:
    clock = _Clock()
    seen: list[float] = []

    def create(**kw):
        seen.append(kw["timeout"])
        if len(seen) == 1:
            clock.now += 6.0
            raise _rate_limit(_TPM_MSG)
        return _ok_response(_VALID_PLAN_JSON)

    asst = _make_assistant()
    asst.llm_time_budget_s, asst.fallback_model = _BUDGET_S, TRIAGE_FALLBACK_MODEL
    client = MagicMock()
    client.chat.completions.create.side_effect = create
    with patch("groq.Groq", return_value=client), patch("triage_iq.models.triage.time", clock):
        asst._call_llm_verbose(_signals())
    assert seen == [pytest.approx(_BUDGET_S), pytest.approx(_BUDGET_S - 6.0)]


@pytest.mark.parametrize(("extra", "model"), [
    ({}, "openai/gpt-oss-120b"),
    ({"fallback_model": TRIAGE_FALLBACK_MODEL}, TRIAGE_FALLBACK_MODEL),
])  # fmt: skip
def test_the_response_names_the_model_that_answered(extra: dict, model: str) -> None:
    from fastapi.testclient import TestClient
    from tests.test_api import _fake_meta, _make_store

    from triage_iq.api.app import app

    store = _make_store()
    assistant = store.get.return_value.assistant
    plan = assistant.triage_with_metadata.return_value[0]
    assistant.triage_with_metadata.return_value = (plan, {**_fake_meta(), **extra})
    with (
        patch.dict("os.environ", {"GROQ_API_KEY": "k", "RATE_LIMIT_ENABLED": "false"}),
        patch("triage_iq.api.app.ModelStore.load_all", return_value=store),
        TestClient(app) as c,
    ):
        r = c.post("/triage", json={"repo": "microsoft/vscode", "title": "t", "body": "b"}).json()
    assert r["_model"] == model
    assert r.get("_model_fallback") is (True if extra else None)


def test_the_flag_is_off_by_default_and_a_typo_stops_startup(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(_FLAG, raising=False)
    assert loader._flag(_FLAG) is False
    monkeypatch.setenv(_FLAG, "1")
    assert loader._flag(_FLAG) is True
    monkeypatch.setenv(_FLAG, "yes")
    with pytest.raises(ValueError, match=_FLAG):
        loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")


def test_both_models_have_a_price() -> None:
    assert set(MODEL_PRICES_PER_MTOK) == {TRIAGE_MODEL, TRIAGE_FALLBACK_MODEL}
