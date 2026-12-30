"""System 4 — LLM Triage Assistant.

Integrates Systems 1–3 to produce a structured TriagePlan for each incoming
GitHub issue. Uses Groq (llama-3.1-8b-instant) with 2-shot examples and
Pydantic-validated JSON output.
"""

import copy
import json
import logging
import os
import re
import time
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from triage_iq.model_config import (
    MODEL_PRICES_PER_MTOK,
    TRIAGE_FALLBACK_MODEL,
    TRIAGE_MODEL,
    TRIAGE_PRICE_COMPLETION_PER_MTOK,
    TRIAGE_PRICE_PROMPT_PER_MTOK,
)
from triage_iq.models.component_decision import decide_component, repair_component_text
from triage_iq.models.grounding import compute_grounding_status
from triage_iq.models.priority import PriorityModel, model_rationale
from triage_iq.models.resolution import (
    INTERVAL_BASIS_CONSTANT_CQR,
    INTERVAL_RECENTRED,
    POINT_ESTIMATE_TRUSTED,
    POINT_SOURCE_TRAIN_MEDIAN,
    SERVED_CONSTANT_RESOLUTION,
    naive_median_days,
    naive_scaled_interval,
    repo_slug,
)
from triage_iq.models.resolution_evidence import ResolutionEvidence

logger = logging.getLogger(__name__)

# Repos whose resolution predictor gets its emb_0..63 features computed at serving time from the
# retrieval query embedding (ADR-0062). Production predictors are trained WITH 64 PCA-of-BGE
# emb_* features, but serving historically passed no embeddings, so emb_* were zero-filled
# (train/serve skew). Offline study on the ADR-0041 re-split k8s test (n=2992): MAE 102.086 d vs
# naive 104.229 d (+2.06%), bucket +6.95pp [5.55, 8.36], against the zero-filled path's
# MAE 103.491 d (+0.71%), bucket +5.05pp [3.94, 6.22]. microsoft/vscode is deliberately NOT
# listed: embeddings make it worse there (MAE vs naive -54% -> -82%), so its behaviour stays
# the zero-fill path, bit-identical to before. Do not add a repo without re-running that study.
RESOLUTION_EMBEDDINGS_REPOS: frozenset[str] = frozenset({"kubernetes/kubernetes"})


class TruncatedCompletionError(RuntimeError):
    """Raised when Groq's finish_reason == "length" -- the completion was cut off by
    max_tokens mid-generation, not a malformed-JSON parse failure.

    2026-08-28: this is the distinct failure mode that hid the actual defect behind this
    entire engagement -- a truncated completion used to fail silently as a generic JSON
    parse error, indistinguishable from the model genuinely emitting malformed JSON, so it
    was never possible to tell "the model is bad at JSON" apart from "max_tokens is too
    small" without manually inspecting raw content. Raised inside _groq_completion, before
    the caller ever gets a (content, usage) tuple back -- a truncated completion can
    therefore never reach cache.set() and can never enter a committed cassette.
    """

    def __init__(
        self,
        completion_tokens: int,
        max_tokens: int,
        content_preview: str,
        prompt_tokens: int = -1,
    ) -> None:
        self.completion_tokens = completion_tokens
        self.max_tokens = max_tokens
        self.content_preview = content_preview
        # 2026-08-28 (Part B): a truncated completion still consumed real, billable
        # tokens -- the degrade path built on this exception (triage.py's
        # _call_llm_verbose) needs prompt_tokens to report accurate cost/usage instead
        # of silently zeroing it out. Optional/defaulted so this stays additive for any
        # other caller.
        self.prompt_tokens = prompt_tokens
        super().__init__(
            f"Completion truncated: finish_reason='length' at completion_tokens="
            f"{completion_tokens} (max_tokens={max_tokens}). Raise max_tokens, not a "
            f"retry -- retrying at the same cap reproduces the same truncation. "
            f"Content tail: ...{content_preview[-80:]!r}"
        )


# Provider-side failures that are NOT the caller's fault degrade to the signals-only fallback
# plan (HTTP 200, _degraded true) instead of surfacing as a 500 -- see ADR-0063. Auth (401/403)
# and request-shape (400/422) errors are deliberately NOT here: those mean OUR bug or a bad key
# and must stay loud.
PROVIDER_DEGRADED_STATUS = "degraded_provider_error"
_DAILY_QUOTA_REASONS = frozenset({"rate_limited_tpd", "rate_limited_rpd"})

# Degrade reason when the LLM stage runs out of its total time budget (retries included).
LLM_TIME_BUDGET_REASON = "llm_time_budget_exceeded"


class LLMTimeBudgetExceeded(RuntimeError):
    """The LLM stage's total time budget (retries and backoff included) ran out.

    Raised inside _groq_completion only when a deadline was passed; classify_provider_error maps
    it to a signals-only degrade instead of letting a per-minute rate limit hold the request for
    minutes (production 2026-10-11: 4 of 5 /triage calls took 53-135 s, HTTP 200).
    """


def _cached_prompt_tokens(usage_obj: object) -> int | None:
    """`usage.prompt_tokens_details.cached_tokens` as an int, or None if not reported."""
    details = getattr(usage_obj, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    return cached if isinstance(cached, int) and not isinstance(cached, bool) else None


def _retry_after_seconds(exc: BaseException) -> float:
    """Seconds from a 429's Retry-After header; 0.0 when absent or unparseable."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        return max(0.0, float(headers.get("retry-after", 0))) if headers is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _provider_error_body(exc: BaseException) -> dict:
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"]
    return {}


def _provider_message(exc: BaseException) -> str:
    msg = _provider_error_body(exc).get("message")
    return msg if isinstance(msg, str) else str(exc)


def _rate_limit_reason(exc: BaseException) -> str:
    """Classify a Groq 429 by the quota that was hit, from the structured error body.

    Groq's message reads e.g. 'Rate limit reached for model ... on tokens per day (TPD): ...
    Please try again in 7m12s'. Matching the quota wording keeps this tolerant to unrelated
    wording changes; unknown shapes fall back to the generic reason.
    """
    msg = _provider_message(exc).lower()
    for token, reason in (
        ("(tpd)", "rate_limited_tpd"),
        ("tokens per day", "rate_limited_tpd"),
        ("(rpd)", "rate_limited_rpd"),
        ("requests per day", "rate_limited_rpd"),
        ("(tpm)", "rate_limited_tpm"),
        ("tokens per minute", "rate_limited_tpm"),
        ("(rpm)", "rate_limited_rpm"),
        ("requests per minute", "rate_limited_rpm"),
    ):
        if token in msg:
            return reason
    return "rate_limited"


def classify_provider_error(exc: BaseException) -> str | None:
    """Return a degrade reason for provider-side failures, or None if `exc` must keep raising.

    Degradable: 429 (RateLimitError), connection errors, timeouts, 5xx.
    Not degradable (returns None): AuthenticationError/PermissionDeniedError (401/403), any
    other 4xx (400 BadRequest, 422, 413 ...) and every non-Groq exception.
    """
    if isinstance(exc, LLMTimeBudgetExceeded):
        return LLM_TIME_BUDGET_REASON
    try:
        import groq
    except ImportError:
        return None
    if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return None
    if isinstance(exc, groq.RateLimitError):
        return _rate_limit_reason(exc)
    if isinstance(exc, groq.APITimeoutError):  # subclass of APIConnectionError: check first
        return "provider_timeout"
    if isinstance(exc, groq.APIConnectionError):
        return "provider_unavailable"
    if isinstance(exc, groq.APIStatusError) and exc.status_code >= 500:
        return "provider_unavailable"
    return None


class SchemaValidationError(RuntimeError):
    """Raised when Groq's structured-output decoder ACCEPTS our response_format as a
    valid schema but the model's specific completion for THIS request doesn't satisfy
    it -- a 400 with body.error.code == "json_validate_failed" (a genuine,
    syntactically-complete JSON object that omits a required field or emits a
    malformed key, NOT the same thing as response_format itself being rejected --
    see _groq_completion's ordering of these two checks).

    2026-09-03 (ADR-0055 Part P1a): this error shape matched NO exception handling
    anywhere in the call chain before this fix -- not TruncatedCompletionError, not
    the response_format-rejection branch (Groq's error text for this case never
    contains "response_format"), not a >=500 retry. It propagated unhandled through
    _call_llm_verbose, through TriageAssistant.triage_with_metadata (no catch), to
    app.py's /triage handler's broad except-Exception, which returns HTTP 500. This
    means the exact defect ADR-0055 found and fixed (7 forced-required fields the
    model reliably dropped a subset of) was, before that fix, generating live 500s
    in production every time it fired -- an outage generator hidden behind the
    already-dead retired model, not merely a recording-time inconvenience.

    Raised inside _groq_completion, mirroring TruncatedCompletionError -- caught in
    _call_llm_verbose and degraded to a clean fallback plan (llm_status=
    "degraded_schema_invalid") before it can reach a caller as an unhandled
    exception.
    """

    def __init__(self, groq_error_code: str, detail: str, prompt_tokens: int = -1) -> None:
        self.groq_error_code = groq_error_code
        self.prompt_tokens = prompt_tokens
        super().__init__(
            f"Groq schema validation rejected the completion (code={groq_error_code}): "
            f"{detail}"
        )


# ---------------------------------------------------------------------------
# Pydantic output schema
# ---------------------------------------------------------------------------


class SimilarIssue(BaseModel):
    # extra="forbid" on every nested model here (2026-08-28): required for Groq's native
    # `strict: true` JSON-schema-constrained output, which rejects a schema unless
    # additionalProperties:false is set on every object -- Pydantic's model_json_schema()
    # doesn't set this by default on nested $defs.
    model_config = ConfigDict(extra="forbid")

    number: int
    similarity: float = Field(ge=0.0, le=1.0)
    relevance_note: str


class ConformalIntervalResult(BaseModel):
    """CQR-adjusted prediction interval with empirical coverage metadata.

    lower_days / upper_days are per-request predictions (raw interval ± Q scalar).
    empirical_coverage and CI bounds are fixed per repo from the calibration run.
    This is marginal (not conditional) coverage; temporal data may violate exchangeability.
    See ADR-0010.
    """

    model_config = ConfigDict(extra="forbid")

    lower_days: float = Field(ge=0.0)
    upper_days: float = Field(ge=0.0)
    target_coverage: float = Field(ge=0.0, le=1.0)
    empirical_coverage: float = Field(ge=0.0, le=1.0)
    coverage_ci95_lower: float = Field(ge=0.0, le=1.0)
    coverage_ci95_upper: float = Field(ge=0.0, le=1.0)


class GroundingAttribution(BaseModel):
    """Reconstruction of what the LLM's TriagePlan already claimed as its sources.

    Not new attribution elicited from a prompt change — the prompt is unchanged this
    iteration. See ADR-0015.
    """

    model_config = ConfigDict(extra="forbid")

    component_source: str
    similar_issue_refs: list[int]


class GroundingStatus(BaseModel):
    """Deterministic verification of the plan's claims against upstream pipeline outputs.

    See src/triage_iq/models/grounding.py:verify_plan_grounding and ADR-0015. Grounding here
    means traceable to this pipeline's own classifier_top3 / retrieval outputs for this
    request — not verification against world/ground truth.
    """

    model_config = ConfigDict(extra="forbid")

    component_grounded: bool
    component_reason: str
    similar_issue_refs: list[int]
    ungrounded_refs: list[int]
    all_grounded: bool


class DeclaredAttribution(BaseModel):
    """LLM-emitted source attribution (elicited by the prompt — contrast GroundingAttribution,
    a post-hoc reconstruction of the same plan; ADR-0015/ADR-0020)."""

    model_config = ConfigDict(extra="forbid")

    component_source: Literal["classifier_top3", "model_override"]
    component_override_reason: str = ""
    summary_cited_issues: list[int] = Field(default_factory=list)
    next_steps_cited_issues: list[int] = Field(default_factory=list)


class StageAbstention(BaseModel):
    """Per-stage selective-prediction gate result (ADR-0021).

    Deterministic threshold on an already-computed signal (component_confidence /
    grounding_status / CQR interval width) — not a new model. `reason` is empty when
    not abstained, else a short machine-readable code ("low_confidence", "ungrounded",
    "wide_interval").
    """

    model_config = ConfigDict(extra="forbid")

    abstained: bool
    reason: str = ""


class AbstentionStatus(BaseModel):
    """Selective-prediction gate over existing pipeline signals (ADR-0021).

    Priority stage is intentionally absent: priority_guess has no calibrated confidence
    signal anywhere in the pipeline to threshold, unlike component_confidence (ADR-0004)
    or the CQR interval (ADR-0010). See ADR-0021 for why that gap is flagged, not gated.
    """

    model_config = ConfigDict(extra="forbid")

    component: StageAbstention
    resolution: StageAbstention


class TriagePlan(BaseModel):
    """Structured triage plan produced by the LLM assistant.

    W4 Phase 2 note: expected_resolution_lower_days / expected_resolution_upper_days
    are now produced by the de-leaked model trained on a correct created_at split
    (CI coverage 77% vs previous 0%). resolution_bucket is an additional field
    computed directly from the bucket classifier — it supplements but does not
    replace the float fields. The LLM prompt still receives float signals because
    empirical eval showed bucket-only prompting regresses judge scores (−0.53 on
    resolution_estimate_reasonableness). See ADR-0009 T2.7.
    """

    predicted_component: str
    component_confidence: float = Field(ge=0.0, le=1.0)
    similar_issues: list[SimilarIssue] = Field(default_factory=list)
    expected_resolution_summary: str
    expected_resolution_lower_days: float = Field(ge=0.0)
    expected_resolution_upper_days: float = Field(ge=0.0)
    resolution_bucket: str = Field(
        default="days",
        description="Always emit exactly \"days\" for this field. It is computed by a "
                    "separate bucket classifier and overwritten after synthesis "
                    "(triage_with_metadata) -- you cannot derive it from this request, "
                    "so there is no point trying. See ADR-0009.",
    )
    resolution_confidence_pct: float = Field(
        default=33.0, ge=0.0, le=100.0,
        description="Always emit exactly 33.0 for this field. It is bucket classifier "
                    "confidence (0-100%), computed separately and overwritten after "
                    "synthesis (triage_with_metadata) -- you cannot derive it from this "
                    "request, so there is no point trying.",
    )
    resolution_interval_conformal: ConformalIntervalResult | None = Field(
        default=None,
        description=(
            "Always emit null (JSON null) for this field. It is a fixed per-repo "
            "calibration statistic that the application attaches after synthesis "
            "(app.py) -- you cannot derive it from this request and must not guess a "
            "value for it. See ADR-0010."
        ),
    )
    priority_guess: Literal["low", "medium", "high"]
    priority_rationale: str
    suggested_assignee_class: str
    suggested_next_steps: list[str] = Field(min_length=1)
    triage_summary: str
    grounding: GroundingAttribution | None = Field(
        default=None,
        description="Always emit null (JSON null) for this field. It is a reconstruction "
                    "of your own component/similar-issue claims that the application "
                    "builds and this value is overwritten after synthesis "
                    "(triage_with_metadata) -- you cannot derive it from this request "
                    "and must not guess a value. See ADR-0015.",
    )
    grounding_status: GroundingStatus | None = Field(
        default=None,
        description="Always emit null (JSON null) for this field. It is a deterministic "
                    "verification computed against classifier/retrieval outputs and "
                    "overwritten after synthesis (triage_with_metadata) -- you cannot "
                    "derive it from this request and must not guess a value. See ADR-0015.",
    )
    declared_attribution: DeclaredAttribution | None = Field(
        default=None,
        description="LLM-declared source attribution (ADR-0020). None when the model omitted "
                    "or malformed the block — counted as a compliance failure, never a request "
                    "failure.",
    )
    abstention_status: AbstentionStatus | None = Field(
        default=None,
        description="Always emit null (JSON null) for this field. It is a deterministic "
                    "selective-prediction gate (ADR-0021) computed and overwritten after "
                    "synthesis when enabled -- you cannot derive it from this request and "
                    "must not guess a value. None when conformal adjustments are "
                    "unavailable for this repo (same fail-open policy as "
                    "resolution_interval_conformal) — never blocks the response.",
    )

    @field_validator("component_confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v):
        return max(0.0, min(1.0, float(v)))

    @field_validator("declared_attribution", mode="before")
    @classmethod
    def tolerant_attribution(cls, v):
        if v is None or isinstance(v, DeclaredAttribution):
            return v
        try:
            return DeclaredAttribution.model_validate(v)
        except Exception:
            return None  # malformed attribution -> compliance failure, not a request failure

    @model_validator(mode="after")
    def upper_ge_lower(self):
        if self.expected_resolution_upper_days < self.expected_resolution_lower_days:
            self.expected_resolution_upper_days = self.expected_resolution_lower_days
        return self

    @field_validator("resolution_bucket", mode="before")
    @classmethod
    def validate_bucket(cls, v):
        from triage_iq.models.resolution import BUCKET_LABELS
        if str(v) not in BUCKET_LABELS:
            return "days"
        return str(v)


# ---------------------------------------------------------------------------
# Groq native structured output (2026-08-28)
# ---------------------------------------------------------------------------


def _force_strict_schema_requirements(node: object) -> None:
    """Recursively satisfy Groq's `strict: true` JSON-schema requirements.

    Two independent requirements, both confirmed by trial (Groq's 400 response names
    exactly one violating $defs path at a time, so partial patching just surfaces the
    next one -- this walks the whole tree once for both instead of two passes):
    1. additionalProperties:false on every object.
    2. `required` must list every key in `properties` -- strict mode has no notion of an
       "optional" property; a Pydantic field with a default (e.g. component_override_reason
       str = "") is absent from Pydantic's own `required` list but Groq still needs it
       there. This does NOT change what the model can omit at the value level -- fields
       with a default still validate fine as their default if the model emits, say, "" or
       null for them; it only changes what the wire schema declares as present.
    """
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            node.setdefault("additionalProperties", False)
            if "properties" in node:
                node["required"] = list(node["properties"].keys())
        for v in node.values():
            _force_strict_schema_requirements(v)
    elif isinstance(node, list):
        for v in node:
            _force_strict_schema_requirements(v)


def _inline_nullable_object_refs(schema: dict) -> None:
    """Rewrite `anyOf: [{$ref}, {type: null}]` properties into Groq's `type: [X, "null"]`
    form (2026-08-28, Part B).

    Pydantic's `model_json_schema()` renders `X | None = Field(default=None)` as an
    `anyOf` with a `$ref` branch and a `{"type": "null"}` branch. Live-tested against
    Groq's `strict: true` decoding: this `anyOf`+`$ref` shape was NOT reliably enforced --
    `grounding`, `grounding_status`, `declared_attribution`, and `abstention_status` (all
    four of TriagePlan's `X | None` fields) were silently omitted by the model in 2/7
    calls despite being listed in the schema's own `required` array, producing a 400
    ("missing properties") rather than a present-with-null value. Groq's own structured-
    outputs docs demonstrate the `anyOf` form for *array*-typed optional fields but present
    the `type` array as the primary pattern for optional values generally -- this inlines
    the referenced object's schema directly and sets `"type": [<object-type>, "null"]`,
    matching that primary documented form instead of the anyOf/$ref one that failed.
    Nested $refs *inside* a resolved object (e.g. AbstentionStatus -> StageAbstention) are
    untouched -- only the top-level optional-field anyOf/$ref/null pattern is rewritten.
    """
    defs = schema.get("$defs", {})
    if not defs:
        return

    def resolve(ref: str) -> dict:
        return defs[ref[len("#/$defs/"):]]

    def rewrite(node: object) -> None:
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if isinstance(value, dict) and isinstance(value.get("anyOf"), list):
                    branches = value["anyOf"]
                    ref_branch = next((b for b in branches if "$ref" in b), None)
                    null_branch = next((b for b in branches if b.get("type") == "null"), None)
                    if ref_branch is not None and null_branch is not None and len(branches) == 2:
                        target = resolve(ref_branch["$ref"])
                        merged = dict(target)
                        merged["type"] = [merged.get("type", "object"), "null"]
                        for extra_key in ("default", "description"):
                            if extra_key in value:
                                merged[extra_key] = value[extra_key]
                        node[key] = merged
                        continue
                rewrite(value)
        elif isinstance(node, list):
            for item in node:
                rewrite(item)

    rewrite(schema.get("properties", {}))
    _prune_unreferenced_defs(schema)


def _prune_unreferenced_defs(schema: dict) -> None:
    """Drop `$defs` entries no longer reachable from `properties` after inlining.

    Avoids paying prompt tokens twice for the same object schema (once inlined into the
    optional field, once still sitting in `$defs` unused) -- see rule 15b/quota
    accounting in ADR-0052-adjacent Part A work. Reachability is transitive: a kept def
    may itself `$ref` another def (e.g. AbstentionStatus -> StageAbstention).
    """
    defs = schema.get("$defs", {})
    if not defs:
        return
    reachable: set[str] = set()

    def visit(node: object) -> None:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref[len("#/$defs/"):]
                if name not in reachable:
                    reachable.add(name)
                    visit(defs.get(name, {}))
            for v in node.values():
                visit(v)
        elif isinstance(node, list):
            for v in node:
                visit(v)

    visit(schema.get("properties", {}))
    for name in list(defs.keys()):
        if name not in reachable:
            del defs[name]


#: Fields excluded from the generic default-based strip below despite carrying an
#: explicit Pydantic `default` -- see _strip_post_hoc_fields's docstring for why
#: `declared_attribution` is not like the other 6 (ADR-0057 Phase 3).
_NEVER_STRIP_DESPITE_DEFAULT = frozenset({"declared_attribution"})


def _strip_post_hoc_fields(schema: dict, model_cls: type[BaseModel]) -> None:
    """Remove top-level properties whose Pydantic field carries an explicit `default`
    (not `default_factory`) from the wire schema entirely -- Groq's `strict: true` mode
    has no notion of an optional property (`_force_strict_schema_requirements` above
    forces `required` to equal every remaining key in `properties`), so the only way to
    stop demanding a field from the model is to never offer it as a schema slot at all.

    2026-09-03 (ADR-0054/0055): root cause of the early-termination defect measured
    identically across both bake-off arms. All 9 examined failures were missing a
    subset of exactly these 7 fields -- resolution_bucket, resolution_confidence_pct,
    resolution_interval_conformal, grounding, grounding_status, declared_attribution,
    abstention_status -- every one of which is either overwritten post-hoc by
    triage_with_metadata/app.py regardless of what the model emits, or already
    null-tolerant by design (declared_attribution's tolerant_attribution validator
    below treats a missing/malformed value as a compliance failure, never a request
    failure). Forcing them into `required` asked the model to spend generation budget
    (and risk a 400) on values nothing downstream consumes.

    2026-09-04 (ADR-0057 Phase 3): `declared_attribution` is carved back OUT of this
    strip (`_NEVER_STRIP_DESPITE_DEFAULT`), restoring it to `properties`. It was grouped
    with the other 6 by the generic default-vs-default_factory heuristic, but it is not
    like them -- `default=None` here means "safe to parse as absent," a Pydantic/product
    concern, not "the model has nothing to contribute." Unlike the other 6 (fixed values
    the app overwrites post-hoc or never asks the model to derive), declared_attribution
    is real, LLM-elicited signal (ADR-0020: component-override reasoning + citation
    lists) -- the model is the only source for it. Restored as an explicit carve-out,
    not by changing its Pydantic default (which would also weaken its parsing-safety
    contract), and not by weakening the general mechanism for the other 6, which stays
    exactly as ADR-0055 designed it.

    `default_factory` fields (e.g. `similar_issues: list = Field(default_factory=list)`)
    are deliberately NOT stripped -- that mechanism means "the model should try, an
    empty result is an acceptable fallback", a different semantic from "a fixed/derived
    value the model can't affect either way". `similar_issues` carries real
    model-derived signal and was present in every one of the 9 examined failures,
    never among the missing fields -- confirmed empirically, not assumed.

    Only inspects `model_cls`'s own top-level fields -- nested $defs (SimilarIssue
    etc.) are untouched. Run this BEFORE `_inline_nullable_object_refs` so any
    now-orphaned $defs (ConformalIntervalResult, GroundingAttribution, GroundingStatus,
    DeclaredAttribution, AbstentionStatus, StageAbstention) get pruned by that
    function's existing reachability pass rather than needing a second one here.
    """
    from pydantic_core import PydanticUndefined

    properties = schema.get("properties")
    if not properties:
        return
    for name, field_info in model_cls.model_fields.items():
        if name in _NEVER_STRIP_DESPITE_DEFAULT:
            continue
        if field_info.default is not PydanticUndefined and name in properties:
            del properties[name]


def _build_triage_plan_response_format() -> dict:
    """Groq response_format payload for native strict schema-constrained decoding.

    TriagePlan itself intentionally does NOT have extra="forbid" (app.py attaches
    _request_id/_llm_status/etc. to the response after synthesis), but the JSON SCHEMA
    sent to Groq for constrained decoding still needs additionalProperties:false
    everywhere per Groq's requirement -- that's a property of the wire schema, not of the
    Python class's own validation behavior, so patching the schema dict here doesn't
    conflict with leaving the class itself permissive.
    """
    schema = TriagePlan.model_json_schema()
    _strip_post_hoc_fields(schema, TriagePlan)
    _inline_nullable_object_refs(schema)
    _force_strict_schema_requirements(schema)
    return {
        "type": "json_schema",
        "json_schema": {"name": "TriagePlan", "schema": schema, "strict": True},
    }


_TRIAGE_PLAN_RESPONSE_FORMAT = _build_triage_plan_response_format()


def _with_field_last(response_format: dict, field: str) -> dict:
    """The same strict schema with one top-level field moved to the end."""
    out = copy.deepcopy(response_format)
    schema = out["json_schema"]["schema"]
    schema["properties"][field] = schema["properties"].pop(field)
    schema["required"] = [f for f in schema["required"] if f != field] + [field]
    return out


#: gpt-oss-20b tends to end its answer after the suggested_next_steps list even in strict mode,
#: which dropped the two fields behind it (8 of 24 probe answers). With the list last, stopping
#: there leaves a complete answer (docs/FALLBACK_SCHEMA_ORDER_PREREG_2026-12.md).
_RESPONSE_FORMAT_BY_MODEL = {
    TRIAGE_FALLBACK_MODEL: _with_field_last(_TRIAGE_PLAN_RESPONSE_FORMAT, "suggested_next_steps")
}


# ---------------------------------------------------------------------------
# Prompt-token budget guard (2026-08-28, Part A/B)
#
# Live-measured against the full 64-issue eval set (tiktoken cl100k, offline, zero quota
# cost): with the schema-cut prompt (Part A) and a FIXED max_tokens=2048, 57/64 issues
# (89.1%) would be rejected outright by Groq's TPM preflight (413, prompt + max_tokens +
# _PROMPT_SIZE_SAFETY_MARGIN > 8000) at the current margin=200 -- not a rare tail case, a
# large majority. (Corrected 2026-08-29: the number first recorded here, 13/64, applied
# the 8000 ceiling against prompt+max_tokens alone and silently dropped the safety margin
# defined below from that same comparison -- see test_documented_413_rate_matches_guard_
# formula in tests/test_token_budget_guard.py, which pins this figure against the guard's
# actual formula so it cannot drift from the code silently again. Updated again same day
# 37/64->57/64 when the margin itself moved 100->200, see _PROMPT_SIZE_SAFETY_MARGIN's
# docstring below for why.) A fixed max_tokens cannot be
# set safely without either capping it so low that normal completions truncate
# (finish_reason=length, a hard error since PR #113's TruncatedCompletionError) or leaving
# it high enough to 413 on longer issues. The fix is a per-request budget computed from the
# ACTUAL measured prompt size.
# ---------------------------------------------------------------------------

_GROQ_TPM_LIMIT = 8000

# Fit against 5 live-verified gpt-oss-20b calls under the CURRENT (schema-cut) attribution
# prompt (2026-08-28). NOT a universal tokenizer-efficiency constant: an earlier ratio
# (1.446) fit against the OLD schema-embedded prompt under-predicted THIS prompt's real
# tokens by ~172 tokens once the content mix changed (less JSON-schema text, more prose) --
# tiktoken's cl100k_base tokenizes schema-heavy JSON and natural-language prose at
# different relative efficiency than gpt-oss's real tokenizer does. Re-derive this ratio
# from fresh live samples whenever SYSTEM_PROMPT_PROSE/_SCHEMA_BLOCK/few-shot content
# changes -- it is a property of the current prompt's content mix, not a constant.
_CL100K_TO_REAL_RATIO = 1.4896

# 2026-08-29 (Part A2 extreme-point calibration + Part D validation): the original 100
# was fit purely on interpolation error (LOO <=4.2 tokens, n=5 near-identical mid-length
# samples, cl100k 3957-3974) and never tested against real extrapolation. Two live
# extreme-point calls against gpt-oss-20b (k8s #14054, the shortest eval-set prompt, and
# #13435, the longest) measured real out-of-sample error of +88 tokens (under-predicted,
# short end) and -74 tokens (over-predicted, long end) -- ~21x the interpolation error,
# and #14054's +88 alone would already have consumed 88% of the old 100-token margin.
# Separately and independently, the FIRST live Part D screen call against a different
# tokenizer family (qwen/qwen3.6-27b, same prompt shape as gpt-oss) hit a real 413 at
# margin=100 ("Requested 8073" vs the 8000 TPM ceiling, 73 tokens over) -- direct proof
# this ratio does not generalize across tokenizers, not just across prompt lengths within
# one model. 200 covers the largest single observed error (88) with >2x headroom and
# would have prevented the qwen 413 (8073 - 100 additional margin = 7973, under 8000).
# Still cheap: worst case in the 64-issue eval set leaves >1,600 completion tokens after
# this margin -- see _MIN_VIABLE_COMPLETION_TOKENS below. Re-derive per-model if a model
# whose tokenizer is not gpt-oss-family becomes the shipped default (gpt-oss-20b and
# gpt-oss-120b were confirmed, this session, to share identical real prompt_tokens for
# the same input -- same tokenizer family, only the 4th bake-off arm's tokenizer diverged).
_PROMPT_SIZE_SAFETY_MARGIN = 200

# Below this, a completion is unlikely to hold a complete, valid TriagePlan JSON. The
# smallest real completion observed in this session's live testing was 1,031 tokens (n=8,
# gpt-oss-20b, real issues) -- 800 sits below every observed sample with room to spare,
# without writing off most of the observed range as "too risky to attempt."
_MIN_VIABLE_COMPLETION_TOKENS = 800

_cl100k_encoding = None  # lazy -- avoid the tiktoken import cost for callers that never hit this


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    """Pre-call estimate of what Groq will report as prompt_tokens for `messages`.

    tiktoken's cl100k_base is a PROXY for gpt-oss's real tokenizer, not the real thing --
    see _CL100K_TO_REAL_RATIO's docstring for the observed calibration error and why the
    ratio is prompt-shape-specific rather than universal.
    """
    global _cl100k_encoding
    if _cl100k_encoding is None:
        import tiktoken

        _cl100k_encoding = tiktoken.get_encoding("cl100k_base")
    raw = sum(len(_cl100k_encoding.encode(m["content"])) for m in messages)
    return round(raw * _CL100K_TO_REAL_RATIO)


# ---------------------------------------------------------------------------
# Main assistant class
# ---------------------------------------------------------------------------


class TriageMetadata(dict):
    """Per-request metadata dict; `retrieval_top5` rides along as an attribute (not a key)."""

    retrieval_top5: list[dict] | None = None


class TriageAssistant:
    """Orchestrates Systems 1–3 and calls an LLM to produce a TriagePlan.

    Usage:
        assistant = TriageAssistant(
            repo="microsoft/vscode",
            classifier=tfidf_clf,
            detector=dup_detector,
            predictor=resolution_predictor,
            train_df=train_df,
        )
        plan = assistant.triage(issue_row)
    """

    # Class-level default so tests that build an assistant via __new__ (no __init__) stay off.
    classifier_decides_component: bool = False
    # Phase 3b flag 1: None (class default, and whenever the flag is off or the artifact is
    # missing) leaves priority entirely to the LLM, byte-identical to before.
    priority_model: PriorityModel | None = None
    # Phase 3b flag 2: None (class default, flag off, artifact missing, or non-k8s) leaves the
    # prompt without an evidence block.
    resolution_evidence: ResolutionEvidence | None = None
    # D99.2: False (class default, flag off) keeps the prompt byte-identical.
    prompt_score_shares: bool = False

    def __init__(
        self,
        repo: str,
        classifier,
        detector,
        predictor,
        train_df: pd.DataFrame,
        groq_api_key: str | None = None,
        model: str = TRIAGE_MODEL,
        temperature: float = 0.0,
        # 2026-08-29: was a bare 1024 with no caller ever overriding it -- silently below the
        # observed real-completion range (1,031-1,919 tokens), so every completion needing more
        # than 1024 tokens truncated in production with no 413 and no visible symptom until
        # TruncatedCompletionError started raising. This constructor default is now just the
        # fallback for direct instantiation (tests, notebooks); every real call site reads
        # Settings.triage_max_tokens / TRIAGE_MAX_TOKENS instead (see config.py), so the
        # effective value is always visible and overridable, not buried here again.
        max_tokens: int = 2048,
        seed: int = 42,
        cache=None,
        use_structured_output: bool = True,
        enable_validated_override_rescue: bool = False,
        artifact_hashes: dict[str, str] | None = None,
        conformal_adjustment: dict | None = None,
        # Total wall-clock budget for the LLM stage of one request (all retries and backoff
        # included). None = unbounded (recorder, eval, scripts: they want patience). The API
        # loader sets it (TRIAGE_LLM_TIME_BUDGET_S, default 15 s: ~5x the 2.8-3.1 s unthrottled
        # stage-4 median measured 2026-10-11) so a rate limit degrades instead of stalling.
        llm_time_budget_s: float | None = None,
        # Phase 3a (spec-quality-push.md sec. 5): serve the classifier's top-1 unless the LLM
        # validly overrides within top-3. Off by default: behaviour is unchanged when off.
        classifier_decides_component: bool = False,
        # Phase 3b flag 1 (docs/QP3B_DESIGN_2026-10.md): serve the text-only P4 priority. The
        # loader passes a model only when TRIAGE_PRIORITY_MODEL=1 and the artifact exists (k8s).
        priority_model: PriorityModel | None = None,
        # Phase 3b flag 2: fix-PR / closing-comment evidence for the top-3 neighbours in the
        # prompt. The loader passes it only when TRIAGE_RESOLUTION_EVIDENCE=1 and the artifact loads.
        resolution_evidence: ResolutionEvidence | None = None,
        # G3 / ADR-0074: serve SERVED_CONSTANT_RESOLUTION for a repo listed there (k8s). The loader
        # sets it only when TRIAGE_K8S_RECENT_MEDIAN=1. Off: behaviour is unchanged.
        serve_recent_median: bool = False,
        # D97.3: the model called when `model` returns a 429. The loader sets it only when
        # TRIAGE_RATE_LIMIT_FALLBACK=1. None (recorder, eval, scripts): never switch models.
        fallback_model: str | None = None,
        # D99.2: describe the classifier's scores as shares that sum to 1. Only applies to a
        # classifier with scores_sum_to_one. The loader sets it only when
        # TRIAGE_PROMPT_SCORE_SHARES=1. Off: the prompt is unchanged.
        prompt_score_shares: bool = False,
    ) -> None:
        self.repo = repo
        self.classifier_decides_component = classifier_decides_component
        self.priority_model = priority_model
        self.resolution_evidence = resolution_evidence
        self.serve_recent_median = serve_recent_median
        self.fallback_model = fallback_model
        self.prompt_score_shares = prompt_score_shares
        self.llm_time_budget_s = llm_time_budget_s
        # CQR store entry for this repo (loader._load_conformal_adjustments). When present the
        # served interval is the conformal one BEFORE synthesis (ADR-0059 addendum 2026-10-09):
        # the prompt, the plan's interval fields and the API's conformal interval then carry the
        # same numbers. None (tests, scripts, store missing) keeps the raw model interval.
        self.conformal_adjustment = conformal_adjustment
        self.classifier = classifier
        self.detector = detector
        self.predictor = predictor
        self.train_df = train_df
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self._cache = cache  # LLMCache | None
        # 2026-08-28: Groq native strict JSON-schema output as the primary mechanism,
        # regex-extract retained as fallback only (see _groq_completion). Constructor flag
        # (not a module constant) so tests/eval scripts can force the legacy path.
        self.use_structured_output = use_structured_output
        # 2026-08-28 (Part E2): disabled by default -- see grounding.py's
        # verify_override_reason_grounded for why the prior self-certifying version
        # (never merged) was unsound. A caller opts in deliberately, per request.
        self.enable_validated_override_rescue = enable_validated_override_rescue
        # ADR-0059: SHA-256 of this assistant's own classifier/predictor/retrieval-index/
        # conformal-store artifacts (eval/artifact_fingerprint.py), stamped onto cassette
        # entries at recording time so a cassette entry records which artifacts produced its
        # prompt, not just what the prompt said. None in production (LLMCache has no
        # set_provenance to call) and for any caller that doesn't pass it explicitly.
        self._artifact_hashes = artifact_hashes

        key = groq_api_key or os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise OSError(
                "GROQ_API_KEY not set. Export it or pass groq_api_key= to TriageAssistant."
            )
        self._groq_key = key

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def triage(self, issue: pd.Series) -> TriagePlan:
        """Produce a TriagePlan for a single issue row."""
        t0 = time.perf_counter()
        signals = self._collect_signals(issue)
        plan, raw = self._call_llm(signals)
        elapsed = time.perf_counter() - t0
        logger.info("[%s] Triaged #%s in %.2fs", self.repo, issue.get("number", "?"), elapsed)
        return plan

    def triage_with_metadata(self, issue: pd.Series) -> tuple[TriagePlan, dict]:
        """Like triage() but also returns per-system timing and token usage."""
        t0 = time.perf_counter()
        signals = self._collect_signals(issue)
        plan, raw, usage, llm_status, cache_hit = self._call_llm_verbose(signals)
        # Write back bucket-classifier output — the LLM prompt excludes these by default
        # (TRIAGE_PROMPT_INCLUDE_BUCKET off), so without this the Pydantic field default
        # (33.0) is returned for every request regardless of repo. See ADR-0009.
        plan.resolution_confidence_pct = signals["resolution_conf_pct"]
        plan.resolution_bucket = signals["resolution_bucket"]

        retrieved_numbers = {s["number"] for s in signals["similar_raw"]}
        decision = None
        if self.classifier_decides_component:
            decision = self._decide_component(plan, signals, issue, retrieved_numbers)
        priority = None
        if self.priority_model is not None:
            priority = self._decide_priority(plan, signals, llm_status)

        # Grounding: reconstruction of what the LLM already emitted (component + similar-issue
        # refs), not new attribution elicited from a prompt change — the synthesis prompt is
        # unchanged this iteration. See ADR-0015.
        plan.grounding = GroundingAttribution(
            component_source=plan.predicted_component,
            similar_issue_refs=[s.number for s in plan.similar_issues],
        )
        resolved = compute_grounding_status(
            plan,
            signals["classifier_top3"],
            retrieved_numbers,
            enable_validated_override_rescue=self.enable_validated_override_rescue,
            issue_title=str(issue.get("title", "")),
            issue_body=str(issue.get("body_clean", "")),
        )
        plan.grounding_status = GroundingStatus(
            component_grounded=resolved.component_grounded,
            component_reason=resolved.component_reason,
            similar_issue_refs=resolved.similar_issue_refs,
            ungrounded_refs=resolved.ungrounded_refs,
            all_grounded=resolved.all_grounded,
        )
        elapsed = time.perf_counter() - t0

        t_llm = max(
            0.0,
            elapsed - signals["_t_classify"] - signals["_t_retrieve"] - signals["_t_predict"],
        )
        mid = (plan.expected_resolution_lower_days + plan.expected_resolution_upper_days) / 2.0
        answered_by = usage.get("fallback_model")  # set only when the fallback model answered
        price_in, price_out = MODEL_PRICES_PER_MTOK.get(
            answered_by or self.model,
            (TRIAGE_PRICE_PROMPT_PER_MTOK, TRIAGE_PRICE_COMPLETION_PER_MTOK),
        )

        metadata = {
            "system1_latency_ms": round(signals["_t_classify"] * 1000, 1),
            "system2_latency_ms": round(signals["_t_retrieve"] * 1000, 1),
            "system3_latency_ms": round(signals["_t_predict"] * 1000, 1),
            "system4_latency_ms": round(t_llm * 1000, 1),
            "total_latency_ms": round(elapsed * 1000, 1),
            "groq_tokens_prompt": usage.get("prompt_tokens", 0),
            "groq_tokens_completion": usage.get("completion_tokens", 0),
            # Prompt tokens Groq served from its prompt cache (None = not reported / cache hit
            # from an older cassette entry); measured in the A3 cached-token study.
            "groq_tokens_cached": usage.get("cached_tokens"),
            # Published rates of the model that answered; see model_config.py for source/date.
            "estimated_cost_usd": round(
                (
                    usage.get("prompt_tokens", 0) * price_in
                    + usage.get("completion_tokens", 0) * price_out
                )
                / 1_000_000,
                8,
            ),
            "duplicate_count": len(plan.similar_issues),
            "predicted_resolution_days_p50": round(mid, 1),
            "resolution_bucket": plan.resolution_bucket,
            "resolution_confidence_pct": plan.resolution_confidence_pct,
            # ADR-0064: the point estimate the prompt was given and where it came from.
            "resolution_point_days": signals["resolution_point_days"],
            "resolution_point_source": signals["resolution_point_source"],
            "resolution_interval_basis": signals["resolution_interval_basis"],
            "resolution_point_clamped": signals.get("resolution_point_clamped", False),
            # Request-log field (INFO access log): non-zero emb_* count, None if not applicable.
            "resolution_emb_nonzero": signals.get("resolution_emb_nonzero"),
            "resolution_emb_columns": signals.get("resolution_emb_columns"),
            "resolution_interval_conformal_applied": signals.get(
                "resolution_interval_conformal_applied", False
            ),
            "llm_status": llm_status,
            # None for every status except degraded_schema_invalid (SchemaValidationError's
            # groq_error_code, e.g. "json_validate_failed") -- surfaced for
            # record_cassettes.py's checkpoint/diagnostics, not used elsewhere.
            "groq_error_code": usage.get("groq_error_code"),
            # Short machine reason for any degraded status (e.g. rate_limited_tpd,
            # provider_unavailable, truncated); None when the LLM answered.
            "llm_status_reason": usage.get("llm_status_reason"),
            "llm_cache_hit": cache_hit,
            "classifier_top3": signals["classifier_top3"],
            # The cassette key of the synthesis call that produced this plan -- present only
            # when a cache/cassette was configured and a cache_key was actually computed
            # (absent on the token-budget-exhaustion degrade, which returns before reaching
            # cache lookup at all). record_cassettes.py threads this through to the judge
            # pass so a judge entry can be stamped with its real parent (2026-09-23,
            # judge-provenance fix).
            "synthesis_cache_key": usage.get("cache_key"),
        }
        if answered_by is not None:  # key absent otherwise: metadata stays unchanged
            metadata["fallback_model"] = answered_by
        if decision is not None:
            metadata["component_decided_by"] = decision.decided_by
            metadata["component_llm_proposal"] = decision.llm_proposal
        if priority is not None:
            metadata.update(priority)
        if self.resolution_evidence is not None:  # flag 2 active: present in every path
            metadata["evidence_neighbours"] = signals.get("resolution_evidence_neighbours", [])
        logger.info(
            "[%s] Triaged #%s in %.2fs (groq %d+%d tok, cached prompt tok: %s)",
            self.repo,
            issue.get("number", "?"),
            elapsed,
            metadata["groq_tokens_prompt"],
            metadata["groq_tokens_completion"],
            metadata["groq_tokens_cached"],
        )
        # Retriever top-5 (rank order, numbers + scores only, no issue text) for the API's
        # per-request retrieval log (G1 / D90). Carried as an attribute, not a key, so every
        # consumer that serialises or hashes the whole metadata dict is unchanged.
        metadata = TriageMetadata(metadata)
        metadata.retrieval_top5 = [
            {"number": s["number"], "score": round(float(s["score"]), 4)}
            for s in signals["similar_raw"]
        ]
        return plan, metadata

    def _decide_component(
        self, plan: TriagePlan, signals: dict, issue: pd.Series, retrieved_numbers: set[int]
    ):
        """Apply component_decision.decide_component to `plan` in place (flag on only)."""
        top3 = signals["classifier_top3"]
        d = decide_component(
            plan.predicted_component,
            top3,
            plan.declared_attribution,
            str(issue.get("title", "")),
            str(issue.get("body_clean", "")),
            retrieved_numbers,
        )
        old = plan.predicted_component
        plan.predicted_component = d.component  # classifier spelling
        if d.changed:
            # The LLM's confidence belonged to its own pick; report the classifier's instead.
            plan.component_confidence = next(
                (e["confidence"] for e in top3 if e["label"] == d.component),
                plan.component_confidence,
            )
            plan.triage_summary = repair_component_text(plan.triage_summary, old, d.component)
            plan.suggested_assignee_class = repair_component_text(
                plan.suggested_assignee_class, old, d.component
            )
            plan.suggested_next_steps = [
                repair_component_text(t, old, d.component) for t in plan.suggested_next_steps
            ]
            plan.priority_rationale = repair_component_text(
                plan.priority_rationale, old, d.component
            )
            plan.expected_resolution_summary = repair_component_text(
                plan.expected_resolution_summary, old, d.component
            )
            for s in plan.similar_issues:
                s.relevance_note = repair_component_text(s.relevance_note, old, d.component)
            # The declared attribution describes the LLM's old label; keeping it would misstate
            # the served one. Cleared (not a new field), so no plan/judge schema change.
            plan.declared_attribution = None
        return d

    def _decide_priority(self, plan: TriagePlan, signals: dict, llm_status: str) -> dict:
        """Serve the model's priority (flag on + artifact loaded); returns the metadata keys.

        The LLM's own level is kept as the proposal. Whenever the served level differs from it,
        the LLM rationale (which argued for its own level, named or not) is replaced by a
        templated one citing the model probability; when the levels agree the LLM text is kept
        (post-hoc, like Phase 3a: no prompt change). A fallback plan already carries the model
        level (see _make_fallback_plan) and has no LLM proposal.
        """
        fallback = llm_status == "parse_failure" or llm_status.startswith("degraded_")
        proposal = None if fallback else plan.priority_guess
        pm = signals.get("priority_model")
        # Prompt v3: whether the prompt told the LLM the decided level (False when the model
        # errored or the prompt was built by an older path).
        in_prompt = "priority_label" in signals.get("_prompt_extra", {})
        if pm is None:  # model errored at serve time: the LLM's priority stands
            return {
                "priority_decided_by": "llm",
                "priority_llm_proposal": proposal,
                "priority_model_proba": None,
                "priority_in_prompt": in_prompt,
                "priority_safety_net_fired": False,
            }
        fired = False
        if proposal is not None:
            plan.priority_guess = pm.label
            if proposal != pm.label:
                # Safety net: prompt v3 told the LLM to explain pm.label, yet it returned another
                # level. The served level stays the model's; counted in metadata.
                fired = True
                plan.priority_rationale = model_rationale(pm.label, pm.proba, proposal)
        return {
            "priority_decided_by": "model",
            "priority_llm_proposal": proposal,
            "priority_model_proba": pm.proba,
            "priority_in_prompt": in_prompt,
            "priority_safety_net_fired": fired,
        }

    def triage_batch(
        self, df: pd.DataFrame, delay: float = 0.5
    ) -> list[tuple[int, TriagePlan | None, str | None]]:
        """Triage a batch of issues.

        Returns list of (issue_number, plan_or_None, error_or_None).
        """
        results: list[tuple[int, TriagePlan | None, str | None]] = []
        for i, (_, row) in enumerate(df.iterrows()):
            if i > 0:
                time.sleep(delay)
            try:
                plan = self.triage(row)
                results.append((int(row["number"]), plan, None))
            except Exception as exc:
                logger.warning("Failed to triage #%s: %s", row.get("number", "?"), exc)
                results.append((int(row.get("number", -1)), None, str(exc)))
        return results

    # ------------------------------------------------------------------
    # Signal collection
    # ------------------------------------------------------------------

    def _resolution_embedding_kwargs(self, query_emb: np.ndarray | None) -> dict:
        """Extra engineer_features kwargs that compute emb_* from the retrieval query embedding.

        Returns {} (today's zero-fill path, byte-for-byte) unless this repo is in
        RESOLUTION_EMBEDDINGS_REPOS. For an enabled repo it fails soft: a missing embedding,
        a predictor without a fitted PCA, or a dimension mismatch logs a WARNING with
        structured context and returns {} rather than raising (ADR-0062).
        """
        if self.repo not in RESOLUTION_EMBEDDINGS_REPOS:
            return {}
        pca = getattr(self.predictor, "pca", None)
        reason: str | None = None
        if query_emb is None:
            reason = "no_query_embedding"
        elif pca is None:
            reason = "predictor_has_no_pca"
        else:
            # Keep the retriever's float32 as-is: it is what the offline study fed pca.transform.
            vec = np.asarray(query_emb).reshape(-1)
            n_in = getattr(pca, "n_features_in_", None)
            if n_in is None:
                reason = "pca_not_fitted"
            elif vec.shape[0] != n_in:
                reason = "embedding_dim_mismatch"
            elif not np.isfinite(vec).all():
                reason = "non_finite_embedding"
        if reason is not None:
            logger.warning(
                "Resolution embeddings unavailable, falling back to zero-filled emb_*: %s",
                reason,
                extra={
                    "repo": self.repo,
                    "reason": reason,
                    "embedding_dim": None if query_emb is None else int(np.size(query_emb)),
                    "pca_n_features_in": getattr(pca, "n_features_in_", None),
                },
            )
            return {}
        return {"embeddings": vec.reshape(1, -1), "pca": pca}

    def _naive_median_days(self) -> float | None:
        """Repo training-set median resolution time in days (cached); None if unavailable."""
        if not hasattr(self, "_naive_days_cache"):
            self._naive_days_cache = naive_median_days(self.train_df)
        return self._naive_days_cache

    def _apply_point_trust(
        self, pred_days: float, lo_days: float, hi_days: float, model_ok: bool = True
    ) -> tuple[float, float, float, str, str, bool]:
        """Apply POINT_ESTIMATE_TRUSTED (ADR-0064). Returns (point, lo, hi, source, basis, clamped).

        clamped is True when the served train median fell outside the served interval and was
        moved onto its nearest edge, so the prompt never shows a point its own interval excludes
        (k8s: the model-centred interval is kept and 5 of 2,992 test rows excluded the median).

        basis is "naive_scaled" when the interval was re-centred on the naive median, else
        "model" (the interval is still the model's Q10/Q90).

        With serve_recent_median, repos in SERVED_CONSTANT_RESOLUTION (k8s, owner decision G3) get
        a fixed point and a fixed, already CQR-calibrated interval whether or not the predictor
        ran, basis "constant_cqr".

        Trusted repos (and unlisted ones) pass through unchanged, source "model". For an
        untrusted repo the naive median replaces the point and the model's relative Q10/Q90
        width is re-centred on it (naive_scaled_interval) so the prompt's point lies inside its
        interval. If the predictor itself failed (model_ok False) the fixed fallback interval is
        kept. If the naive median cannot be computed the model output is served with a WARNING:
        a request must never fail here.
        """
        constant = SERVED_CONSTANT_RESOLUTION.get(repo_slug(self.repo))
        if self.serve_recent_median and constant is not None:
            return (*constant, POINT_SOURCE_TRAIN_MEDIAN, INTERVAL_BASIS_CONSTANT_CQR, False)
        if POINT_ESTIMATE_TRUSTED.get(repo_slug(self.repo), True):
            return pred_days, lo_days, hi_days, "model", "model", False
        naive = self._naive_median_days()
        if naive is None:
            logger.warning(
                "Naive median unavailable for untrusted point estimate, serving the model output",
                extra={"repo": self.repo, "reason": "no_train_median"},
            )
            return pred_days, lo_days, hi_days, "model", "model", False
        if model_ok and INTERVAL_RECENTRED.get(repo_slug(self.repo), True):
            scaled = naive_scaled_interval(naive, pred_days, lo_days, hi_days)
            if scaled is not None:
                return naive, scaled[0], scaled[1], POINT_SOURCE_TRAIN_MEDIAN, "naive_scaled", False
            logger.warning(
                "Naive-scaled interval not computable, keeping the model interval",
                extra={"repo": self.repo, "reason": "degenerate_model_point"},
            )
        point = min(max(naive, lo_days), hi_days)
        return point, lo_days, hi_days, POINT_SOURCE_TRAIN_MEDIAN, "model", point != naive

    def _apply_conformal(
        self, point: float, lo_days: float, hi_days: float, model_ok: bool
    ) -> tuple[float, float, float, bool, bool]:
        """Widen (or narrow) the interval by the CQR adjustment, as api/app.py used to do after
        synthesis. Returns (point, lo, hi, applied, clamped).

        Skipped (applied False) when no adjustment exists for the repo or the predictor failed:
        the fixed fallback interval is not a model quantile interval, so Q does not belong on it.
        The point is re-clamped into the adjusted interval, because a negative Q (k8s v2) can
        shrink the interval past a median that sat just inside the raw one.
        """
        adj = self.conformal_adjustment
        if not adj or not model_ok:
            return point, lo_days, hi_days, False, False
        q_days = float(adj["q_adjustment_hours"]) / 24.0
        new_lo, new_hi = max(0.0, lo_days - q_days), hi_days + q_days
        if new_hi < new_lo:  # an extreme negative Q on a narrow interval: keep the raw one
            return point, lo_days, hi_days, False, False
        clamped_point = min(max(point, new_lo), new_hi)
        return clamped_point, new_lo, new_hi, True, clamped_point != point

    def _score_shares(self) -> bool:
        """Whether this assistant's prompt describes the classifier's scores as shares (D99.2).

        Never with the legacy prompt: its frozen system text and examples call them independent."""
        from triage_iq.prompts.triage_prompt import attribution_prompt_enabled

        return (
            self.prompt_score_shares
            and getattr(self.classifier, "scores_sum_to_one", False) is True
            and attribution_prompt_enabled()
        )

    def _collect_signals(self, issue: pd.Series) -> dict:
        from triage_iq.prompts.triage_prompt import build_triage_prompt

        title = str(issue.get("title", ""))
        body = str(issue.get("body_clean", issue.get("body", "")))
        text = f"{title}. {body}"

        # System 1: TF-IDF top-3 (calibrated probabilities when calibrator is present)
        t1 = time.perf_counter()
        try:
            clf_text = text
            if getattr(self.classifier, "uses_raw_body_text", False) is True:
                # family_v2 was trained on title + raw body[:4000]; body_raw is set only when
                # TRIAGE_CLEAN_REQUEST_BODY cleans body_clean, else body_clean is the raw body.
                clf_text = self.classifier.serving_text(title, str(issue.get("body_raw", body)))
            proba = self.classifier.predict_proba_calibrated(pd.Series([clf_text]))
            classes = self.classifier.classes_()
            top_idx = np.argsort(proba[0])[::-1][:3]
            classifier_top3 = [
                {"label": classes[i], "confidence": float(proba[0][i])} for i in top_idx
            ]
        except Exception as e:
            logger.warning("Classifier failed: %s", e)
            classifier_top3 = [{"label": "unknown", "confidence": 0.0}]
        t_classify = time.perf_counter() - t1

        # System 2: BGE top-5 similar
        t2 = time.perf_counter()
        query_emb: np.ndarray | None = None
        try:
            num = int(issue.get("number", -1))
            exclude = num if num > 0 else None
            # No issue_number: exclude the query itself if it is an exact copy of an indexed
            # issue (see SimilarIssueRetriever.match_indexed_issue). The eval harness's frozen
            # retriever has no such method, so eval/cassette behaviour is unchanged.
            if exclude is None and hasattr(self.detector, "match_indexed_issue"):
                exclude = self.detector.match_indexed_issue(
                    str(issue.get("title", "")), str(issue.get("body_clean", ""))
                )
            # Created-before filter (serving, non-strict): only when the request carries a
            # created_at. api/app.py defaults it to now, so for a new issue every indexed
            # neighbour is older and this is a no-op; it bites on backfill/replay calls with a
            # past created_at. Undated neighbours/indexes are kept (see SimilarIssueRetriever).
            # Passed only when present so detectors without the kwarg (eval's frozen retriever
            # accepts and ignores it) keep working for dateless callers.
            retr_kwargs: dict = {}
            q_created = issue.get("created_at")
            if q_created is not None and not pd.isna(q_created):
                from triage_iq.models.similar_issues import to_utc_datetime64

                # An unparseable created_at must not empty the neighbours via the except below:
                # serving drops the filter for that request instead (fail open here, as for
                # undated indexes; the strict eval/recording paths raise elsewhere).
                try:
                    to_utc_datetime64(q_created)
                    retr_kwargs["created_before"] = q_created
                except (ValueError, TypeError):
                    logger.warning("created_at %r unparseable; created-before filter skipped", q_created)
            if self.repo in RESOLUTION_EMBEDDINGS_REPOS and hasattr(
                self.detector, "retrieve_with_embedding"
            ):
                # Same single encode as retrieve(); the vector is reused by System 3 (ADR-0062).
                similar_raw, query_emb = self.detector.retrieve_with_embedding(
                    text, k=5, exclude_number=exclude, **retr_kwargs
                )
            else:
                similar_raw = self.detector.retrieve(
                    text, k=5, exclude_number=exclude, **retr_kwargs
                )
        except Exception as e:
            logger.warning("Retrieval failed: %s", e)
            similar_raw = []
            query_emb = None
        t_retrieve = time.perf_counter() - t2

        # System 3: resolution prediction (float + bucket)
        t3 = time.perf_counter()
        # Positive proof that emb_* were computed (not zero-filled) for repos that use them:
        # None = repo does not use embeddings or the predictor did not run.
        emb_nonzero: int | None = None
        emb_columns: int | None = None
        try:
            from triage_iq.models.resolution import engineer_features

            issue_df = pd.DataFrame([issue])
            # Gold parquet uses "gold_component" — remap for engineer_features
            if "gold_component" in issue_df.columns and "component" not in issue_df.columns:
                issue_df = issue_df.rename(columns={"gold_component": "component", "gold_priority": "priority"})
            emb_kwargs = self._resolution_embedding_kwargs(query_emb)
            feats, _ = engineer_features(issue_df, train_df=self.train_df, **emb_kwargs)
            # Align columns to what the model expects
            for col in self.predictor.feature_names:
                if col not in feats.columns:
                    feats[col] = 0.0
            feats = feats[self.predictor.feature_names]
            if emb_kwargs:
                emb_cols = [c for c in feats.columns if c.startswith("emb_")]
                emb_columns = len(emb_cols)
                emb_nonzero = int(np.count_nonzero(feats[emb_cols].to_numpy()))
                logger.info(
                    "Resolution embeddings active: %d/%d emb_* features non-zero",
                    emb_nonzero, emb_columns,
                    extra={"repo": self.repo, "emb_nonzero": emb_nonzero, "emb_columns": emb_columns},
                )

            # Float output → drives LLM prompt (empirically better than bucket-only)
            pred_hrs = self.predictor.predict(feats)[0]
            lo_hrs, hi_hrs = self.predictor.predict_intervals(feats)
            pred_days = pred_hrs / 24.0
            lo_days = float(lo_hrs[0]) / 24.0
            hi_days = float(hi_hrs[0]) / 24.0

            # Bucket output → supplemental API field (not in LLM prompt)
            buckets, confs = self.predictor.predict_bucket(feats)
            resolution_bucket   = buckets[0]
            resolution_conf_pct = round(float(confs[0]) * 100, 1)
            predictor_ok = True
        except Exception as e:
            logger.warning("Resolution predictor failed: %s", e)
            predictor_ok = False
            pred_days, lo_days, hi_days = 7.0, 1.0, 30.0
            resolution_bucket, resolution_conf_pct = "days", 33.0
        # Raw model outputs, kept for diagnostics/eval before any trust override (ADR-0064).
        model_point_days, model_lo_days, model_hi_days = pred_days, lo_days, hi_days
        pred_days, lo_days, hi_days, point_source, interval_basis, point_clamped = (
            self._apply_point_trust(
                pred_days, lo_days, hi_days, model_ok=predictor_ok
            )
        )
        raw_lo_days, raw_hi_days = lo_days, hi_days  # the point-trust interval, before CQR
        if interval_basis == INTERVAL_BASIS_CONSTANT_CQR:
            # The constant interval already carries its own CQR adjustment (G3): do not add v2's Q.
            conformal_applied, conformal_clamped = True, False
        else:
            pred_days, lo_days, hi_days, conformal_applied, conformal_clamped = (
                self._apply_conformal(pred_days, lo_days, hi_days, model_ok=predictor_ok)
            )
        point_clamped = point_clamped or conformal_clamped
        t_predict = time.perf_counter() - t3

        # Config C: include bucket in prompt when TRIAGE_PROMPT_INCLUDE_BUCKET=1
        _include_bucket = os.environ.get("TRIAGE_PROMPT_INCLUDE_BUCKET") == "1"

        # Prompt v3 (docs/QP3B_DESIGN_2026-10.md). prompt_extra stays empty with both flags off,
        # so the prompt is byte-identical to v2 (C1).
        prompt_extra: dict = {"score_shares": True} if self._score_shares() else {}
        priority_pred = None
        if self.priority_model is not None:
            try:
                # P4 was trained on raw text: body_raw (set only when TRIAGE_CLEAN_REQUEST_BODY
                # cleans body_clean) wins; otherwise body_clean already is the raw body.
                priority_body = str(issue.get("body_raw", body))
                priority_pred = self.priority_model.predict(title, priority_body)
            except Exception as e:
                logger.warning("Priority model failed, LLM priority stands: %s", e)
            else:
                prompt_extra["priority_label"] = priority_pred.label
                prompt_extra["priority_proba"] = priority_pred.proba
        evidence_numbers: list[int] | None = None
        if self.resolution_evidence is not None:
            # As-of filter: only evidence dated strictly before the query's creation. In production
            # the request's created_at defaults to now (api/app.py), so this is a no-op there
            # (every indexed neighbour's evidence already exists); in eval/replay it is the eval
            # row's created_at, which closes the leak of post-query fixes/comments into the prompt.
            as_of = issue.get("created_at")
            if as_of is None or pd.isna(as_of):  # no creation time: treat the query as "now"
                as_of = pd.Timestamp.now(tz="UTC")
            evidence_block, evidence_numbers = self.resolution_evidence.block_for(
                similar_raw, as_of
            )
            if evidence_block:
                prompt_extra["evidence_block"] = evidence_block

        prompt = build_triage_prompt(
            issue_title=title,
            issue_body=body,
            classifier_top3=classifier_top3,
            similar_issues=similar_raw,
            resolution_point_days=pred_days,
            resolution_lower_days=lo_days,
            resolution_upper_days=hi_days,
            repo=self.repo,
            resolution_bucket=resolution_bucket if _include_bucket else None,
            resolution_confidence_pct=resolution_conf_pct if _include_bucket else None,
            resolution_point_source=point_source,
            interval_calibrated=conformal_applied,
            **prompt_extra,
        )
        signals = {
            "prompt": prompt,
            "classifier_top3": classifier_top3,
            "similar_raw": similar_raw,
            "pred_days": pred_days,
            "lo_days": lo_days,
            "hi_days": hi_days,
            "resolution_point_days": pred_days,
            "resolution_point_source": point_source,
            "resolution_interval_basis": interval_basis,
            "resolution_point_clamped": point_clamped,
            "resolution_interval_conformal_applied": conformal_applied,
            "resolution_emb_nonzero": emb_nonzero,
            "resolution_emb_columns": emb_columns,
            "raw_lo_days": raw_lo_days,
            "raw_hi_days": raw_hi_days,
            "model_point_days": model_point_days,
            "model_lo_days": model_lo_days,
            "model_hi_days": model_hi_days,
            "resolution_bucket": resolution_bucket,
            "resolution_conf_pct": resolution_conf_pct,
            "_t_classify": t_classify,
            "_t_retrieve": t_retrieve,
            "_t_predict": t_predict,
            # Raw fields needed to rebuild "prompt" with a shorter body preview if the
            # token-budget guard (Part B) finds the default 800-char preview doesn't fit.
            "_title": title,
            "_body": body,
            "_include_bucket": _include_bucket,
            "_number": issue.get("number", "?"),
        }
        if self.priority_model is not None:  # key absent when off: signals stay unchanged
            signals["priority_model"] = priority_pred  # None when the model errored at serve time
        if prompt_extra:  # absent when both flags are off (or nothing to say): signals unchanged
            signals["_prompt_extra"] = prompt_extra
        if evidence_numbers is not None:  # present whenever flag 2 is active, even if empty
            signals["resolution_evidence_neighbours"] = evidence_numbers
        return signals

    # ------------------------------------------------------------------
    # LLM call + parsing
    # ------------------------------------------------------------------

    def _call_llm(self, signals: dict) -> tuple[TriagePlan, str]:
        plan, raw, _, _, _ = self._call_llm_verbose(signals)
        return plan, raw

    @staticmethod
    def _build_retry_messages(messages: list[dict], raw: str) -> list[dict]:
        return [
            *messages,
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. "
                    "Respond with ONLY valid JSON. No preamble, no markdown fences, no trailing commas."
                ),
            },
        ]

    def _tag_cache_provenance(self, cache, key: str) -> None:
        """Stamp this assistant's artifact_hashes onto a just-written cassette entry, if the
        cache supports it (ADR-0059). Silent no-op for production LLMCache (no
        set_provenance method) and whenever artifact_hashes wasn't supplied.

        getattr(..., None), not self._artifact_hashes directly: several existing tests build
        a TriageAssistant via __new__ (bypassing __init__) and hand-set only the attributes
        they need -- same reason self._cache is read via getattr elsewhere in this method's
        caller, not assumed present."""
        artifact_hashes = getattr(self, "_artifact_hashes", None)
        if artifact_hashes and hasattr(cache, "set_provenance"):
            cache.set_provenance(key, artifact_hashes)

    def _call_llm_verbose(self, signals: dict) -> tuple[TriagePlan, str, dict, str, bool]:
        """Return (plan, raw, usage, llm_status, cache_hit)."""
        from triage_iq.prompts.triage_prompt import (
            SYSTEM_PROMPT,
            SYSTEM_PROMPT_LEGACY,
            SYSTEM_PROMPT_SHARES,
            attribution_prompt_enabled,
            build_few_shot_examples_legacy,
            build_triage_prompt,
            prompt_prefix,
        )

        # ADR-0020: attribution prompt ON by default since 2026-09-23 (was opt-in) -- the eval
        # cassette and baseline are recorded with it on, so prod must run the same config.
        # See attribution_prompt_enabled() for the reasoning and the parity test that pins it.
        _include_attribution = attribution_prompt_enabled()
        if _include_attribution:
            # 2026-08-28 (Part A): the JSON schema description is redundant prompt text when
            # native structured output is active -- Groq's response_format enforces it
            # structurally. Omit it from the prompt in that case; _groq_completion re-adds it
            # if structured output gets disabled mid-call (schema rejection fallback), since
            # the regex-extract path has no structural enforcement of its own.
            shares = self._score_shares()
            system_prompt, few_shots = prompt_prefix(shares)
            if not self.use_structured_output:
                system_prompt = SYSTEM_PROMPT_SHARES if shares else SYSTEM_PROMPT
        else:
            system_prompt = SYSTEM_PROMPT_LEGACY
            few_shots = build_few_shot_examples_legacy()

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(few_shots)
        messages.append({"role": "user", "content": signals["prompt"]})

        # --- Part B: per-request token-budget guard --------------------------------
        # Compute how much completion budget is actually available under Groq's 8,000
        # TPM ceiling for THIS request's measured prompt size, instead of sending a
        # fixed self.max_tokens that either 413s on long prompts or truncates
        # completions on short ones (live-measured: 57/64 eval-set issues would 413 at
        # a fixed max_tokens=2048 -- see _GROQ_TPM_LIMIT's module-level comment).
        estimated_prompt_tokens = _estimate_prompt_tokens(messages)
        dynamic_max_tokens = min(
            self.max_tokens,
            _GROQ_TPM_LIMIT - estimated_prompt_tokens - _PROMPT_SIZE_SAFETY_MARGIN,
        )

        if dynamic_max_tokens < _MIN_VIABLE_COMPLETION_TOKENS:
            # The prompt alone leaves too little room for a usable completion even
            # after shrinking the ask -- shrink the input instead. Issue-body preview
            # first: it's already a lossy 800-char preview (build_triage_prompt), so
            # cutting it further is a smaller marginal loss than cutting retrieved-issue
            # text, which declared_attribution citations depend on directly -- losing
            # that risks the model citing issues it can no longer see, undermining
            # grounding rather than just losing scene-setting context.
            for max_body_chars in (400, 200, 100, 0):
                logger.warning(
                    "Prompt too large for #%s (est. %d prompt tokens leaves only %d "
                    "completion tokens, floor %d) — truncating issue body to %d chars.",
                    signals.get("_number", "?"), estimated_prompt_tokens,
                    dynamic_max_tokens, _MIN_VIABLE_COMPLETION_TOKENS, max_body_chars,
                )
                shorter_prompt = build_triage_prompt(
                    issue_title=signals["_title"],
                    issue_body=signals["_body"],
                    classifier_top3=signals["classifier_top3"],
                    similar_issues=signals["similar_raw"],
                    resolution_point_days=signals["pred_days"],
                    resolution_lower_days=signals["lo_days"],
                    resolution_upper_days=signals["hi_days"],
                    repo=self.repo,
                    resolution_point_source=signals.get("resolution_point_source", "model"),
                    interval_calibrated=signals.get("resolution_interval_conformal_applied", False),
                    resolution_bucket=(
                        signals["resolution_bucket"] if signals["_include_bucket"] else None
                    ),
                    resolution_confidence_pct=(
                        signals["resolution_conf_pct"] if signals["_include_bucket"] else None
                    ),
                    max_body_chars=max_body_chars,
                    **signals.get("_prompt_extra", {}),
                )
                messages[-1] = {"role": "user", "content": shorter_prompt}
                estimated_prompt_tokens = _estimate_prompt_tokens(messages)
                dynamic_max_tokens = min(
                    self.max_tokens,
                    _GROQ_TPM_LIMIT - estimated_prompt_tokens - _PROMPT_SIZE_SAFETY_MARGIN,
                )
                if dynamic_max_tokens >= _MIN_VIABLE_COMPLETION_TOKENS:
                    break

        if dynamic_max_tokens < _MIN_VIABLE_COMPLETION_TOKENS:
            # Truncating input to nothing still didn't leave a viable completion
            # budget -- should be unreachable given system+few-shot alone is ~4,800
            # real tokens, but degrade rather than send a request very likely to 413
            # or truncate mid-completion.
            logger.error(
                "Prompt token budget guard exhausted for #%s: even with the issue "
                "body fully truncated, only %d completion tokens remain (floor %d). "
                "Degrading without calling Groq.",
                signals.get("_number", "?"), dynamic_max_tokens, _MIN_VIABLE_COMPLETION_TOKENS,
            )
            plan = self._make_fallback_plan(
                signals, reason="prompt too large for any viable completion token budget"
            )
            return (
                plan, "", {"llm_status_reason": "insufficient_token_budget"},
                "degraded_insufficient_budget", False,
            )

        max_tokens = dynamic_max_tokens
        # --- end budget guard --------------------------------------------------------

        cache = getattr(self, "_cache", None)
        cache_key: str | None = None
        if cache is not None:
            cache_key = cache.compute_key(
                "groq", self.model, messages, self.temperature, max_tokens
            )
            cached = cache.get(cache_key)
            if cached is not None:
                raw = cached["content"]
                usage = {**cached.get("usage", {}), "cache_key": cache_key}
                try:
                    return self._parse_plan(raw), raw, usage, "ok", True
                except (json.JSONDecodeError, ValueError):
                    # Corrupted primary entry — a valid retry may already be cached
                    # from a prior recovery of this exact malformed response. Check
                    # before falling through to a live call (which a replay-mode
                    # cache with no real credentials cannot make).
                    retry_messages = self._build_retry_messages(messages, raw)
                    retry_key = cache.compute_key(
                        "groq", self.model, retry_messages, self.temperature, max_tokens,
                    )
                    cached_retry = cache.get(retry_key)
                    if cached_retry is not None:
                        raw2 = cached_retry["content"]
                        usage2 = {**cached_retry.get("usage", {}), "cache_key": retry_key}
                        try:
                            return (
                                self._parse_plan(raw2), raw2, usage2, "parse_retry_succeeded", True,
                            )
                        except (json.JSONDecodeError, ValueError):
                            pass  # retry entry also corrupted — fall through to live call

        budget_s = getattr(self, "llm_time_budget_s", None)
        deadline = None if budget_s is None else time.monotonic() + budget_s
        # `deadline` is passed only when set, so callers/tests that stub _groq_completion with
        # the older (messages, max_tokens) signature keep working.
        live_kwargs: dict = {} if deadline is None else {"deadline": deadline}

        try:
            raw, usage = self._groq_completion(messages, max_tokens=max_tokens, **live_kwargs)
        except TruncatedCompletionError as exc:
            # A dynamically-reduced max_tokens can still legitimately run out mid-
            # completion on an unusually long response (Part B3). Truncation is a hard
            # error (raises, never silently corrupts a cached entry) -- but it must
            # still resolve into a clean degrade here, not an unhandled exception
            # reaching app.py as a 500.
            logger.warning(
                "Completion truncated for #%s at max_tokens=%d (%s) — degrading to "
                "signals-only fallback plan.",
                signals.get("_number", "?"), max_tokens, exc,
            )
            plan = self._make_fallback_plan(signals, reason=f"completion truncated ({exc})")
            truncated_usage = {
                "prompt_tokens": exc.prompt_tokens,
                "completion_tokens": exc.completion_tokens,
                "finish_reason": "length",
                "llm_status_reason": "truncated",
            }
            return plan, "", truncated_usage, "degraded_truncated", False
        except SchemaValidationError as exc:
            # 2026-09-03 (ADR-0055 Part P1a): a syntactically-complete completion that
            # Groq's own post-hoc schema validator rejected (missing required field or
            # a malformed key -- ADR-0055's field-omission defect and the separate
            # malformed-key defect it surfaced are BOTH this shape). Before this catch,
            # this propagated unhandled all the way to app.py's /triage handler as a
            # live HTTP 500 -- confirmed empirically non-reproducible/rare (ADR-0055
            # Part A: failed once in 2 live attempts on the same issue), so degrading
            # this ONE completion rather than treating it as a systemic problem (the
            # way TruncatedCompletionError above does) is the correct severity.
            logger.warning(
                "Schema validation rejected completion for #%s (%s) — degrading to "
                "signals-only fallback plan.",
                signals.get("_number", "?"), exc,
            )
            plan = self._make_fallback_plan(signals, reason=f"schema validation failed ({exc})")
            schema_invalid_usage = {
                "prompt_tokens": exc.prompt_tokens,
                "completion_tokens": -1,  # not reported in this Groq error shape
                "llm_status_reason": "schema_invalid",
                "groq_error_code": exc.groq_error_code,
            }
            return plan, "", schema_invalid_usage, "degraded_schema_invalid", False
        except Exception as exc:
            # Provider-side outage (429/connection/timeout/5xx): degrade, never cache (the
            # cache.set below is unreachable from here). Auth/400 errors return None -> re-raise.
            provider_degrade = self._degrade_on_provider_error(exc, signals, "synthesis call")
            if provider_degrade is None:
                raise
            return provider_degrade

        # A fallback answer is never cached: the key names self.model, which did not write it.
        if cache is not None and cache_key is not None and "fallback_model" not in usage:
            cache.set(cache_key, "groq", self.model, messages, {"content": raw, "usage": usage})
            self._tag_cache_provenance(cache, cache_key)
            usage["cache_key"] = cache_key
        llm_status = "ok"

        try:
            plan = self._parse_plan(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning(
                "LLM JSON parse failed (attempt 1): %s — retrying with strict prompt. Raw: %.300s",
                exc, raw,
            )
            retry_messages = self._build_retry_messages(messages, raw)
            # Check cache for retry call too
            parse_retry_key: str | None = None
            try:
                if cache is not None:
                    parse_retry_key = cache.compute_key(
                        "groq", self.model, retry_messages, self.temperature, max_tokens,
                    )
                    cached2 = cache.get(parse_retry_key)
                    if cached2 is not None:
                        raw2 = cached2["content"]
                        usage = {**cached2.get("usage", {}), "cache_key": parse_retry_key}
                    else:
                        raw2, usage = self._groq_completion(
                            retry_messages, max_tokens=max_tokens, **live_kwargs
                        )
                        if "fallback_model" not in usage:  # as above
                            cache.set(
                                parse_retry_key, "groq", self.model, retry_messages,
                                {"content": raw2, "usage": usage},
                            )
                            self._tag_cache_provenance(cache, parse_retry_key)
                            usage["cache_key"] = parse_retry_key
                else:
                    raw2, usage = self._groq_completion(
                        retry_messages, max_tokens=max_tokens, **live_kwargs
                    )
            except TruncatedCompletionError as exc2:
                logger.warning(
                    "Completion truncated for #%s on the parse-retry call at "
                    "max_tokens=%d (%s) — degrading to signals-only fallback plan.",
                    signals.get("_number", "?"), max_tokens, exc2,
                )
                plan = self._make_fallback_plan(signals, reason=f"completion truncated on retry ({exc2})")
                truncated_usage = {
                    "prompt_tokens": exc2.prompt_tokens,
                    "completion_tokens": exc2.completion_tokens,
                    "finish_reason": "length",
                    "llm_status_reason": "truncated",
                }
                return plan, "", truncated_usage, "degraded_truncated", False
            except SchemaValidationError as exc2:
                # 2026-09-03 (ADR-0055 Part P1c audit): the retry call above can reach
                # _groq_completion with use_structured_output still True (e.g. the
                # first call's JSONDecodeError happened under unconstrained mode for
                # an unrelated reason, or structured output was never disabled) and
                # itself get schema-rejected -- this branch was missing entirely
                # before the audit found it, meaning a SchemaValidationError on the
                # retry call would have propagated uncaught, the exact P1a defect
                # this fix closes, just on the second call instead of the first.
                logger.warning(
                    "Schema validation rejected the parse-retry completion for #%s "
                    "(%s) — degrading to signals-only fallback plan.",
                    signals.get("_number", "?"), exc2,
                )
                plan = self._make_fallback_plan(signals, reason=f"schema validation failed on retry ({exc2})")
                schema_invalid_usage2 = {
                    "prompt_tokens": exc2.prompt_tokens,
                    "completion_tokens": -1,
                    "llm_status_reason": "schema_invalid",
                    "groq_error_code": exc2.groq_error_code,
                }
                return plan, "", schema_invalid_usage2, "degraded_schema_invalid", False
            except Exception as exc2:
                provider_degrade = self._degrade_on_provider_error(
                    exc2, signals, "parse-retry call"
                )
                if provider_degrade is None:
                    raise
                return provider_degrade
            try:
                plan = self._parse_plan(raw2)
                llm_status = "parse_retry_succeeded"
                raw = raw2
                logger.info("LLM JSON parse retry succeeded.")
            except (json.JSONDecodeError, ValueError) as exc2:
                logger.error(
                    "LLM JSON parse failed after retry: %s — using fallback plan. Raw: %.300s",
                    exc2, raw2,
                )
                plan = self._make_fallback_plan(signals)
                llm_status = "parse_failure"

        return plan, raw, usage, llm_status, False

    def _degrade_on_provider_error(
        self, exc: BaseException, signals: dict, where: str
    ) -> tuple[TriagePlan, str, dict, str, bool] | None:
        """Signals-only degrade for provider-side failures; None means the caller must re-raise.

        Never sleeps (latency) and never caches. The provider text is logged (truncated to 200
        chars, WARNING) but only the short machine reason reaches the response.
        """
        reason = classify_provider_error(exc)
        if reason is None:
            return None
        logger.warning(
            "LLM provider error on %s for #%s: degrading to signals-only fallback plan "
            "(repo=%s status_code=%s error_code=%s reason=%s): %.200s",
            where, signals.get("_number", "?"), self.repo,
            getattr(exc, "status_code", None),
            _provider_error_body(exc).get("code"),
            reason, _provider_message(exc),
        )
        plan = self._make_fallback_plan(
            signals,
            reason=f"LLM provider unavailable ({reason})",
            include_similar_issues=True,
        )
        usage = {"llm_status_reason": reason, "prompt_tokens": 0, "completion_tokens": 0}
        return plan, "", usage, PROVIDER_DEGRADED_STATUS, False

    def _make_fallback_plan(
        self, signals: dict, reason: str | None = None, include_similar_issues: bool = False
    ) -> TriagePlan:
        """Structured fallback when the LLM stage cannot produce a usable plan.

        `reason` defaults to the original JSON-parse-failure wording (backward compatible
        with every existing caller); Part B's token-budget guard passes an explicit reason
        for the two new degrade paths it introduces (prompt too large to fit any viable
        completion budget; completion truncated even at a dynamically-reduced max_tokens).
        """
        top = (signals.get("classifier_top3") or [{}])[0]
        # Only the provider-outage degrade lists retrieved neighbours (real retrieval output,
        # not LLM prose); the older degrade paths keep [] so their behaviour is unchanged.
        similar = (
            [
                SimilarIssue(
                    number=int(r["number"]),
                    similarity=min(1.0, max(0.0, float(r.get("score", 0.0)))),
                    relevance_note="Retrieved by embedding similarity; LLM summary unavailable.",
                )
                for r in (signals.get("similar_raw") or [])[:5]
            ]
            if include_similar_issues
            else []
        )
        pm = signals.get("priority_model")
        if reason is None:
            priority_rationale = "LLM parse failure — priority defaulting to medium."
            triage_summary = (
                "Automated triage degraded: LLM JSON parse failed after retry. "
                "Component from TF-IDF only; manual review recommended."
            )
        else:
            priority_rationale = f"{reason} — priority defaulting to medium."
            triage_summary = (
                f"Automated triage degraded: {reason}. "
                "Component from TF-IDF only; manual review recommended."
            )
        return TriagePlan(
            predicted_component=str(top.get("label", "unknown")),
            component_confidence=float(top.get("confidence", 0.0)),
            similar_issues=similar,
            expected_resolution_summary="LLM response unparseable; estimate from predictor only.",
            expected_resolution_lower_days=float(signals.get("lo_days", 1.0)),
            expected_resolution_upper_days=float(signals.get("hi_days", 30.0)),
            resolution_bucket=signals.get("resolution_bucket", "days"),
            resolution_confidence_pct=float(signals.get("resolution_conf_pct", 33.0)),
            priority_guess="medium" if pm is None else pm.label,
            priority_rationale=(
                priority_rationale
                if pm is None
                else f"{reason or 'LLM parse failure'} — "
                + model_rationale(pm.label, pm.proba, pm.label)
            ),
            suggested_assignee_class="unknown",
            suggested_next_steps=["Manual triage required — LLM response parsing failed."],
            triage_summary=triage_summary,
        )

    def _groq_completion(
        self,
        messages: list[dict],
        max_tokens: int | None = None,
        deadline: float | None = None,
    ) -> tuple[str, dict]:
        """`max_tokens` overrides `self.max_tokens` for this call only (Part B, dynamic
        per-request budget) -- defaults to `self.max_tokens` so existing callers/tests
        that don't pass it keep today's behavior unchanged.

        `deadline` (a time.monotonic() value) bounds the whole call, retries and backoff
        included: the SDK's own retries are turned off (it spent ~30 s per attempt inside the
        client on a per-minute 429), each attempt gets the remaining time as its timeout, and a
        backoff that would cross the deadline raises LLMTimeBudgetExceeded (a signals-only
        degrade upstream). None keeps the unbounded behaviour the recorder and eval rely on.

        With self.fallback_model set, the first 429 (per-minute or daily) switches the rest of this
        call to that model, at once and inside the same deadline; usage["fallback_model"] then names
        it. If it is rate limited too, the rules above apply to it. If its answer is unusable
        (truncated or rejected by the schema), the original 429 is raised, so the caller degrades
        exactly as it would without a fallback, similar issues included."""
        try:
            from groq import APIConnectionError, APIStatusError, Groq, RateLimitError
        except ImportError as e:
            raise ImportError("pip install groq") from e

        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens

        client = Groq(api_key=self._groq_key) if deadline is None else Groq(
            api_key=self._groq_key, max_retries=0
        )
        backoff = 5.0
        model = self.model
        fallback = getattr(self, "fallback_model", None)
        rate_limit: BaseException | None = None  # the 429 that switched this call to the fallback

        def _remaining() -> float | None:
            return None if deadline is None else deadline - time.monotonic()

        def _sleep_within_budget(seconds: float, cause: BaseException | None = None) -> None:
            rem = _remaining()
            if rem is not None and seconds >= rem:
                raise LLMTimeBudgetExceeded(
                    f"LLM time budget exhausted (backoff {seconds:.1f}s, {max(rem, 0):.1f}s left)"
                ) from cause
            time.sleep(seconds)

        for attempt in range(6):
            kwargs: dict = {}
            if self.use_structured_output:
                kwargs["response_format"] = _RESPONSE_FORMAT_BY_MODEL.get(
                    model, _TRIAGE_PLAN_RESPONSE_FORMAT
                )
            rem = _remaining()
            if rem is not None:
                if rem <= 0:
                    raise LLMTimeBudgetExceeded("LLM time budget exhausted before the attempt")
                kwargs["timeout"] = rem  # the SDK default (60 s) could outlast the budget
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.temperature,
                    max_tokens=effective_max_tokens,
                    seed=self.seed,
                    **kwargs,
                )
                content = (resp.choices[0].message.content or "").strip()
                finish_reason = resp.choices[0].finish_reason
                completion_tokens = resp.usage.completion_tokens if resp.usage else -1
                prompt_tokens = resp.usage.prompt_tokens if resp.usage else -1
                usage: dict[str, object] = {}
                if resp.usage:
                    usage = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                if model != self.model:
                    usage["fallback_model"] = model
                usage["finish_reason"] = finish_reason
                usage["structured_output"] = self.use_structured_output
                # Groq's automatic prompt cache: how many of prompt_tokens were served from it.
                # None when the field is absent (older SDK/model), so "not reported" stays
                # distinguishable from a measured 0. Stored with the cassette entry (usage is
                # cached verbatim) and surfaced as groq_tokens_cached in the request metadata.
                usage["cached_tokens"] = _cached_prompt_tokens(resp.usage)
                if finish_reason == "length":
                    if rate_limit is not None:
                        logger.warning("Fallback model %s: answer truncated", model)
                        raise rate_limit
                    raise TruncatedCompletionError(
                        completion_tokens=completion_tokens,
                        max_tokens=effective_max_tokens,
                        content_preview=content,
                        prompt_tokens=prompt_tokens,
                    )
                return content, usage
            except RateLimitError as rl_exc:
                if fallback is not None and model != fallback and attempt < 5:
                    logger.warning(
                        "Rate limit on %s (%s): switching to %s",
                        model, _rate_limit_reason(rl_exc), fallback,
                    )
                    model, rate_limit = fallback, rl_exc
                    continue
                # A daily quota (TPD/RPD) will not clear within any backoff we could afford
                # in a request: fail fast instead of sleeping ~108s through 6 attempts before
                # failing anyway (ADR-0063). Per-minute limits keep the existing retry.
                if attempt == 5 or _rate_limit_reason(rl_exc) in _DAILY_QUOTA_REASONS:
                    raise
                jitter = backoff * (0.5 + 0.5 * (attempt / 5))
                if deadline is not None:
                    # Sleeping less than the server's Retry-After only buys another 429.
                    jitter = max(jitter, _retry_after_seconds(rl_exc))
                logger.warning("Rate limit hit — sleeping %.1fs (attempt %d/6)", jitter, attempt + 1)
                _sleep_within_budget(jitter, rl_exc)
                backoff = min(backoff * 2, 60.0)
            except APIConnectionError as e:
                if deadline is not None and time.monotonic() >= deadline:
                    raise LLMTimeBudgetExceeded("LLM time budget exhausted during the call") from e
                # 2026-09-03 (ADR-0055 Part P1c/5): found by the error-shape audit --
                # APIConnectionError/APITimeoutError are NOT subclasses of APIStatusError
                # or RateLimitError (groq/_exceptions.py), so before this fix neither
                # except clause here ever caught them: a transient network blip or DNS
                # hiccup propagated immediately, with ZERO retries, unlike every other
                # propagating case in this method (which all get 6 attempts first). A
                # blip that would have resolved itself on retry instead surfaced straight
                # through _call_llm_verbose (no catch there either) to app.py's broad
                # except-Exception as a live HTTP 500. Same backoff schedule as
                # RateLimitError -- a network hiccup deserves the same patience as a rate
                # limit, not zero.
                if attempt == 5:
                    raise
                jitter = backoff * (0.5 + 0.5 * (attempt / 5))
                logger.warning(
                    "Connection error — sleeping %.1fs (attempt %d/6): %s",
                    jitter, attempt + 1, e,
                )
                _sleep_within_budget(jitter, e)
                backoff = min(backoff * 2, 60.0)
            except APIStatusError as e:
                # 2026-09-03 (ADR-0055 Part P1a): structured access via e.body, not string
                # matching on str(e) -- the groq SDK decodes a valid JSON error body onto
                # this attribute (groq/_exceptions.py:APIError.body), so checking the
                # actual error code is exactly as reliable as the SDK's own error
                # classification and doesn't depend on the exact wording of a message
                # Groq could change without notice. Must be checked BEFORE the
                # response_format-rejection elif below: these are two DIFFERENT 400
                # sub-cases needing different remedies (this one is per-request and
                # transient -- degrade this one completion; response_format rejection
                # below is structural -- stop sending response_format for the rest of
                # this assistant's lifetime). They are mutually exclusive in practice
                # (json_validate_failed's message never contains "response_format",
                # confirmed from captured live error bodies) but check order still
                # matters for correctness, not just today's observed wording.
                error_code = None
                if isinstance(e.body, dict):
                    error_code = e.body.get("error", {}).get("code")
                if e.status_code >= 500 and attempt < 5:
                    _sleep_within_budget(backoff, e)
                    backoff = min(backoff * 2, 60.0)
                elif e.status_code == 400 and error_code == "json_validate_failed":
                    if rate_limit is not None:
                        logger.warning("Fallback model %s: answer rejected (%.200s)", model, e)
                        raise rate_limit from e
                    raise SchemaValidationError(
                        groq_error_code=error_code,
                        detail=str(e),
                        prompt_tokens=-1,  # not reported in this error shape; see docstring
                    ) from e
                elif (
                    e.status_code == 400
                    and self.use_structured_output
                    and "response_format" in str(e).lower()
                ):
                    # Native structured output rejected (e.g. this model/account
                    # combination doesn't actually support it, or a schema issue slipped
                    # past _build_triage_plan_response_format). Fall back to the classic
                    # unconstrained call + regex-extract for the rest of this assistant's
                    # lifetime -- retrying the same broken response_format every attempt
                    # would just fail identically each time.
                    logger.warning(
                        "Groq rejected structured output (%s) — falling back to "
                        "regex-extract for the remainder of this session.", e,
                    )
                    self.use_structured_output = False
                    # This call's `messages` may have been built with the schema
                    # description omitted (SYSTEM_PROMPT_PROSE, Part A) on the assumption
                    # that response_format would enforce it structurally. That's no longer
                    # true for the retry below or any further call on this assistant --
                    # make sure the schema is actually present before falling back to
                    # unconstrained decoding, which has no structural enforcement of its own.
                    from triage_iq.prompts.triage_prompt import _SCHEMA_BLOCK
                    if (
                        messages
                        and messages[0].get("role") == "system"
                        and "Schema:" not in messages[0]["content"]
                    ):
                        messages[0]["content"] += _SCHEMA_BLOCK
                else:
                    raise
        raise RuntimeError("Groq completion failed after 6 attempts")

    @staticmethod
    def _parse_plan(raw: str) -> TriagePlan:
        """Extract JSON from raw LLM output and validate as TriagePlan."""
        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text.strip(), flags=re.MULTILINE)

        # Find first { ... } block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object found in LLM response: {raw[:200]}")
        data = json.loads(match.group(0))
        return TriagePlan.model_validate(data)
