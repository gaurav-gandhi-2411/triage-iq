"""FastAPI application for the TriageIQ triage assistant.

Startup: loads all per-repo models once (TF-IDF, BGE+FAISS, LightGBM, TriageAssistant).
POST /triage: accepts issue text, returns a TriagePlan JSON with structured access log.
GET  /health: returns loaded repos and uptime.
"""

import hmac
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from ..config import get_settings
from ..data.preprocess import clean_text
from ..models.abstention import compute_abstention_status
from ..models.resolution import (
    CONSTANT_INTERVAL_COVERAGE,
    INTERVAL_BASIS_CONSTANT_CQR,
    NAIVE_INTERVAL_COVERAGE,
    repo_slug,
)
from ..models.triage import PROVIDER_DEGRADED_STATUS, ConformalIntervalResult, TriagePlan
from .client_key import client_key, global_daily_cap, global_key
from .loader import ModelStore
from .schemas import DependencyStatus, HealthResponse, ServiceInfoResponse, TriageRequest

logger = logging.getLogger(__name__)

# Repo-level resolution model viability — from retrained artifact (09_train_resolution.py).
# True = model beats naive median predictor; False = model underperforms, surface badge.
# Unknown repos default to True (no badge — safe default for unseen repos).
_RESOLUTION_MODEL_BEATS_NAIVE: dict[str, bool] = {
    "microsoft/vscode": False,       # improvement −70.5% vs naive; no creation-time signal
    "kubernetes/kubernetes": True,   # improvement +2.1% vs naive; bucket model 50 rounds
}

# ---------------------------------------------------------------------------
# Prometheus custom metrics
# ---------------------------------------------------------------------------

_triage_requests_total = Counter(
    "triage_requests_total",
    "Total /triage requests by repo and outcome",
    ["repo", "status"],  # status: success | error | fallback | provider_degraded
)
_triage_llm_provider_errors_total = Counter(
    "triage_llm_provider_errors_total",
    "Triage calls degraded to the signals-only plan by an LLM provider outage, by reason",
    ["reason"],  # rate_limited_tpd | rate_limited_tpm | provider_unavailable | provider_timeout
)
_triage_llm_fallback_total = Counter(
    "triage_llm_fallback_total",
    "Number of triage calls that used the fallback plan (LLM parse failure)",
)
_triage_groq_tokens_total = Counter(
    "triage_groq_tokens_total",
    "Cumulative Groq tokens consumed (prompt + completion)",
)
_triage_latency_seconds = Histogram(
    "triage_latency_seconds",
    "End-to-end /triage request latency in seconds",
    buckets=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0],
)
_cache_hits_total = Counter(
    "triage_llm_cache_hits_total",
    "LLM response cache hits",
    ["provider", "model"],
)
_cache_misses_total = Counter(
    "triage_llm_cache_misses_total",
    "LLM response cache misses",
    ["provider", "model"],
)
_cache_size_bytes = Gauge(
    "triage_llm_cache_size_bytes",
    "LLM response cache SQLite file size in bytes",
)
_cache_entries = Gauge(
    "triage_llm_cache_entries",
    "Total number of entries in the LLM response cache",
)


# ---------------------------------------------------------------------------
# JSON access logging — one JSON object per stdout line so Cloud Run's
# logging agent reliably routes entries to jsonPayload, not textPayload.
# Filter with: jsonPayload.log_type="access"
# ---------------------------------------------------------------------------

_LOG_RECORD_BUILTIN_KEYS: frozenset[str] = frozenset(vars(logging.makeLogRecord({})))


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d: dict[str, object] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
        }
        for key, val in vars(record).items():
            if key not in _LOG_RECORD_BUILTIN_KEYS and not key.startswith("_"):
                d[key] = val
        if record.exc_info:
            d["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


class _StdoutHandler(logging.Handler):
    """Writes to sys.stdout at emit time so pytest capsys captures output."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            import sys
            print(self.format(record), file=sys.stdout, flush=True)
        except Exception:
            self.handleError(record)


_access_handler = _StdoutHandler()
_access_handler.setFormatter(_JsonFormatter())
_access_logger = logging.getLogger("triage_iq.access")
_access_logger.setLevel(logging.INFO)
_access_logger.addHandler(_access_handler)
_access_logger.propagate = False

# uvicorn only configures its own loggers, so INFO lines from the startup path (loader
# startup_step timings, "Models ready") were silently dropped in prod -- Cloud Run showed only
# uvicorn's "Waiting for application startup" -> "complete". Route just these loggers to the
# same JSON stdout handler; WARNING+ from them still appears (previously via lastResort/stderr).
for _startup_logger_name in (
    __name__,
    "triage_iq.api.loader",
    "triage_iq.models.similar_issues",
):
    _startup_logger = logging.getLogger(_startup_logger_name)
    _startup_logger.setLevel(logging.INFO)
    _startup_logger.addHandler(_access_handler)
    _startup_logger.propagate = False


# ---------------------------------------------------------------------------
# /metrics auth dependency
# ---------------------------------------------------------------------------

def _verify_metrics_token(authorization: str | None = Header(default=None)) -> None:
    """Fail-closed /metrics auth.

    - Token set (any env): require Authorization: Bearer <token>; 401 otherwise.
    - No token, env=prod: 503 — prevents silent exposure if the secret reference breaks.
    - No token, env=dev/test: open endpoint (local development convenience).

    .strip() on the configured token guards against whitespace baked into a
    Secret Manager value (e.g. trailing \\r\\n from PowerShell-piped creation).
    hmac.compare_digest is timing-safe for token comparison.
    """
    cfg = get_settings()
    token = (cfg.metrics_token.get_secret_value() if cfg.metrics_token else "").strip()
    if token:
        incoming = authorization or ""
        if not hmac.compare_digest(incoming, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        return
    if cfg.environment == "prod":
        raise HTTPException(status_code=503, detail="Metrics endpoint not available")


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

def _client_ip(request: Request) -> str:
    """Per-client rate-limit key from the infrastructure-written X-Forwarded-For entry (was the
    first, client-written entry, so a spoofed header bypassed every limit). See client_key.py."""
    return client_key(request)


limiter = Limiter(key_func=_client_ip)


def _rate_limit_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": "Too many requests"}, status_code=429)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    from ..cache import LLMCache

    cfg = get_settings()
    limiter.enabled = cfg.rate_limit_enabled

    # Read once at startup (like the loader's TRIAGE_* model flags), never per request. Default OFF:
    # enabling changes live behaviour (train/serve skew fix), which is GG's decision.
    app.state.clean_request_body = os.environ.get("TRIAGE_CLEAN_REQUEST_BODY") == "1"

    app.state.cache = None
    if cfg.llm_cache_enabled:
        app.state.cache = LLMCache(path=cfg.llm_cache_path)
        logger.info("LLM response cache enabled: %s", cfg.llm_cache_path)
    else:
        logger.info("LLM response cache disabled (TRIAGE_LLM_CACHE_ENABLED not set)")

    _t_load = time.perf_counter()
    logger.info("Loading models from %s …", cfg.data_dir)
    app.state.store = ModelStore.load_all(
        data_dir=cfg.data_dir,
        groq_api_key=cfg.groq_api_key.get_secret_value(),
        cache=app.state.cache,
        max_tokens=cfg.triage_max_tokens,
    )
    logger.info(
        "Models ready: %s (startup_step load_all took %.1f ms)",
        app.state.store.repos, (time.perf_counter() - _t_load) * 1000.0,
    )
    _token_set = bool(cfg.metrics_token and cfg.metrics_token.get_secret_value())
    _metrics_state = (
        "protected with token" if _token_set
        else "open (dev only)" if cfg.environment != "prod"
        else "disabled (prod, no token)"
    )
    logger.info("metrics endpoint: %s", _metrics_state)
    yield


app = FastAPI(
    title="TriageIQ",
    description="LLM-powered GitHub issue triage assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)
app.add_middleware(SlowAPIMiddleware)

_cors_env = os.environ.get("CORS_ALLOWED_ORIGINS", "")
_cors_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip()]
    if _cors_env
    else ["https://triage-iq-orcin.vercel.app", "http://localhost:5173"]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    # Matches Vercel's actual preview/branch URL scheme for this team
    # (<slug>-gaurav-gandhi-2411s-projects.vercel.app), not the stale
    # triage-iq-orcin-* pattern the old regex assumed -- see triage-iq#78.
    # Starlette applies this via re.fullmatch(), so the anchors are
    # redundant but kept for clarity if this pattern is ever reused elsewhere.
    allow_origin_regex=(
        r"^https://[a-z0-9]+(?:-[a-z0-9]+)*-gaurav-gandhi-2411s-projects\.vercel\.app$"
    ),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instrument all routes for automatic HTTP metrics (request count, latency).
# We do NOT call .expose() — we add /metrics manually below with token auth.
Instrumentator().instrument(app)


@app.get("/", response_model=ServiceInfoResponse, include_in_schema=False)
def service_info() -> ServiceInfoResponse:
    """Service discovery endpoint — returns name, version, and links."""
    return ServiceInfoResponse(
        service=app.title,
        version=app.version,
        description=app.description or "",
        docs="/docs",
        health="/health",
        repository="https://github.com/gaurav-gandhi-2411/triage-iq",
        supported_repos=list(app.state.store.repos) if hasattr(app.state, "store") else [],
    )


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request, _: None = Depends(_verify_metrics_token)) -> Response:
    """Prometheus metrics endpoint. Requires Authorization: Bearer <METRICS_TOKEN> when configured."""
    cache = getattr(request.app.state, "cache", None)
    if cache is not None:
        try:
            st = cache.stats()
            _cache_size_bytes.set(st["size_bytes"])
            _cache_entries.set(st["entries"])
        except Exception:
            pass
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/triage", response_model=TriagePlan)
@limiter.limit("10/hour")
@limiter.limit("30/day")
# IP-independent cap sized to the Groq free tier (client_key.global_daily_cap): bounds the total
# even if per-client keys could be multiplied (many real IPs, or a wrong TRIAGE_XFF_TRUSTED_HOPS).
@limiter.limit(global_daily_cap, key_func=global_key)
def triage(body: TriageRequest, request: Request) -> JSONResponse:
    """Triage a GitHub issue and return a structured TriagePlan."""
    request_id = str(uuid.uuid4())
    t_start = time.perf_counter()

    store: ModelStore = request.app.state.store
    try:
        bundle = store.get(body.repo)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    issue_fields = {
        "number": body.issue_number,
        "title": body.title,
        "body_clean": body.body,
        "created_at": body.created_at or datetime.now(timezone.utc),
    }
    if getattr(request.app.state, "clean_request_body", False):
        # TRIAGE_CLEAN_REQUEST_BODY=1: every served model was built on preprocess.clean_text output
        # (and resolution's has_code_blocks on its code_blocks column), so feed the same form.
        issue_fields["body_clean"], issue_fields["code_blocks"] = clean_text(body.body)
        # The P4 priority model (TRIAGE_PRIORITY_MODEL) was trained on RAW text, so it must not
        # see the cleaned form: carry the raw body alongside (key absent when the flag is off).
        issue_fields["body_raw"] = body.body
    issue = pd.Series(issue_fields)

    try:
        plan, meta = bundle.assistant.triage_with_metadata(issue)
    except Exception as exc:
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        _triage_requests_total.labels(repo=body.repo, status="error").inc()
        _triage_latency_seconds.observe(total_ms / 1000.0)
        _log_request(
            request_id=request_id,
            endpoint="/triage",
            repo=body.repo,
            title_length=len(body.title),
            body_length=len(body.body),
            total_latency_ms=total_ms,
            status="error",
            error=str(exc),
        )
        logger.exception("Triage failed for repo=%s", body.repo)
        raise HTTPException(
            status_code=500,
            detail={"message": "Internal server error", "request_id": request_id},
            headers={"X-Request-Id": request_id},
        ) from exc

    # Attach conformal interval — fail-safe (never blocks the response)
    try:
        adj = store.conformal_adjustments.get(body.repo)
        if adj is not None:
            q_days = adj["q_adjustment_hours"] / 24.0
            # When the assistant already served the conformal interval (ADR-0059 addendum
            # 2026-10-09) the plan's interval IS the conformal one; adding Q again would apply it
            # twice. Otherwise (store attached late, predictor fallback) fall back to adding it here.
            if meta.get("resolution_interval_conformal_applied"):
                q_days = 0.0
            # ADR-0064: the stored coverage statistics describe the model-quantile interval. When
            # the served interval was re-centred on the naive median, report the coverage measured
            # for THAT interval instead (resolution.NAIVE_INTERVAL_COVERAGE), never the old one.
            cov = adj
            if meta.get("resolution_interval_basis") == "naive_scaled":
                cov = {**adj, **NAIVE_INTERVAL_COVERAGE.get(repo_slug(body.repo), {})}
            elif meta.get("resolution_interval_basis") == INTERVAL_BASIS_CONSTANT_CQR:
                cov = {**adj, **CONSTANT_INTERVAL_COVERAGE.get(repo_slug(body.repo), {})}
            plan.resolution_interval_conformal = ConformalIntervalResult(
                lower_days=max(0.0, plan.expected_resolution_lower_days - q_days),
                upper_days=plan.expected_resolution_upper_days + q_days,
                target_coverage=cov["target_coverage"],
                empirical_coverage=cov["empirical_coverage"],
                coverage_ci95_lower=cov["coverage_ci95_lower"],
                coverage_ci95_upper=cov["coverage_ci95_upper"],
            )
    except Exception as _conf_err:
        logger.warning(
            "Conformal interval computation failed: %s — returning raw interval", _conf_err
        )

    # Selective-prediction gate (ADR-0021) — REJECTED for v1, off by default
    # (TRIAGE_ENABLE_ABSTENTION_GATE=1 to enable). Component confidence carries a real but
    # marginal, noisy signal; resolution interval width does not predict coverage failure
    # (mean width is statistically indistinguishable between covered and uncovered issues on
    # k8s — 90.45 vs 91.01 days). Code, schema, and measurement script are kept for a future
    # revisit once resolution uncertainty is made discriminative, not deleted — but nothing
    # here runs against live traffic unless explicitly turned on. See ADR-0021.
    if os.environ.get("TRIAGE_ENABLE_ABSTENTION_GATE") == "1":
        try:
            conformal = plan.resolution_interval_conformal
            width_days = (
                conformal.upper_days - conformal.lower_days if conformal is not None else None
            )
            component_grounded = (
                plan.grounding_status.component_grounded
                if plan.grounding_status is not None
                else True
            )
            plan.abstention_status = compute_abstention_status(
                plan, body.repo, component_grounded, width_days
            )
        except Exception as _abstain_err:
            logger.warning(
                "Abstention gate computation failed: %s — abstention_status left None",
                _abstain_err,
            )

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    llm_status = meta.get("llm_status", "ok")
    # "degraded_*" (Part B, 2026-08-28: insufficient token budget / completion truncated
    # even at a dynamically-reduced max_tokens) are signals-only fallback plans, same as
    # parse_failure -- not "success". parse_retry_succeeded is deliberately excluded: that
    # plan IS real LLM content, just needed a retry.
    req_status = (
        "fallback"
        if llm_status == "parse_failure" or llm_status.startswith("degraded_")
        else "success"
    )

    # Provider outages get their own status label so an alert/graph can separate "Groq is
    # down or rate-limited" from "the model produced unusable output" (ADR-0063).
    metric_status = "provider_degraded" if llm_status == PROVIDER_DEGRADED_STATUS else req_status
    _triage_requests_total.labels(repo=body.repo, status=metric_status).inc()
    _triage_latency_seconds.observe(total_ms / 1000.0)
    if llm_status != "ok":
        _triage_llm_fallback_total.inc()
    if llm_status == PROVIDER_DEGRADED_STATUS:
        _triage_llm_provider_errors_total.labels(
            reason=str(meta.get("llm_status_reason") or "unknown")
        ).inc()
    tokens = (meta.get("groq_tokens_prompt") or 0) + (meta.get("groq_tokens_completion") or 0)
    if tokens:
        _triage_groq_tokens_total.inc(tokens)
    if meta.get("llm_cache_hit"):
        _cache_hits_total.labels(provider="groq", model=bundle.assistant.model).inc()
    elif getattr(request.app.state, "cache", None) is not None:
        _cache_misses_total.labels(provider="groq", model=bundle.assistant.model).inc()

    _log_request(
        request_id=request_id,
        endpoint="/triage",
        repo=body.repo,
        title_length=len(body.title),
        body_length=len(body.body),
        total_latency_ms=total_ms,
        status="success",
        # The limiter's key for this caller; compare with the request log's remoteIp to verify
        # TRIAGE_XFF_TRUSTED_HOPS on the platform (client_key.py).
        rate_key=client_key(request),
        predicted_component=plan.predicted_component,
        groq_tokens_total=tokens,
        **{k: v for k, v in meta.items() if k != "total_latency_ms"},
    )
    _log_retrieval(request, request_id, body, meta)

    result = plan.model_dump()
    result["_request_id"] = request_id
    result["_llm_status"] = llm_status
    # Short machine reason for a degraded status (null when the LLM answered), e.g.
    # rate_limited_tpd | rate_limited_tpm | provider_unavailable | provider_timeout.
    result["_llm_status_reason"] = meta.get("llm_status_reason")
    # 2026-09-03 (ADR-0055 Part P1b): explicit boolean, same logic as req_status above --
    # added because the deploy smoke test had no field it could assert on to catch a
    # revision where every request silently falls back to a classifier-only plan
    # (predicted_component stays non-empty either way, so that alone was never a
    # sufficient check). _llm_status already carried this information as a string, but
    # a smoke test (or any other consumer) parsing specific status string values to
    # infer degradation is exactly the kind of narrower-than-it-looks check this
    # engagement keeps finding -- an explicit boolean is the field a gate should assert.
    result["_degraded"] = req_status == "fallback"
    result["_llm_cache_hit"] = meta.get("llm_cache_hit")
    # 2026-09-24: the LLM that produced this plan, so clients (triage-iq-ui's "Under the
    # Hood") render the serving model from the response instead of hardcoded copy -- the UI
    # said gpt-oss-20b while production served openai/gpt-oss-120b.
    # With TRIAGE_RATE_LIMIT_FALLBACK=1 it can be the fallback model (D97.3).
    result["_model"] = meta.get("fallback_model") or bundle.assistant.model
    if "fallback_model" in meta:  # only when the fallback model answered
        result["_model_fallback"] = True
    result["classifier_top3"] = meta.get("classifier_top3")
    if "component_decided_by" in meta:  # only with TRIAGE_CLASSIFIER_DECIDES_COMPONENT=1
        result["_component_decided_by"] = meta["component_decided_by"]
        result["_component_llm_proposal"] = meta["component_llm_proposal"]
    if "priority_decided_by" in meta:  # only with TRIAGE_PRIORITY_MODEL=1 and the artifact loaded
        result["_priority_decided_by"] = meta["priority_decided_by"]
        result["_priority_llm_proposal"] = meta["priority_llm_proposal"]
        result["_priority_model_proba"] = meta["priority_model_proba"]
        # Prompt v3: did the prompt state the decided level, and did the LLM still disagree.
        result["_priority_in_prompt"] = meta.get("priority_in_prompt", False)
        result["_priority_safety_net_fired"] = meta.get("priority_safety_net_fired", False)
    if "evidence_neighbours" in meta:  # only with TRIAGE_RESOLUTION_EVIDENCE=1 and the artifact
        result["_evidence_neighbours"] = meta["evidence_neighbours"]
    result["resolution_model_beats_naive"] = _RESOLUTION_MODEL_BEATS_NAIVE.get(body.repo, True)
    # ADR-0064 (expand-only): the point estimate the resolution stage was given and its source,
    # "model" or "train_median" (POINT_ESTIMATE_TRUSTED). resolution_model_beats_naive keeps its
    # meaning (a measured property of the trained model); this field says what is being served.
    result["resolution_point_days"] = meta.get("resolution_point_days")
    result["resolution_point_source"] = meta.get("resolution_point_source", "model")
    result["resolution_interval_basis"] = meta.get("resolution_interval_basis", "model")
    # True when the train median fell outside the served interval and was clamped onto its edge.
    result["resolution_point_clamped"] = bool(meta.get("resolution_point_clamped", False))
    return JSONResponse(content=result)


def _check_model_store(store: ModelStore) -> DependencyStatus:
    if store.repos:
        return DependencyStatus(
            name="model_store", healthy=True, detail=f"{len(store.repos)} repo(s) loaded"
        )
    return DependencyStatus(name="model_store", healthy=False, detail="no repos loaded")


def _check_groq(cfg) -> DependencyStatus:  # noqa: ANN001 -- Settings, avoids importing for a type-only use
    """Cheap authenticated Groq call — GET /models lists the catalog, costs zero tokens.

    This is deliberately the only thing in this module that proves the Groq key is
    actually accepted, not just present (see groq_key_present's docstring in schemas.py).
    The 2026-08-16/26 outages were both invisible to the old /health precisely because
    it never made this call. See ADR / PR discussion for the incident this closes.
    """
    try:
        from groq import Groq

        client = Groq(api_key=cfg.groq_api_key.get_secret_value(), timeout=5.0)
        client.models.list()
        return DependencyStatus(name="groq", healthy=True, detail="model catalog reachable, key accepted")
    except Exception as exc:
        return DependencyStatus(name="groq", healthy=False, detail=f"{type(exc).__name__}: {exc}")


# HEAD is routed to the same handler (same status, body dropped by the server): UptimeRobot
# probes with HEAD first, and the 405 made every check cost two requests.
@app.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse)
def health(request: Request, deps: int = 0) -> HealthResponse | JSONResponse:
    """Liveness by default (deps=0, always fast, never calls Groq — used by Cloud Run's
    startupProbe). Pass ?deps=1 for a real readiness check: exercises Groq with a live,
    zero-cost call and returns 503 if any dependency is unhealthy. Monitoring should call
    ?deps=1, not the bare liveness form — a check that cannot fail when the product is
    down is not a health check.
    """
    cfg = get_settings()
    store: ModelStore = request.app.state.store

    dependencies: list[DependencyStatus] | None = None
    all_healthy = True
    if deps:
        dependencies = [_check_model_store(store), _check_groq(cfg)]
        all_healthy = all(d.healthy for d in dependencies)

    resp = HealthResponse(
        status="ok" if all_healthy else "degraded",
        repos_loaded=store.repos,
        groq_key_present=bool(cfg.groq_api_key.get_secret_value()),
        uptime_s=round(time.monotonic() - store.start_time, 1),
        dependencies=dependencies,
    )
    if not all_healthy:
        return JSONResponse(status_code=503, content=resp.model_dump())
    return resp


@app.get("/eval/summary")
def eval_summary() -> JSONResponse:
    """Return the static eval methodology summary from reports/eval_summary.json."""
    _eval_path = Path(__file__).parent.parent.parent.parent / "reports" / "eval_summary.json"
    try:
        data = json.loads(_eval_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return JSONResponse({"detail": "eval summary not available"}, status_code=503)
    data["current_llm_baseline"] = _current_llm_baseline(_eval_path.parent / "eval_baseline.json")
    return JSONResponse(content=data)


def _current_llm_baseline(path: Path) -> dict | None:
    """The committed LLM-quality baseline, read from reports/eval_baseline.json (written by
    eval/run_eval.py --update-baseline) so the UI shows the measured number instead of
    hardcoded copy (it showed a stale 10.93/15 from a retired model). None if the file is
    absent or unreadable: the UI then shows no score rather than a wrong one."""
    try:
        b = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return {
        "judge_model": b.get("judge", {}).get("model"),
        "overall": b.get("overall"),
        "per_repo": {
            repo: {k: v.get(k) for k in ("n", "mean", "fabrication_rate", "floor_fail_rate")}
            for repo, v in (b.get("per_repo") or {}).items()
        },
        "cassette_hash": (b.get("cassette_hash") or "")[:12],
    }


# ---------------------------------------------------------------------------
# Structured access log helper
# ---------------------------------------------------------------------------

def _log_request(**fields) -> None:
    _access_logger.info("access", extra={"log_type": "access", **fields})


def _log_retrieval(request: Request, request_id: str, body: TriageRequest, meta: dict) -> None:
    """One structured record per /triage request with the retriever top-5 (rank order, scores
    to 4 dp) and classifier top-3, so a candidate revision's retrieval can be compared exactly
    with an offline reference (filter: jsonPayload.log_type="retrieval"). Numbers and labels
    only, never issue text. Never raises: observability must not break /triage."""
    try:
        _access_logger.info(
            "retrieval",
            extra={
                "log_type": "retrieval",
                "request_id": request_id,
                "repo": body.repo,
                "issue_number": body.issue_number,
                "classifier_top3": [c.get("label") for c in (meta.get("classifier_top3") or [])],
                "retrieval_top5": getattr(meta, "retrieval_top5", None) or [],
                "body_cleaned": bool(getattr(request.app.state, "clean_request_body", False)),
            },
        )
    except Exception:
        logger.warning("retrieval log failed", exc_info=True)
