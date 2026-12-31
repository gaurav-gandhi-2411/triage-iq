"""Rate-limit keys that a client cannot choose.

Why: the limiter keyed on the FIRST X-Forwarded-For entry, which the client writes. Sending
`X-Forwarded-For: <random>` gave every request a fresh key, so the per-IP /triage limits
(10/hour, 30/day) did not hold, and each request spends ~3.4-4.5K tokens of the shared Groq
free-tier pool.

A proxy APPENDS to X-Forwarded-For, so only the right-hand entries were written by
infrastructure. Google's Application Load Balancer appends "<client-ip>,<lb-ip>" after
whatever the client sent, and says earlier values are not verified
(cloud.google.com/load-balancing/docs/https). For a direct *.run.app URL Google's docs that
could be read on 2026-12-31 do not state the position, so the entry used is configurable:

    TRIAGE_XFF_TRUSTED_HOPS=1   (default) rightmost entry: a direct Cloud Run URL
    TRIAGE_XFF_TRUSTED_HOPS=2   second from the right: behind an external Application LB

If the default is wrong for the platform, the rightmost entry is a Google address shared by all
clients: the per-IP limit then acts as one global limit (stricter, never looser). Verify after
the next deploy: send `X-Forwarded-For: 203.0.113.9` and check that the access log's
`rate_key` equals the request log's httpRequest.remoteIp, not 203.0.113.9.

IPv6 clients are keyed by their /64, since one host can rotate through a whole /64.
"""

from __future__ import annotations

import ipaddress
import os

from fastapi import Request

_DEFAULT_HOPS = 1
GLOBAL_KEY = "global"


def trusted_hops() -> int:
    """TRIAGE_XFF_TRUSTED_HOPS, read per call so tests and a redeploy can change it. A bad
    value falls back to 1 (the strict choice for a direct Cloud Run URL)."""
    try:
        hops = int(os.environ.get("TRIAGE_XFF_TRUSTED_HOPS", _DEFAULT_HOPS))
    except ValueError:
        return _DEFAULT_HOPS
    return hops if hops >= 1 else _DEFAULT_HOPS


def _normalise(raw: str) -> str | None:
    try:
        ip = ipaddress.ip_address(raw.strip().strip("[]"))
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.IPv6Network((ip, 64), strict=False))
    return str(ip)


def client_key(request: Request) -> str:
    """The per-client rate-limit key: the infrastructure-written X-Forwarded-For entry, else
    the socket peer. Never the client-written part of the header."""
    hops = trusted_hops()
    xff = request.headers.get("x-forwarded-for", "")
    entries = [e for e in (p.strip() for p in xff.split(",")) if e]
    if len(entries) >= hops:
        key = _normalise(entries[-hops])
        # An unparseable infrastructure entry should not happen; share one key rather than let
        # garbage create a fresh key per request.
        return key or "invalid-forwarded-for"
    peer = request.client.host if request.client else ""
    return _normalise(peer) or "unknown"


def global_key(request: Request) -> str:  # noqa: ARG001 -- slowapi passes the request
    """One key for every caller: the IP-independent daily cap on /triage."""
    return GLOBAL_KEY


def global_daily_cap() -> str:
    """TRIAGE_GLOBAL_DAILY_CAP requests per day across all callers (per instance).

    Sized to the Groq free tier: the shared pool is ~200K tokens/day and a /triage call
    measured ~3.4-4.5K tokens (scripts/groq_tpd_estimate.py), so 40 calls use at most ~180K
    and leave ~20K for the deploy smoke test (~6K each). The counter is in memory, per
    instance: with --max-instances 1 it is global; with N instances the bound is N x cap, and
    it restarts when an instance cold-starts. Groq's own TPD stays the hard backstop (a 429
    there degrades to the signals-only plan; the free tier does not bill).
    """
    try:
        cap = int(os.environ.get("TRIAGE_GLOBAL_DAILY_CAP", "40"))
    except ValueError:
        cap = 40
    return f"{max(cap, 1)}/day"
