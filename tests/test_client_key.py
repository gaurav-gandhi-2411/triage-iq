"""Rate-limit keys cannot be chosen by the client (spoofed X-Forwarded-For), and /triage has an
IP-independent daily cap."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from triage_iq.api.app import app, limiter
from triage_iq.api.client_key import client_key, global_daily_cap, trusted_hops


def _req(xff: str | None = None, peer: str = "10.0.0.1") -> Request:
    headers = [] if xff is None else [(b"x-forwarded-for", xff.encode())]
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("TRIAGE_XFF_TRUSTED_HOPS", raising=False)
    monkeypatch.delenv("TRIAGE_GLOBAL_DAILY_CAP", raising=False)


def test_spoofed_leading_entries_cannot_change_the_key():
    real = "198.51.100.7"  # what the Cloud Run front end appends
    keys = {client_key(_req(f"{spoof}, {real}"))
            for spoof in ("1.1.1.1", "2.2.2.2", "garbage", "1.1.1.1, 9.9.9.9", "::1")}
    assert keys == {real}
    assert client_key(_req(real)) == real  # no spoof at all: same key


def test_two_hops_behind_a_load_balancer():
    # ALB: "<whatever the client sent>, <client-ip>, <lb-ip>"
    with patch.dict("os.environ", {"TRIAGE_XFF_TRUSTED_HOPS": "2"}):
        assert client_key(_req("6.6.6.6, 198.51.100.7, 34.1.2.3")) == "198.51.100.7"
        assert client_key(_req("7.7.7.7, 198.51.100.7, 34.1.2.3")) == "198.51.100.7"


def test_bad_hops_value_falls_back_to_strict_default():
    for bad in ("0", "-3", "x"):
        with patch.dict("os.environ", {"TRIAGE_XFF_TRUSTED_HOPS": bad}):
            assert trusted_hops() == 1


def test_missing_or_short_header_uses_the_socket_peer():
    assert client_key(_req(None, peer="10.0.0.9")) == "10.0.0.9"
    assert client_key(_req("", peer="10.0.0.9")) == "10.0.0.9"
    with patch.dict("os.environ", {"TRIAGE_XFF_TRUSTED_HOPS": "2"}):
        assert client_key(_req("198.51.100.7", peer="10.0.0.9")) == "10.0.0.9"


def test_garbage_in_the_trusted_slot_shares_one_key():
    assert client_key(_req("1.1.1.1, not-an-ip")) == client_key(_req("2.2.2.2, also-bad"))


def test_ipv6_is_keyed_by_its_64():
    a = client_key(_req("2406:7400:12b:e621:e568:4b7b:7115:b5df"))
    b = client_key(_req("2406:7400:12b:e621:ffff:1:2:3"))
    assert a == b == "2406:7400:12b:e621::/64"
    assert client_key(_req("::ffff:198.51.100.7")) == "198.51.100.7"


def test_global_cap_default_and_override():
    assert global_daily_cap() == "40/day"
    with patch.dict("os.environ", {"TRIAGE_GLOBAL_DAILY_CAP": "3"}):
        assert global_daily_cap() == "3/day"
    with patch.dict("os.environ", {"TRIAGE_GLOBAL_DAILY_CAP": "junk"}):
        assert global_daily_cap() == "40/day"


def _store():
    from tests.test_api import _make_store

    return _make_store()


def _payload() -> dict:
    return {"repo": "microsoft/vscode", "title": "Crash", "body": "x", "issue_number": 1}


def _client(extra_env: dict):
    from triage_iq.config import get_settings

    get_settings.cache_clear()
    limiter._storage.reset()
    env = {"GROQ_API_KEY": "test-key-for-tests", "RATE_LIMIT_ENABLED": "true", **extra_env}
    return (
        patch.dict("os.environ", env),
        patch("triage_iq.api.app.ModelStore.load_all", return_value=_store()),
    )


def test_spoofed_header_does_not_bypass_the_per_ip_limit():
    env_patch, store_patch = _client({})
    with env_patch, store_patch, TestClient(app) as c:
        codes = [
            c.post("/triage", json=_payload(),
                   headers={"X-Forwarded-For": f"10.9.{i}.1, 198.51.100.7"}).status_code
            for i in range(11)
        ]
    assert codes[:10] == [200] * 10
    assert codes[10] == 429


def test_global_cap_holds_across_distinct_clients():
    env_patch, store_patch = _client({"TRIAGE_GLOBAL_DAILY_CAP": "3"})
    with env_patch, store_patch, TestClient(app) as c:
        codes = [
            c.post("/triage", json=_payload(),
                   headers={"X-Forwarded-For": f"198.51.100.{i}"}).status_code
            for i in range(5)
        ]
    assert codes == [200, 200, 200, 429, 429]
    limiter._storage.reset()


def test_access_log_carries_the_rate_key(capsys):
    env_patch, store_patch = _client({})
    with env_patch, store_patch, TestClient(app) as c:
        c.post("/triage", json=_payload(), headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.7"})
    assert '"rate_key": "198.51.100.7"' in capsys.readouterr().out
    limiter._storage.reset()

