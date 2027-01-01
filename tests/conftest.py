import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "real_manifest_check: run loader._check_manifest_drift for real in this test"
    )


@pytest.fixture(autouse=True)
def _skip_startup_manifest_check(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """The startup manifest check fails closed (no manifest, or a mismatch, stops load_all).

    Many tests drive ModelStore.load_all over an empty tmp_path with the loaders stubbed: they test
    flag routing, not artifact integrity, and have no manifest. They get a no-op check. Tests of the
    check itself (tests/test_startup_manifest_guard.py) carry @pytest.mark.real_manifest_check.
    Test modules import the loader at collection, so it is in sys.modules before any test runs; a
    test that imported it later would run the real check and fail loudly, not pass silently.
    """
    if request.node.get_closest_marker("real_manifest_check"):
        return
    loader = sys.modules.get("triage_iq.api.loader")
    if loader is not None:
        monkeypatch.setattr(loader, "_check_manifest_drift", lambda data_dir: None)
