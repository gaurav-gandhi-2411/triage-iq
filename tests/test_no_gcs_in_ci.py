"""No CI path may read from a GCS bucket.

Why: GCS egress to GitHub runners was the project's main cloud cost (649.9 GiB in Dec 2026,
850.9 GiB in Oct 2026; docs/COST_GUARDRAILS.md). CI now fetches model files from a GitHub
release (scripts/release_models.py). This test covers every workflow and local action, and every
script a workflow runs, since a script can download from GCS with no `gs://` in the YAML (the old
drift guard, scripts/verify_model_manifest.py, did exactly that).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GCS_READ = re.compile(
    r"gs://|gsutil|gcloud\s+storage|storage\.googleapis\.com|"
    r"from\s+google\.cloud\s+import\s+storage|google\.cloud\.storage|storage\.Client\("
)
SCRIPT_REF = re.compile(r"\b((?:scripts|tools|deploy|eval)/[\w./-]+\.(?:py|sh))\b")


def _ci_files() -> list[Path]:
    gh = ROOT / ".github"
    return sorted(
        [
            *gh.glob("workflows/*.yml"),
            *gh.glob("workflows/*.yaml"),
            *gh.glob("actions/**/*.yml"),
            *gh.glob("actions/**/*.yaml"),
        ]
    )


def _live_lines(text: str) -> list[str]:
    """Lines that execute: YAML comments (incl. paused, commented-out triggers) are skipped."""
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def offenders(text: str) -> list[str]:
    return [ln.strip() for ln in _live_lines(text) if GCS_READ.search(ln)]


def test_detector_catches_the_shapes_it_must():
    for bad in (
        'gsutil -m cp "gs://b/x" data/',
        "gcloud storage cp gs://b/x .",
        "  gcloud  storage cat x",
        "from google.cloud import storage",
        "c = storage.Client()",
        "curl https://storage.googleapis.com/b/x",
    ):
        assert offenders(bad), bad
    assert not offenders("# gsutil cp gs://b/x (paused)\npython3 scripts/release_models.py")


def test_ci_files_exist():
    assert len(_ci_files()) >= 6


@pytest.mark.parametrize("path", _ci_files(), ids=lambda p: p.name)
def test_workflow_has_no_gcs_read(path: Path):
    found = offenders(path.read_text("utf-8"))
    assert not found, f"{path.relative_to(ROOT)} reads GCS: {found}"


def _scripts_run_by_ci() -> list[Path]:
    refs = set()
    for wf in _ci_files():
        for ln in _live_lines(wf.read_text("utf-8")):
            refs.update(SCRIPT_REF.findall(ln))
    return sorted(ROOT / r for r in refs if (ROOT / r).is_file())


def test_scripts_run_by_ci_were_found():
    names = {p.name for p in _scripts_run_by_ci()}
    assert "release_models.py" in names
    assert "verify_model_manifest.py" not in names  # re-downloaded every file from GCS


@pytest.mark.parametrize("path", _scripts_run_by_ci(), ids=lambda p: p.name)
def test_script_run_by_ci_has_no_gcs_read(path: Path):
    found = offenders(path.read_text("utf-8"))
    assert not found, f"{path.relative_to(ROOT)} (run by CI) reads GCS: {found}"
