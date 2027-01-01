"""No CI path may read from a GCS bucket.

Why: GCS egress to GitHub runners was the project's main cloud cost (649.9 GiB in Dec 2026,
850.9 GiB in Oct 2026; docs/COST_GUARDRAILS.md). CI now fetches model files from a private
Hugging Face dataset (scripts/release_models.py). This test covers every workflow and local action,
and every script a workflow runs, since a script can download from GCS with no `gs://` in the YAML
(the old drift guard, scripts/verify_model_manifest.py, did exactly that).

It also follows what a CI-run script imports, because a clean entry point can import a GCS helper
(scripts/cloud_recording/pull_bundle.py does `from gcs_state import open_bucket`). It pins the
inventory of files that touch GCS (KNOWN_GCS_FILES), so a new one has to be added on purpose.
And it fails if any CI line names one of them by path, file name or module name.
"""

from __future__ import annotations

import ast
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


# The model files moved off a public GitHub release (it held scraped issue text) to a private HF
# dataset that scripts/release_models.py reads with HF_TOKEN. A workflow or action step fetching
# from a GitHub release or raw.githubusercontent.com would reopen that path with no token.
PUBLIC_FETCH = re.compile(
    r"releases/download|gh\s+release\s+download|raw\.githubusercontent\.com|"
    r"api\.github\.com/repos/\S*/releases"
)


def public_fetches(text: str) -> list[str]:
    return [ln.strip() for ln in _live_lines(text) if PUBLIC_FETCH.search(ln)]


def test_public_fetch_detector_catches_the_shapes_it_must():
    for bad in (
        "curl -L https://github.com/x/y/releases/download/t/f -o f",
        "gh release download models-abc --dir data",
        "wget https://raw.githubusercontent.com/x/y/main/f.pkl",
        "curl https://api.github.com/repos/x/y/releases/tags/t",
    ):
        assert public_fetches(bad), bad
    assert not public_fetches("# gh release download t (old)\npython3 scripts/release_models.py")


@pytest.mark.parametrize("path", _ci_files(), ids=lambda p: p.name)
def test_workflow_has_no_public_release_fetch(path: Path):
    found = public_fetches(path.read_text("utf-8"))
    assert not found, f"{path.relative_to(ROOT)} fetches from a public release: {found}"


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


# Every first-party file that touches GCS today. None is run by CI. They stay for manual
# operator use (bucket setup, publishing, the paused cloud-recording job). Adding a file here is a
# reviewed decision; wiring one of them into a workflow fails the tests below.
KNOWN_GCS_FILES = frozenset(
    {
        "deploy/scripts/setup_gcp.sh",
        "deploy/scripts/upload_models.sh",
        "scripts/cloud_recording/job_entrypoint.py",
        "scripts/cloud_recording/pull_bundle.py",
        "scripts/publish_models.py",
        "scripts/verify_model_manifest.py",
        "scripts/vscode_gold_expansion.py",
        "tools/groq_budget/gcs_state.py",
    }
)
_CODE_DIRS = ("scripts", "tools", "deploy", "eval", "src", "docker")
_CODE_SUFFIXES = {".py", ".sh", ".ps1", ".bash"}
PY_MODULE_REF = re.compile(r"\bpython3?\s+(?:-\w+\s+)*-m\s+([\w.]+)")


def _first_party_code(root: Path) -> list[Path]:
    out = []
    for d in _CODE_DIRS:
        base = root / d
        if base.is_dir():
            out += [p for p in base.rglob("*") if p.is_file() and p.suffix in _CODE_SUFFIXES]
    return sorted(out)


def gcs_files(root: Path) -> set[str]:
    return {
        p.relative_to(root).as_posix()
        for p in _first_party_code(root)
        if offenders(p.read_text("utf-8", errors="replace"))
    }


def test_gcs_inventory_is_pinned():
    found = gcs_files(ROOT)
    assert found == KNOWN_GCS_FILES, (
        f"new GCS-touching files: {sorted(found - KNOWN_GCS_FILES)}; "
        f"no longer touching GCS: {sorted(KNOWN_GCS_FILES - found)}. Update KNOWN_GCS_FILES on "
        "purpose, and keep every one of them out of CI."
    )


def _names_for(rel: str) -> list[re.Pattern[str]]:
    p = Path(rel)
    dotted = ".".join(p.with_suffix("").parts)
    words = {rel, p.name, p.stem, dotted, dotted.removeprefix("src.")}
    return [re.compile(rf"(?<![\w.-]){re.escape(w)}(?![\w-])") for w in words]


def ci_lines_naming_gcs_files(ci_files: list[Path], known: set[str]) -> list[str]:
    hits = []
    for wf in ci_files:
        for ln in _live_lines(wf.read_text("utf-8")):
            for rel in sorted(known):
                if any(pat.search(ln) for pat in _names_for(rel)):
                    hits.append(f"{wf.name}: {ln.strip()} -> {rel}")
    return hits


def test_no_ci_line_names_a_gcs_file():
    hits = ci_lines_naming_gcs_files(_ci_files(), set(KNOWN_GCS_FILES))
    assert not hits, f"CI references a GCS-touching file: {hits}"


def _module_file(root: Path, dotted: str) -> Path | None:
    parts = dotted.split(".")
    for base in (root, root / "src"):
        f = base.joinpath(*parts)
        for cand in (f.with_suffix(".py"), f / "__init__.py"):
            if cand.is_file():
                return cand
    return None


def _imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text("utf-8", errors="replace"))
    except SyntaxError:
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def ci_import_closure(root: Path, entry: list[Path]) -> set[Path]:
    """Entry scripts plus every first-party module they import, transitively. Bare names
    (`from gcs_state import ...`, made importable by sys.path.insert) resolve to ANY first-party
    file with that stem: an over-approximation, so the check errs towards failing."""
    by_stem: dict[str, list[Path]] = {}
    for p in _first_party_code(root):
        if p.suffix == ".py":
            by_stem.setdefault(p.stem, []).append(p)
    seen: set[Path] = set()
    todo = [p for p in entry if p.suffix == ".py"]
    seen.update(entry)
    while todo:
        cur = todo.pop()
        for name in _imports(cur):
            targets = []
            f = _module_file(root, name)
            if f is not None:
                targets.append(f)
            if "." not in name:
                targets += by_stem.get(name, [])
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
    return seen


def _ci_entry_points(root: Path, ci_files: list[Path]) -> list[Path]:
    entry = set()
    for wf in ci_files:
        for ln in _live_lines(wf.read_text("utf-8")):
            entry.update(root / r for r in SCRIPT_REF.findall(ln) if (root / r).is_file())
            for mod in PY_MODULE_REF.findall(ln):
                f = _module_file(root, mod)
                if f is not None and root in f.parents:
                    entry.add(f)
    return sorted(entry)


def test_nothing_ci_runs_imports_a_gcs_file():
    closure = ci_import_closure(ROOT, _ci_entry_points(ROOT, _ci_files()))
    rels = {p.relative_to(ROOT).as_posix() for p in closure}
    assert "scripts/release_models.py" in rels  # the walk found the real entry points
    bad = sorted(rels & KNOWN_GCS_FILES)
    assert not bad, f"a script CI runs imports a GCS-touching file: {bad}"
    dirty = sorted(r for r in rels if offenders((ROOT / r).read_text("utf-8", errors="replace")))
    assert not dirty, f"code reachable from CI reads GCS: {dirty}"


def test_guards_catch_a_gcs_helper_wired_back_in(tmp_path: Path):
    """Planted defects, one per shape: a workflow line naming a GCS script by path, by
    `python -m` module, and a clean entry script that imports a GCS helper by bare name."""
    (tmp_path / "scripts" / "cloud").mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gcs_state.py").write_text("from google.cloud import storage\n")
    (tmp_path / "scripts" / "clean.py").write_text("import sys\nfrom gcs_state import x\n")
    wf = tmp_path / "wf.yml"
    known = gcs_files(tmp_path)
    assert known == {"tools/gcs_state.py"}
    for line in (
        "run: python tools/gcs_state.py",
        "run: python -m tools.gcs_state",
        "run: python3 gcs_state.py --bucket b",
    ):
        wf.write_text(f"jobs:\n  steps:\n    - {line}\n")
        assert ci_lines_naming_gcs_files([wf], known), line
    wf.write_text("    - run: python scripts/clean.py\n")
    assert not ci_lines_naming_gcs_files([wf], known)
    closure = ci_import_closure(tmp_path, _ci_entry_points(tmp_path, [wf]))
    assert tmp_path / "tools" / "gcs_state.py" in closure
    wf.write_text("    # run: python tools/gcs_state.py (paused)\n")
    assert not ci_lines_naming_gcs_files([wf], known)
