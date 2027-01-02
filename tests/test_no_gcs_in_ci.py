"""CI guards: what a GitHub runner may read, sign in to, or publish.

Rules (each fails the build; none only warns). Scope of every rule: all workflows and local
actions, plus every first-party file a workflow runs or imports (ci_import_closure):
  R1  no read from Cloud Storage (gs://, gsutil, gcloud storage, google.cloud.storage).
  R2  no download from a public GitHub release, raw.githubusercontent.com, or the releases API.
  R2b no read of any release of this repo, draft or published: downloader actions, Octokit
      release calls, `gh release view/list`, the asset CDN hosts, GraphQL release fields.
  R3  no Artifact Registry / container registry use outside deploy.yml; deploy.yml may build and
      push but never pull; no Dockerfile FROM a registry image.
  R4  no GCP sign-in (auth action, WIF, id-token: write) outside deploy.yml.
  R5  no model, index or training data in an unencrypted artifact, cache or release asset (the
      inventory of uploads is pinned; the one encrypted cache is checked line by line); no release
      created or edited from CI; no huggingface_hub download helper in CI-reachable code.
The rest of this docstring is the original R1 rationale.

No CI path may read from a GCS bucket.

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
import functools
import os
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _gcloud(group: str) -> str:
    """`gcloud [flags|alpha|beta] <group>`: global flags may sit between gcloud and the group."""
    return rf"gcloud\s+(?:(?:-\S+(?:\s+(?!{group}\b)[^-\s]\S*)?|alpha|beta)\s+)*{group}\b"


# storage.googleapis.com/network/... is the Cloud Monitoring metric namespace (bytes-sent metric
# type, read by the daily cost monitor), not an API path. A URL form (//storage.googleapis.com/...)
# is always a read, even for a bucket that happens to be called "network".
GCS_READ = re.compile(
    rf"gs://|gsutil|{_gcloud('storage')}|(?:https?:)?//storage\.googleapis\.com|"
    r"storage\.googleapis\.com(?!/network/)|storage\.cloud\.google\.com|"
    r"www\.googleapis\.com/(?:storage|upload/storage|download/storage)|"
    r"from\s+google\.cloud\s+import\s+storage|google\.cloud\.storage|storage\.Client\(|\bgcsfs\b",
    re.I,
)
# A script a workflow runs: a first-party path (.github/ included), or any path after an interpreter.
SCRIPT_REF = re.compile(
    r"(?<![\w-])(?:\./)?((?:scripts|tools|deploy|eval|\.github)/[\w./-]+\.(?:py|sh|bash|ps1))\b"
)
INTERP_REF = re.compile(
    r"\b(?:bash|sh|zsh|python3?|pwsh|powershell|source)\s+(?:-[\w-]+\s+)*"
    r"(?:\./)?([\w.][\w./-]*\.(?:py|sh|bash|ps1))\b"
)
LOCAL_USES = re.compile(r"^(?:-\s*)?uses\s*:\s*['\"]?(\./[^\s'\"#]*)")
MAKE_CMD = re.compile(r"(?<![\w./$-])g?make(?![\w./-])")


def _live_lines(text: str) -> list[str]:
    """Lines that execute: YAML comments (incl. paused, commented-out triggers) are skipped, and
    backslash (or PowerShell backtick) continuations are joined, so a command split over several
    lines is one line and a pattern cannot hide at the join."""
    out: list[str] = []
    cur = ""
    for raw in text.splitlines():
        if not cur and raw.lstrip().startswith("#"):
            continue
        if raw.rstrip().endswith(("\\", "`")):
            cur += raw.rstrip()[:-1].strip() + " "
            continue
        out.append((cur + raw.strip()).strip())
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def _local_actions(root: Path, seeds: list[Path]) -> set[Path]:
    """Files named by `uses: ./<any path>` (a dir holding action.yml/.yaml, or a local reusable
    workflow), followed transitively."""
    found: set[Path] = set()
    todo = list(seeds)
    while todo:
        for ln in _live_lines(todo.pop().read_text("utf-8")):
            if not (m := LOCAL_USES.match(ln)):
                continue
            target = Path(os.path.normpath(root / m.group(1)))
            for cand in (target, target / "action.yml", target / "action.yaml"):
                if cand.is_file() and root in cand.parents and cand not in {*seeds, *found}:
                    found.add(cand)
                    todo.append(cand)
    return found


def _ci_files(root: Path = ROOT) -> list[Path]:
    gh = root / ".github"
    seeds = [
        *gh.glob("workflows/*.yml"),
        *gh.glob("workflows/*.yaml"),
        *gh.glob("actions/**/*.yml"),
        *gh.glob("actions/**/*.yaml"),
    ]
    return sorted({*seeds, *_local_actions(root, seeds)})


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
        "gcloud alpha storage ls",
        "gcloud beta  storage cp a b",
        "gcloud --project=p storage ls",
        "gcloud --quiet --project p storage ls",
        "gcloud \\\n  storage cp x y",  # backslash continuation is joined
        "gsutil \\\n  -m cp x y",
        "curl https://storage.cloud.google.com/b/o",
        "curl https://www.googleapis.com/storage/v1/b/x/o/y?alt=media",
        "curl https://www.googleapis.com/upload/storage/v1/b/x/o",
        "curl https://www.googleapis.com/download/storage/v1/b/x/o/y",
        "import gcsfs",
        "fs = gcsfs.GCSFileSystem()",
        "CURL https://STORAGE.GOOGLEAPIS.COM/b/x",
        # a bucket that happens to be called "network" is still a read
        "curl https://storage.googleapis.com/network/obj",
        'q "storage.googleapis.com/network/sent_bytes_count" https://storage.googleapis.com/b/o',
    ):
        assert offenders(bad), bad
    assert not offenders("# gsutil cp gs://b/x (paused)\npython3 scripts/release_models.py")
    # the Cloud Monitoring metric type (daily cost monitor) is the only exemption
    for metric in (
        'filter=metric.type="storage.googleapis.com/network/sent_bytes_count"',
        "q storage.googleapis.com/network/received_bytes_count resource.label.bucket_name",
    ):
        assert not offenders(metric), metric
    assert not offenders("gcloud run deploy --source storage")
    assert not offenders("gcloud --project p run deploy api")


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
    r"uploads\.github\.com|gh\s+api\b.*(?:/releases|\breleases\s*[({])|"
    r"api\.github\.com/repos/\S*/releases",
    re.I,
)


def public_fetches(text: str) -> list[str]:
    return [ln.strip() for ln in _live_lines(text) if PUBLIC_FETCH.search(ln)]


def test_public_fetch_detector_catches_the_shapes_it_must():
    for bad in (
        "curl -L https://github.com/x/y/releases/download/t/f -o f",
        "gh release download models-abc --dir data",
        "wget https://raw.githubusercontent.com/x/y/main/f.pkl",
        "curl https://api.github.com/repos/x/y/releases/tags/t",
        "gh api -H 'Accept: application/octet-stream' repos/x/y/releases/assets/1",
        "gh api --paginate --jq .[] repos/x/y/releases",
        "gh api graphql -f query='{ repository(name: \"y\") { releases(first: 1) { id } } }'",
        "gh \\\n  release \\\n  download t",
        "GH Release Download t",
    ):
        assert public_fetches(bad), bad
    assert not public_fetches("gh api repos/x/y/actions/runs --jq .workflow_runs")
    assert not public_fetches("# gh release download t (old)\npython3 scripts/release_models.py")


@pytest.mark.parametrize("path", _ci_files(), ids=lambda p: p.name)
def test_workflow_has_no_public_release_fetch(path: Path):
    found = public_fetches(path.read_text("utf-8"))
    assert not found, f"{path.relative_to(ROOT)} fetches from a public release: {found}"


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
_CODE_DIRS = ("scripts", "tools", "deploy", "eval", "src", "docker", ".github")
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
    seen: set[Path] = set(entry)
    todo = list(entry)
    while todo:
        cur = todo.pop()
        targets: list[Path] = []
        if cur.suffix == ".py":
            for name in _imports(cur):
                f = _module_file(root, name)
                if f is not None:
                    targets.append(f)
                if "." not in name:
                    targets += by_stem.get(name, [])
        else:  # a shell script or Makefile: follow the scripts, modules and make it runs
            for ln in _live_lines(cur.read_text("utf-8", errors="replace")):
                targets += _refs_in_line(root, ln)
        for t in targets:
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen


def _resolve_ref(root: Path, ref: str) -> Path | None:
    p = Path(os.path.normpath(root / ref))
    return p if p.is_file() and root in p.parents else None


def _makefiles(root: Path) -> set[Path]:
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__", ".tox"}
    found: set[Path] = set()
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        found |= {
            Path(cur) / f
            for f in files
            if f.lower() in {"makefile", "gnumakefile"} or f.endswith(".mk")
        }
    return found


def _refs_in_line(root: Path, ln: str) -> set[Path]:
    """First-party files one CI line runs: script paths, `python -m` modules, and every Makefile
    when the line runs make (which target runs is not followed: all of them are scanned)."""
    out = {
        f
        for r in (*SCRIPT_REF.findall(ln), *INTERP_REF.findall(ln))
        if (f := _resolve_ref(root, r))
    }
    for mod in PY_MODULE_REF.findall(ln):
        f = _module_file(root, mod)
        if f is not None and root in f.parents:
            out.add(f)
    if MAKE_CMD.search(ln):
        out |= _makefiles(root)
    return out


def _ci_entry_points(root: Path, ci_files: list[Path]) -> list[Path]:
    entry: set[Path] = set()
    for wf in ci_files:
        for ln in _live_lines(wf.read_text("utf-8")):
            entry |= _refs_in_line(root, ln)
    return sorted(entry)


def _scripts_run_by_ci() -> list[Path]:
    return _ci_entry_points(ROOT, _ci_files())


def test_scripts_run_by_ci_were_found():
    names = {p.name for p in _scripts_run_by_ci()}
    assert "release_models.py" in names
    assert "verify_model_manifest.py" not in names  # re-downloaded every file from GCS


@pytest.mark.parametrize("path", _scripts_run_by_ci(), ids=lambda p: p.name)
def test_script_run_by_ci_has_no_gcs_read(path: Path):
    found = offenders(path.read_text("utf-8"))
    assert not found, f"{path.relative_to(ROOT)} (run by CI) reads GCS: {found}"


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


def _plant(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, "utf-8")


def _closure_rels(root: Path) -> set[str]:
    closure = ci_import_closure(root, _ci_entry_points(root, _ci_files(root)))
    return {p.relative_to(root).as_posix() for p in closure}


BAD_SH = "gsutil cp gs://b/x .\n"


def test_scan_surfaces_cover_github_scripts_and_interpreter_forms(tmp_path: Path):
    """Reviewer shapes 1 and 7: a script under .github/, and `bash|sh|python3 <any path>`."""
    for i, run in enumerate(
        (
            "bash .github/scripts/x.sh",
            "sh ./.github/scripts/x.sh",
            "./.github/scripts/x.sh",
            "python3 .github/scripts/y.py",
            "bash ci/x.sh",
            "python -u ci/y.py",
            "bash -e \\\n  ci/x.sh",
        )
    ):
        root = tmp_path / f"r{i}"
        _plant(
            root,
            {
                ".github/workflows/w.yml": f"jobs:\n  j:\n    steps:\n      - run: {run}\n",
                ".github/scripts/x.sh": BAD_SH,
                ".github/scripts/y.py": "from google.cloud import storage\n",
                "ci/x.sh": BAD_SH,
                "ci/y.py": "import gcsfs\n",
            },
        )
        rels = _closure_rels(root)
        assert rels & {".github/scripts/x.sh", ".github/scripts/y.py", "ci/x.sh", "ci/y.py"}, run
        assert any(offenders((root / r).read_text("utf-8")) for r in rels if r.count("/")), run
    # .github is in the first-party inventory, so a GCS-touching helper there is pinned too
    assert gcs_files(tmp_path / "r0") >= {".github/scripts/x.sh", ".github/scripts/y.py"}


def test_scan_surfaces_cover_any_local_action_path(tmp_path: Path):
    """Reviewer shape 2: `uses: ./<any path>` resolves action.yml or action.yaml there."""
    _plant(
        tmp_path,
        {
            ".github/workflows/w.yml": (
                "jobs:\n  j:\n    steps:\n      - uses: ./ci/act\n      - uses: './other/a2'\n"
            ),
            "ci/act/action.yml": "runs:\n  using: composite\n  steps:\n    - uses: ./deep/a3\n",
            "other/a2/action.yaml": "runs:\n  using: composite\n  steps: []\n",
            "deep/a3/action.yml": "runs:\n  using: composite\n  steps: []\n",
        },
    )
    rels = {p.relative_to(tmp_path).as_posix() for p in _ci_files(tmp_path)}
    assert {"ci/act/action.yml", "other/a2/action.yaml", "deep/a3/action.yml"} <= rels


def test_scan_surfaces_cover_makefiles_only_when_ci_runs_make(tmp_path: Path):
    """Reviewer shape 3: a workflow running make pulls the Makefile (and what it runs) in scope."""
    files = {
        "Makefile": "test:\n\tpython scripts/helper.py\nfetch:\n\tgsutil cp gs://b/x .\n",
        "scripts/helper.py": "import gcsfs\n",
    }
    _plant(tmp_path, {".github/workflows/w.yml": "      - run: make test\n", **files})
    rels = _closure_rels(tmp_path)
    assert {"Makefile", "scripts/helper.py"} <= rels
    assert offenders((tmp_path / "Makefile").read_text("utf-8"))
    _plant(tmp_path, {".github/workflows/w.yml": "      - run: echo nothing to build\n"})
    assert "Makefile" not in _closure_rels(tmp_path)


def test_a_folded_run_block_is_refused():
    """A `run: >` block is joined by YAML but not by the line scan, so `gcloud`/`storage` on two
    lines would pass. Only literal `|` blocks and one-line values are allowed."""
    bad = "jobs:\n  j:\n    steps:\n      - run: >\n          gcloud\n          storage cp a b\n"
    assert folded_run_blocks(bad)
    assert folded_run_blocks("a:\n  - run: 'gcloud\n      storage cp a b'\n")
    assert folded_run_blocks("a:\n  - run: gcloud\n      storage cp a b\n")  # plain, multi-line
    assert not folded_run_blocks("a:\n  - run: |\n      gcloud \\\n        ls\n  - run: echo hi\n")


@pytest.mark.parametrize("path", _ci_files(), ids=lambda p: p.name)
def test_run_blocks_are_literal_or_one_line(path: Path):
    assert not (v := folded_run_blocks(path.read_text("utf-8"))), f"{path.name}: {v}"


# ---------------------------------------------------------------------------------------------
# Rules R2-R5 (added after the Dec 2026 incident review). Scope of each: every workflow and local
# action (_ci_files()) AND every first-party file reachable from them (_ci_reachable()). A rule
# that only read the YAML would miss a script doing the same thing, which is how the GCS read
# survived the first fix.
# ---------------------------------------------------------------------------------------------
DEPLOY = ".github/workflows/deploy.yml"
MODELS_ACTION = ".github/actions/models/action.yml"

# R4: the single file allowed to sign in to GCP. Adding a file here is a reviewed decision: the
# Workload Identity Federation provider condition also only admits deploy.yml on refs/heads/main,
# so a second file would need the GCP side changed too.
GCP_AUTH_ALLOWED = {".github/workflows/deploy.yml"}


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


@functools.lru_cache(maxsize=1)
def _ci_reachable() -> tuple[Path, ...]:
    """First-party code CI runs or imports (entry scripts plus their import closure)."""
    return tuple(sorted(ci_import_closure(ROOT, _ci_entry_points(ROOT, _ci_files()))))


def _scope() -> dict[str, str]:
    """rel path -> text for every CI file and every file reachable from CI."""
    out = {}
    for p in [*_ci_files(), *_ci_reachable()]:
        out[_rel(p)] = p.read_text("utf-8", errors="replace")
    return out


def _dockerfiles(root: Path) -> list[Path]:
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__", ".tox"}
    found = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        found += [Path(cur) / f for f in files if f.startswith("Dockerfile")]
    return sorted(found)


def _hits(pattern: re.Pattern[str], text: str) -> list[str]:
    return [ln.strip() for ln in _live_lines(text) if pattern.search(ln)]


# ---- R2: no public GitHub release fetch (workflows, actions AND reachable code) -----------
# PUBLIC_FETCH (defined above) also covers uploads.github.com and `gh api .../releases`.


def test_public_fetch_detector_also_catches_upload_and_api_shapes():
    for bad in (
        "curl -T f https://uploads.github.com/repos/o/r/releases/1/assets?name=f",
        "gh api repos/o/r/releases/latest",
        'gh api "repos/o/r/releases/tags/t" --jq .assets',
        'urllib.request.urlopen("https://github.com/o/r/releases/download/t/f")',
    ):
        assert public_fetches(bad), bad
    assert not public_fetches('gh api "repos/o/r/actions/runs/1/artifacts" --jq .artifacts')


def test_nothing_reachable_from_ci_fetches_a_public_release():
    bad = {rel: public_fetches(t) for rel, t in _scope().items() if public_fetches(t)}
    assert not bad, f"CI (or code it runs) fetches from a public GitHub release: {bad}"


# ---- R2b: no read of ANY release of this repo, draft or published --------------------------
# A draft release is invisible to the public, but a workflow's GITHUB_TOKEN can still list it and
# download its assets; both draft releases that held scraped data were deleted on 2027-01-02 and
# their files moved to private HF datasets. PUBLIC_FETCH covers the URL and `gh release download`
# shapes; these are the other ways a step reaches a release: a downloader action, the Octokit
# release calls in actions/github-script, `gh release view/list` (they return asset URLs), the asset
# CDN hosts, the expanded_assets page, a `${{ github.repository }}/releases` URL, and GraphQL.
ANY_RELEASE_READ = re.compile(
    r"uses:\s*['\"]?[\w.-]+/[\w.-]*release[\w.-]*|"
    r"\b(?:getRelease(?:ByTag|Asset)?|getLatestRelease|listReleases|listReleaseAssets|"
    r"downloadReleaseAsset|releaseAssets)\b|"
    r"\brepos\.\w*[Rr]elease|"
    r"gh\s+release\s+(?:view|list)\b|"
    r"(?:release-assets|objects)\.githubusercontent\.com|"
    r"/releases/(?:download|assets|tags|latest|expanded_assets)\b|"
    r"\}\}/releases\b|"
    r"\brelease\s*\(\s*tagName",
    re.I,
)


def any_release_reads(text: str) -> list[str]:
    return [
        ln.strip()
        for ln in _live_lines(text)
        if ANY_RELEASE_READ.search(ln) or PUBLIC_FETCH.search(ln)
    ]


def test_any_release_detector_catches_draft_and_published_shapes():
    for bad in (
        "uses: robinraju/release-downloader@v1.11",
        "uses: dsaltares/fetch-gh-release-asset@1.1.2",
        "- uses: 'Legion2/download-release-action@v2'",
        "await github.rest.repos.getReleaseByTag({owner, repo, tag: 'models-x'})",
        "const a = await github.rest.repos.listReleaseAssets({owner, repo, release_id})",
        "github.request('GET /repos/{owner}/{repo}/releases/assets/{asset_id}', opts)",
        "octokit.repos.getReleaseAsset({ owner, repo, asset_id, headers })",
        "gh release view vscode-retrain-data --json assets -q '.assets[].url'",
        "gh release list --limit 5",
        "curl -L https://release-assets.githubusercontent.com/github-production-release-asset/1",
        "curl -L https://objects.githubusercontent.com/github-production-release-asset-2e65be/1",
        "curl https://github.com/o/r/releases/expanded_assets/t",
        'curl -L "${{ github.server_url }}/${{ github.repository }}/releases/download/t/f"',
        "wget ${{ github.server_url }}/${{ github.repository }}/releases",
        "gh api graphql -f query='{ repository { release(tagName: \"t\") { releaseAssets { id } } } }'",
        "GH RELEASE VIEW t",
    ):
        assert any_release_reads(bad), bad
    for good in (
        "uses: actions/checkout@v4",
        "uses: ./.github/actions/models",
        "gh pr view 1 --json title",
        "python3 scripts/release_models.py --repo gauravgandhi2411/triageiq-ci-models",
        "# gh release view t (retired)",
    ):
        assert not any_release_reads(good), good


def test_nothing_reachable_from_ci_reads_any_release_draft_or_published():
    bad = {rel: any_release_reads(t) for rel, t in _scope().items() if any_release_reads(t)}
    assert not bad, (
        f"CI (or code it runs) reads a GitHub release (draft or published): {bad}. Release "
        "assets are reachable with the workflow token even as drafts; read from the private HF "
        "dataset instead, as #444 does."
    )


# ---- R3: no Artifact Registry / container registry pull on a runner -------------------------
# Every Artifact Registry host is <location>-<format>.pkg.dev (docker, python, npm, maven, go, apt,
# yum, kfp) or <format>.pkg.dev for multi-region, so any *.pkg.dev name is a registry.
REGISTRY = re.compile(
    rf"\bpkg\.dev\b|artifactregistry\.googleapis\.com|(?<![\w.])(?:[a-z]+\.)?gcr\.io\b|"
    rf"configure-docker|{_gcloud('artifacts')}",
    re.I,
)
ALWAYS_PULL = re.compile(
    r"docker\s+(?:image\s+)?pull|docker\s+compose\s+pull|\bcrane\s+(?:pull|export)|\bskopeo\s+copy",
    re.I,
)
LOCAL_RUN = re.compile(r"docker\s+(?:container\s+)?(?:run|create)\b", re.I)
IMAGE_VAR = re.compile(r"\$\{?IMAGE\b\}?|\$\{\{\s*env\.IMAGE\s*\}\}")
CACHE_FROM = re.compile(r"--cache-from(?:=|\s+)(\S+)")


def _deploy_pull_hits(text: str) -> list[str]:
    """deploy.yml builds and pushes; it never pulls. A pull is `docker pull` and friends, a
    `docker run|create` of the registry image (REGISTRY or the IMAGE variable on the same command;
    a locally built tag is fine), and a --cache-from that is not a gha or local cache."""
    out = []
    for ln in _live_lines(text):
        pulls = ALWAYS_PULL.search(ln) or (
            LOCAL_RUN.search(ln) and (REGISTRY.search(ln) or IMAGE_VAR.search(ln))
        )
        remote_cache = any(
            not v.strip("'\"").startswith(("type=gha", "type=local"))
            for v in CACHE_FROM.findall(ln)
        )
        if pulls or remote_cache:
            out.append(ln)
    return out


def registry_violations(rel: str, text: str) -> list[str]:
    """Outside deploy.yml any registry reference fails; deploy.yml may build and push, never pull."""
    return _deploy_pull_hits(text) if rel == DEPLOY else _hits(REGISTRY, text)


def dockerfile_violations(text: str) -> list[str]:
    """A CI image build would pull every base image named here, so none may be in a registry."""
    return _hits(REGISTRY, text)


def test_registry_detector_catches_the_shapes_it_must():
    for bad in (
        "run: docker pull us-central1-docker.pkg.dev/p/r/api:latest",
        "run: gcloud auth configure-docker us-central1-docker.pkg.dev --quiet",
        "run: gcloud artifacts docker images list us-central1-docker.pkg.dev/p/r",
        "run: docker build --cache-from gcr.io/p/img .",
        "    image: eu.gcr.io/p/img:1",
        "  container: us-docker.pkg.dev/p/r/runner:1",
        "    services:\n      db:\n        image: europe-west1-docker.pkg.dev/p/r/db:1",
        # every Artifact Registry format and the API host, not only docker
        "run: pip install --index-url https://us-python.pkg.dev/p/r/simple/ x",
        "run: npm config set registry https://europe-npm.pkg.dev/p/r/",
        "run: mvn -s s.xml -Dr=https://asia-maven.pkg.dev/p/r",
        "run: go env -w GOPROXY=https://us-go.pkg.dev/p/r",
        "run: echo 'deb https://us-apt.pkg.dev/projects/p r main' > /etc/apt/s.list",
        "run: yum-config-manager --add-repo https://us-yum.pkg.dev/projects/p/r",
        "run: curl https://us-kfp.pkg.dev/p/r/t/latest",
        "run: curl https://artifactregistry.googleapis.com/v1/projects/p/locations/l/repositories",
        "run: gcloud --quiet artifacts packages list",
        "run: gcloud beta artifacts repositories list",
        "run: DOCKER PULL US-CENTRAL1-DOCKER.PKG.DEV/p/r/a",
    ):
        assert registry_violations("x.yml", bad), bad
    assert not registry_violations("x.yml", "run: docker build -t api .")
    assert not registry_violations("x.yml", "# docker pull us-central1-docker.pkg.dev/p/r/a")
    assert not registry_violations("x.yml", "run: echo digcr.io")


def test_registry_detector_allows_deploy_to_build_and_push_but_never_pull():
    deploy_ok = "run: gcloud auth configure-docker us-central1-docker.pkg.dev\ndocker push $IMAGE"
    assert not registry_violations(DEPLOY, deploy_ok)
    for bad in (
        "docker pull $IMAGE",
        "docker image pull $IMAGE",
        "docker run --rm $IMAGE",
        "docker create $IMAGE",
        "docker build --cache-from $IMAGE .",
        "docker compose pull",
        "crane pull $IMAGE x.tar",
        "skopeo copy docker://$IMAGE dir:x",
        "docker run --rm ${IMAGE}:latest",
        "docker run --rm ${{ env.IMAGE }}:${{ github.sha }} pytest",
        "docker container create us-central1-docker.pkg.dev/p/r/api:1",
        "docker build --cache-from type=registry,ref=$IMAGE:cache .",
        "docker build \\\n  --cache-from=us-central1-docker.pkg.dev/p/r/api:latest \\\n  .",
        "docker buildx build --cache-from type=gha --cache-from $IMAGE .",
        "docker  pull x",
    ):
        assert registry_violations(DEPLOY, bad), bad
    # what deploy.yml may do: a gha/local build cache, and running a locally built image
    for ok in (
        "docker build --cache-from type=gha -t ${{ env.IMAGE }}:${{ github.sha }} .",
        'docker buildx build --cache-from "type=local,src=/tmp/c" -t $IMAGE:x .',
        "docker build \\\n  --cache-from=type=gha \\\n  -t ${{ env.IMAGE }}:x .",
        "docker run --rm api-test:local pytest",
        "docker create --name t local/api:dev",
        "docker push ${{ env.IMAGE }}:${{ github.sha }}",
    ):
        assert not registry_violations(DEPLOY, ok), ok


def test_dockerfile_detector_catches_a_registry_base_image():
    assert dockerfile_violations("FROM us-central1-docker.pkg.dev/p/r/base:1 AS deps")
    assert dockerfile_violations("COPY --from=gcr.io/p/img /a /b")
    assert not dockerfile_violations("FROM python:3.11-slim AS deps\n# FROM gcr.io/p/img")


def test_no_registry_pull_on_a_runner():
    bad = {}
    for rel, text in _scope().items():
        if found := registry_violations(rel, text):
            bad[rel] = found
    assert not bad, (
        f"Artifact Registry/container registry use outside deploy.yml, or a pull in it: {bad}"
    )


def test_no_dockerfile_builds_from_a_registry_image():
    assert _dockerfiles(ROOT), "no Dockerfile found: the walk is broken"
    bad = {
        _rel(p): dockerfile_violations(p.read_text("utf-8", errors="replace"))
        for p in _dockerfiles(ROOT)
        if dockerfile_violations(p.read_text("utf-8", errors="replace"))
    }
    assert not bad, f"a Dockerfile names a registry image (a CI build would pull it): {bad}"


# ---- R4: GCP sign-in only in deploy.yml -----------------------------------------------------
GCP_AUTH = re.compile(
    r"google-github-actions/(?:auth|setup-gcloud|get-secretmanager-secrets|deploy-cloudrun|"
    r"upload-cloud-storage)|"
    r"gcloud\s+auth\s+(?:login|activate-service-account|print-access-token|application-default)|"
    r"GOOGLE_APPLICATION_CREDENTIALS|GOOGLE_GHA_CREDS|credentials_json|"
    r"workload_identity_provider|ACTIONS_ID_TOKEN_REQUEST|iamcredentials\.googleapis\.com|"
    r"sts\.googleapis\.com",
    re.I,  # owner and repo names in `uses:` are case-insensitive on GitHub
)
# Second net for the parsed walk below: quoted keys/values and flow mappings ({id-token: write}).
ID_TOKEN = re.compile(
    r"[\"']?id-token[\"']?\s*:\s*[\"']?write|permissions\s*:\s*[\"']?write-all", re.I
)


def permission_violations(text: str) -> list[str]:
    """Walk every `permissions` mapping (workflow and job level) of a parsed YAML document. Any
    id-token value but `none` (write, or an expression that could be), and write-all, fail."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError:
        return []  # not YAML (a script); the regex net still reads it
    out: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                if str(key).lower() == "permissions":
                    if isinstance(val, str) and val.strip().lower() == "write-all":
                        out.append("permissions: write-all")
                    elif isinstance(val, dict):
                        for k, v in val.items():
                            if str(k).lower() == "id-token" and str(v).strip().lower() != "none":
                                out.append(f"permissions.id-token: {v!r}")
                walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc)
    return out


def gcp_auth_violations(text: str) -> list[str]:
    return _hits(GCP_AUTH, text) + _hits(ID_TOKEN, text) + permission_violations(text)


def test_gcp_auth_detector_catches_the_shapes_it_must():
    for bad in (
        "uses: google-github-actions/auth@v3",
        "uses: google-github-actions/setup-gcloud@v3",
        "uses: google-github-actions/get-secretmanager-secrets@v2",
        "uses: google-github-actions/deploy-cloudrun@v2",
        "uses: google-github-actions/upload-cloud-storage@v2",
        "run: gcloud auth activate-service-account --key-file k.json",
        "run: gcloud auth login --cred-file=x",
        "env:\n  GOOGLE_APPLICATION_CREDENTIALS: /tmp/k.json",
        "with:\n  credentials_json: ${{ secrets.K }}",
        "  workload_identity_provider: ${{ vars.GCP_WIF_PROVIDER }}",
        'curl -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" $URL',
        "curl https://sts.googleapis.com/v1/token",
        "curl https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/x:generateAccessToken",
        "permissions:\n  id-token: write",
        "permissions: write-all",
        # other spellings of the same grant, and mixed-case action names
        'permissions:\n  id-token: "write"',
        "permissions:\n  'id-token': 'write'",
        "permissions: {id-token: write}",
        "permissions: {'id-token': \"write\", contents: read}",
        "jobs:\n  j:\n    permissions:\n      id-token: ${{ inputs.level }}",
        "jobs:\n  j:\n    permissions: WRITE-ALL",
        "uses: Google-GitHub-Actions/Auth@v3",
        "uses: GOOGLE-GITHUB-ACTIONS/setup-gcloud@v3",
    ):
        assert gcp_auth_violations(bad), bad
    assert permission_violations("jobs:\n  j:\n    permissions:\n      id-token: write")
    assert permission_violations("permissions: {id-token: write}")
    assert not permission_violations("jobs:\n  j:\n    permissions: {id-token: none}")
    assert not gcp_auth_violations(
        "# uses: google-github-actions/auth@v3\npermissions:\n  id-token: none"
    )
    assert not gcp_auth_violations("permissions:\n  contents: read\n  issues: write")


def test_gcp_auth_allowed_is_exactly_deploy_yml():
    assert {DEPLOY} == GCP_AUTH_ALLOWED
    assert (ROOT / DEPLOY).is_file()


def test_gcp_sign_in_only_in_deploy_yml():
    bad = {}
    for rel, text in _scope().items():
        if rel in GCP_AUTH_ALLOWED:
            continue
        if found := gcp_auth_violations(text):
            bad[rel] = found
    assert not bad, f"GCP sign-in (or an id-token grant) outside {sorted(GCP_AUTH_ALLOWED)}: {bad}"


# ---- R5: nothing sensitive in an artifact, cache or release asset ---------------------------
DATA_PATH = re.compile(
    r"(^|/)(data|models?|indexes|indices|index|\.model-assets|\.model-cache)(/|$)|"
    r"\.(pkl|pickle|joblib|parquet|npy|npz|safetensors|pt|pth|bin|onnx|faiss|h5|ckpt|tgz|tar|gz|"
    r"zip|arrow|feather|jsonl|enc)$"
)
WORKSPACE_ROOTS = {
    "",
    ".",
    "*",
    "**",
    "~",
    "**/*",
    "*/**",
    "$GITHUB_WORKSPACE",
    "${GITHUB_WORKSPACE}",
}
WRITER_ACTION = re.compile(r"^actions/(?:upload-artifact|upload-pages-artifact|cache)(?:/|$)", re.I)
RELEASE_WRITE = re.compile(
    r"gh\s+release\s+(?:upload|create|edit)|softprops/action-gh-release|ncipollo/release-action|"
    r"actions/upload-release-asset|uploads\.github\.com",
    re.I,
)
# The repo has no GitHub Pages site (API 404, 2027-01-01), so any Pages publisher is new and wrong.
PAGES = re.compile(
    r"peaceiris/actions-gh-pages|actions/(?:deploy-pages|upload-pages-artifact|configure-pages)|"
    r"jamesives/github-pages-deploy-action|(?<![\w-])gh-pages(?![\w-])|\bghp-import\b",
    re.I,
)
# hf_hub_download and friends write plaintext into ~/.cache/huggingface, which eval-gate.yml caches.
# scripts/release_models.py may import HfApi (its publish path); the download helpers are out, and
# so is the CLI (`huggingface-cli download`, `hf download`) in any workflow or shell line.
HF_DOWNLOAD = re.compile(
    r"hf_hub_download|snapshot_download|HfFileSystem|"
    r"(?:huggingface-cli|(?<![\w.-])hf)\s+(?:download|upload)"
)
ENCRYPTED_KEY_PREFIX = "models-enc-"

# Every (file, path entry) that an upload-artifact or cache-save step writes today. A new pair has
# to be added here on purpose. The eval cassettes and baseline are already committed in the public
# repo; ~/.cache/huggingface holds only the public BAAI/bge-base-en-v1.5 embedder; .coverage is a
# coverage database. `.model-cache` is the AES-256 ciphertext (see encrypted_model_cache_ok).
KNOWN_UPLOAD_PATHS = frozenset(
    {
        (".github/workflows/ci.yml", ".coverage"),
        (".github/workflows/eval-gate.yml", "~/.cache/huggingface"),
        (".github/workflows/record-cassette.yml", "eval/cassettes/eval_cassette.json"),
        (".github/workflows/record-cassette.yml", "eval/cassettes/recording_checkpoint.json"),
        (".github/workflows/record-cassette.yml", "eval/cassettes/PROMPT_FINGERPRINT.sha256"),
        (".github/workflows/record-cassette.yml", "reports/eval_baseline.json"),
        (MODELS_ACTION, ".model-cache"),
    }
)


def _steps(doc: object) -> list[dict]:
    """Steps of a workflow (jobs.*.steps) or a composite action (runs.steps)."""
    if not isinstance(doc, dict):
        return []
    steps: list = []
    for job in (doc.get("jobs") or {}).values():
        if isinstance(job, dict):
            steps += job.get("steps") or []
    runs = doc.get("runs")
    if isinstance(runs, dict):
        steps += runs.get("steps") or []
    return [s for s in steps if isinstance(s, dict)]


def writer_steps(text: str) -> list[tuple[str, list[str], str]]:
    """(uses, path entries, cache key) of every step that stores data on GitHub's side.
    actions/cache/restore only reads, so it is not a writer. A writer with no path is recorded
    with an empty entry list, which the caller treats as a failure (fail closed)."""
    out = []
    for step in _steps(yaml.safe_load(text)):
        uses = str(step.get("uses") or "")
        name = uses.split("@")[0]
        if not WRITER_ACTION.match(name) or name.lower() == "actions/cache/restore":
            continue
        with_ = step.get("with") or {}
        raw = str(with_.get("path") or "")
        entries = [
            e.strip() for e in raw.splitlines() if e.strip() and not e.strip().startswith("!")
        ]
        out.append((name, entries, str(with_.get("key") or "")))
    return out


def unsafe_upload_path(entry: str) -> str | None:
    """Why this path entry may not be uploaded/cached, or None. Fails closed on `${{`."""
    if "${{" in entry:
        return "contains an expression, cannot be verified statically"
    norm = entry.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.rstrip("/")
    if norm in WORKSPACE_ROOTS:
        return "is the whole workspace"
    if DATA_PATH.search(norm):
        return "is a model, index, data or archive path"
    return None


def _logical_run_lines(text: str) -> list[str]:
    """Live lines of every `run:` block, with backslash continuations joined."""
    lines = []
    for step in _steps(yaml.safe_load(text)):
        run = step.get("run")
        if not isinstance(run, str):
            continue
        cur = ""
        for ln in _live_lines(run):
            cur += ln.strip()[:-1].rstrip() + " " if ln.rstrip().endswith("\\") else ln.strip()
            if not ln.rstrip().endswith("\\"):
                lines.append(cur.strip())
                cur = ""
        if cur:
            lines.append(cur.strip())
    return [ln for ln in lines if ln]


_MKDIR = re.compile(r"^mkdir\s+-p\s+\.model-cache$")
_DECRYPT = re.compile(
    r"^(?:if\s+!\s+)?openssl\s+enc(?=.*\s-d\s)(?!.*\s-out\s)(?!.*>)"
    r".*\s-in\s+\.model-cache/\S+(?:\s*\|.*)?$"
)
_ENCRYPT = re.compile(
    r"^(?:.*\|\s*)?openssl\s+enc(?!.*\s-d\s)(?=.*\s-aes-256-cbc\s)(?=.*\s-pass\s)"
    r".*\s-out\s+\.model-cache/\S+$"
)


def model_cache_shell_violations(text: str) -> list[str]:
    """Shell lines naming .model-cache that are not mkdir, an openssl decrypt, or an openssl
    AES-256 encrypt writing there. A cp, mv, tar -f or redirection would put plaintext in the
    cache that fork PR runs can restore."""
    bad = []
    for ln in _logical_run_lines(text):
        if ".model-cache" not in ln:
            continue
        one = ln.count(".model-cache") == 1
        if one and (_MKDIR.match(ln) or _DECRYPT.match(ln) or _ENCRYPT.match(ln)):
            continue
        bad.append(ln)
    return bad


def encrypted_model_cache_ok(text: str) -> list[str]:
    """Problems with the one allowed `.model-cache` writer (empty list = allowed)."""
    problems = []
    writers = [w for w in writer_steps(text) if ".model-cache" in w[1]]
    if not writers:
        problems.append("no step writes .model-cache")
    for name, _entries, key in writers:
        if not name.lower().startswith("actions/cache"):
            problems.append(f"{name} writes .model-cache (only actions/cache may)")
        if not key.startswith(ENCRYPTED_KEY_PREFIX):
            problems.append(f"cache key {key!r} does not start with {ENCRYPTED_KEY_PREFIX!r}")
    problems += [
        f"shell line writes .model-cache unencrypted: {ln}"
        for ln in model_cache_shell_violations(text)
    ]
    return problems


def upload_problems(rel: str, text: str) -> tuple[set[tuple[str, str]], list[str]]:
    """(pairs found, problems) for one workflow/action file."""
    found: set[tuple[str, str]] = set()
    problems: list[str] = []
    for name, entries, _key in writer_steps(text):
        if not entries:
            problems.append(f"{rel}: {name} step without a path (cannot be verified)")
        for entry in entries:
            found.add((rel, entry))
            if entry == ".model-cache" and rel == MODELS_ACTION:
                problems += [f"{rel}: {p}" for p in encrypted_model_cache_ok(text)]
                continue
            if why := unsafe_upload_path(entry):
                problems.append(f"{rel}: {name} path {entry!r} {why}")
    if ".model-cache" in text and rel != MODELS_ACTION:
        problems += [
            f"{rel}: mentions .model-cache: {ln}"
            for ln in _hits(re.compile(r"\.model-cache"), text)
        ]
    return found, problems


def _upload_scan() -> tuple[set[tuple[str, str]], list[str]]:
    found: set[tuple[str, str]] = set()
    problems: list[str] = []
    for p in _ci_files():
        f, pr = upload_problems(_rel(p), p.read_text("utf-8"))
        found |= f
        problems += pr
    return found, problems


def test_upload_path_detector_catches_the_shapes_it_must():
    for bad in (
        "data/models/",
        "data",
        "models",
        "./data",
        "**/models/**",
        "src/triage_iq/index/x",
        "indexes/faiss.bin",
        "x/y.pkl",
        "a.joblib",
        "m.safetensors",
        "w.pt",
        "dump.parquet",
        "bundle.tar.gz",
        "out.zip",
        "x.jsonl",
        "blob.enc",
        ".model-assets",
        ".model-cache",
        ".",
        "./",
        "*",
        "**",
        "~",
        "$GITHUB_WORKSPACE",
        "${{ github.workspace }}/x",
        "${{ env.DIR }}",
        "data/**",
        "x.onnx",
    ):
        assert unsafe_upload_path(bad), bad
    for good in (
        ".coverage",
        "~/.cache/huggingface",
        "eval/cassettes/eval_cassette.json",
        "reports/eval_baseline.json",
        "eval/cassettes/PROMPT_FINGERPRINT.sha256",
    ):
        assert unsafe_upload_path(good) is None, good


_WF = """
jobs:
  j:
    steps:
      - uses: {uses}
        with:
          path: |
            {path}
            !x
          key: {key}
"""


def _wf(uses: str, path: str, key: str = "k") -> str:
    return _WF.format(uses=uses, path=path, key=key)


def test_writer_detection_covers_upload_cache_and_save_but_not_restore():
    assert writer_steps(_wf("actions/upload-artifact@v7", "data/"))
    assert writer_steps(_wf("actions/cache@v6", "data/"))
    assert writer_steps(_wf("actions/cache/save@v6", "data/"))
    assert writer_steps(_wf("actions/upload-pages-artifact@v3", "data/"))
    assert not writer_steps(_wf("actions/cache/restore@v6", "data/"))
    assert not writer_steps(_wf("actions/checkout@v7", "data/"))
    # owner and repo names are case-insensitive on GitHub
    assert writer_steps(_wf("Actions/Upload-Artifact@v7", "data/"))
    assert writer_steps(_wf("ACTIONS/CACHE@v6", "data/"))
    assert writer_steps(_wf("Actions/Cache/Save@v6", "data/"))
    assert not writer_steps(_wf("Actions/Cache/Restore@v6", "data/"))
    assert writer_steps(_wf("actions/upload-artifact@v7", "a\n            b"))[0][1] == ["a", "b"]
    # an exclusion line is not an entry
    assert "!x" not in writer_steps(_wf("actions/upload-artifact@v7", "a"))[0][1]


def test_upload_scan_flags_unencrypted_model_data_in_an_artifact_or_cache():
    for uses in ("actions/upload-artifact@v7", "actions/cache@v6", "actions/cache/save@v6"):
        for path in ("data/models/", ".model-assets", "x.pkl", ".", "${{ env.P }}"):
            _found, problems = upload_problems("w.yml", _wf(uses, path))
            assert problems, (uses, path)
    _found, problems = upload_problems("w.yml", _wf("actions/cache/restore@v6", "data/models/"))
    assert not problems
    _found, problems = upload_problems("w.yml", _wf("actions/upload-artifact@v7", ".coverage"))
    assert not problems
    # a writer with no path cannot be verified: fails closed
    _found, problems = upload_problems(
        "w.yml", "jobs:\n  j:\n    steps:\n      - uses: actions/cache@v6\n"
    )
    assert problems
    # .model-cache anywhere but the models action fails
    _found, problems = upload_problems(
        "w.yml", "jobs:\n  j:\n    steps:\n      - run: cp a .model-cache\n"
    )
    assert problems


def test_upload_inventory_is_pinned_and_safe():
    found, problems = _upload_scan()
    assert not problems, f"unsafe artifact/cache upload: {problems}"
    assert found == KNOWN_UPLOAD_PATHS, (
        f"new upload/cache paths: {sorted(found - KNOWN_UPLOAD_PATHS)}; "
        f"gone: {sorted(KNOWN_UPLOAD_PATHS - found)}. Update KNOWN_UPLOAD_PATHS on purpose: "
        "an artifact, cache or release asset is readable by fork PRs and public-repo viewers."
    )


_GOOD_ACTION = """
runs:
  using: composite
  steps:
    - uses: actions/cache/save@v6
      with:
        path: .model-cache
        key: models-enc-abc
    - shell: bash
      run: |
        mkdir -p .model-cache
        tar -c -C .model-assets . | openssl enc -aes-256-cbc -salt -pbkdf2 -iter 200000 \\
          -pass env:HF_TOKEN -out .model-cache/models.tar.enc
        if ! openssl enc -d -aes-256-cbc -pbkdf2 -pass env:HF_TOKEN \\
             -in .model-cache/models.tar.enc | tar -x -C .model-assets; then
          rm -rf .model-assets
        fi
"""


def _action_with_run(run_lines: str, key: str = "models-enc-abc") -> str:
    body = "\n".join("        " + ln for ln in run_lines.splitlines())
    return (
        "runs:\n  using: composite\n  steps:\n    - uses: actions/cache/save@v6\n"
        f"      with:\n        path: .model-cache\n        key: {key}\n"
        f"    - shell: bash\n      run: |\n{body}\n"
    )


def test_encrypted_cache_exception_allows_only_the_encrypted_shapes():
    assert not encrypted_model_cache_ok(_GOOD_ACTION)
    for bad in (
        "cp -r .model-assets .model-cache/",
        "mv .model-assets .model-cache",
        "tar -c -C .model-assets -f .model-cache/m.tar .",
        "tar -c . > .model-cache/m.tar",
        "echo x > .model-cache/f",
        "cat a | tee .model-cache/f",
        "openssl enc -d -aes-256-cbc -pass env:T -in x.enc -out .model-cache/plain",
        "openssl enc -aes-256-cbc -in a -out b; cp b .model-cache/b",
        "openssl enc -aes-256-cbc -pass env:T -out .model-cache/x; cp a .model-cache/a",
        "openssl enc -aes-128-ecb -pass env:T -out .model-cache/x",
        "rsync -a .model-assets/ .model-cache/",
    ):
        assert encrypted_model_cache_ok(_action_with_run(bad)), bad
    assert encrypted_model_cache_ok(_action_with_run("mkdir -p .model-cache", key="models-abc"))
    assert encrypted_model_cache_ok(_action_with_run("mkdir -p .model-cache", key="${{ x }}"))


def test_the_models_action_only_writes_an_encrypted_cache():
    text = (ROOT / MODELS_ACTION).read_text("utf-8")
    assert not encrypted_model_cache_ok(text)
    assert "openssl enc -aes-256-cbc" in text  # the encrypt step exists: the check saw real lines


def release_write_violations(text: str) -> list[str]:
    return _hits(RELEASE_WRITE, text)


def hf_download_violations(text: str) -> list[str]:
    return _hits(HF_DOWNLOAD, text)


def test_release_write_and_hf_download_detectors_catch_the_shapes_they_must():
    for bad in (
        "gh release upload t f.pkl",
        "gh  release create v1 --notes x",
        "gh release edit t --draft=false",
        "uses: softprops/action-gh-release@v2",
        "uses: ncipollo/release-action@v1",
        "uses: actions/upload-release-asset@v1",
        "curl -T f https://uploads.github.com/repos/o/r/releases/1/assets",
        "uses: SoftProps/Action-GH-Release@v2",
        "uses: NCIPOLLO/release-action@v1",
    ):
        assert release_write_violations(bad), bad
    assert not release_write_violations("# gh release upload t f\ngh pr create --draft")
    for bad in (
        "p = hf_hub_download(repo_id=r, filename=f)",
        "snapshot_download(r)",
        "fs = HfFileSystem()",
        "from huggingface_hub import hf_hub_download",
        "run: huggingface-cli download org/models --local-dir m",
        "run: hf download org/models",
        "run: hf upload org/models f.pkl",
    ):
        assert hf_download_violations(bad), bad
    assert not hf_download_violations("from huggingface_hub import HfApi\napi = HfApi()")
    assert not hf_download_violations("run: echo whf download")


def test_no_release_asset_is_written_from_ci():
    bad = {rel: release_write_violations(t) for rel, t in _scope().items()}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"CI (or code it runs) creates or edits a GitHub release asset: {bad}"


def test_ci_reachable_code_does_not_call_huggingface_download_helpers():
    bad = {rel: hf_download_violations(t) for rel, t in _scope().items()}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, (
        "huggingface_hub download helpers write plaintext into ~/.cache/huggingface, which "
        f"eval-gate.yml caches: {bad}"
    )


def test_pages_detector_catches_the_shapes_it_must():
    for bad in (
        "uses: peaceiris/actions-gh-pages@v4",
        "uses: actions/deploy-pages@v4",
        "uses: actions/upload-pages-artifact@v3",
        "uses: actions/configure-pages@v5",
        "uses: JamesIves/github-pages-deploy-action@v4",
        "uses: PEACEIRIS/Actions-GH-Pages@v4",
        "run: npx gh-pages -d dist",
        "run: ghp-import -n -p site",
        "run: git push origin HEAD:gh-pages",
    ):
        assert _hits(PAGES, bad), bad
    assert not _hits(PAGES, "# uses: actions/deploy-pages@v4\nrun: echo pages")


def test_nothing_publishes_to_github_pages():
    bad = {rel: _hits(PAGES, t) for rel, t in _scope().items() if _hits(PAGES, t)}
    assert not bad, (
        f"CI (or code it runs) publishes to GitHub Pages, which this repo has none of: {bad}"
    )


# ---- Python reached from CI and tests/: imports and command lists, read from the AST --------
HF_NAMES = frozenset({"hf_hub_download", "snapshot_download", "HfFileSystem"})
BAD_MODULE = re.compile(r"^(?:gcsfs|google\.cloud\.storage|google\.cloud\.artifactregistry\w*)\b")
# A string where a GCS, registry or release command starts (at a line start or after ; & | ( ).
# A plain `gs://` mention, or the command name in the middle of a sentence, does not match.
BAD_COMMAND = re.compile(
    rf"(?:^|[;&|(])\s*(?:gsutil|{_gcloud('storage')}|{_gcloud('artifacts')}|"
    r"gh\s+release\s+(?:download|upload|create|edit)|gh\s+api\b.*/releases|"
    r"docker\s+(?:image\s+)?pull|(?:huggingface-cli|hf)\s+(?:download|upload))\b",
    re.I | re.M,
)


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _argv_is_bad(lead: list[str], node: ast.AST) -> bool:
    """A list/tuple whose leading string elements are a command that reads GCS, a registry or a
    release: ["gh", "release", "download", ...], ["gcloud", "--quiet", "storage", ...]."""
    if not lead:
        return False
    tool, rest = re.sub(r"\.(?:exe|cmd)$", "", Path(lead[0]).name.lower()), set(lead[1:8])
    if tool == "gsutil":
        return True
    if tool == "gcloud":
        return bool({"storage", "artifacts"} & rest)
    if tool == "docker":
        return "pull" in rest
    if tool in {"crane", "skopeo"}:
        return bool({"pull", "export", "copy"} & rest)
    if tool in {"huggingface-cli", "hf"}:
        return bool({"download", "upload"} & rest)
    if tool == "gh" and "release" in rest:
        return bool({"download", "upload", "create", "edit", "view", "list"} & rest)
    if tool == "gh" and lead[1:2] == ["api"]:  # any argument, in any position
        return any(
            isinstance(n, ast.Constant) and isinstance(n.value, str) and "/releases" in n.value
            for n in ast.walk(node)
        )
    return False


def ast_violations(source: str) -> list[str]:
    """Imports and commands in Python source that the line regexes cannot see: a multi-line
    `from google.cloud import (storage, ...)`, `import gcsfs`, Artifact Registry clients, the
    huggingface_hub download helpers, a list-form command, or a string that starts one."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"unparseable Python (refused, fail closed): {e.msg} line {e.lineno}"]
    docstrings = {
        id(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
    }
    out: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            out += [f"{line}: import {a.name}" for a in node.names if BAD_MODULE.match(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [a.name for a in node.names]
            if BAD_MODULE.match(node.module):
                out.append(f"{line}: from {node.module} import ...")
            if node.module == "google.cloud":
                out += [
                    f"{line}: from google.cloud import {n}"
                    for n in names
                    if n == "storage" or n.startswith("artifactregistry")
                ]
            if node.module.split(".")[0] == "huggingface_hub":
                out += [f"{line}: from {node.module} import {n}" for n in names if n in HF_NAMES]
        elif isinstance(node, ast.Attribute):
            if node.attr in HF_NAMES or BAD_MODULE.match(_dotted(node) or "-"):
                out.append(f"{line}: {_dotted(node) or node.attr}")
        elif isinstance(node, ast.Name) and node.id in HF_NAMES:
            out.append(f"{line}: {node.id}")
        elif isinstance(node, ast.Call):
            fn = _dotted(node.func)
            arg = node.args[0] if node.args else None
            if (
                fn.endswith(("import_module", "__import__"))
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and BAD_MODULE.match(arg.value)
            ):
                out.append(f"{line}: {fn}({arg.value!r})")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings and BAD_COMMAND.search(node.value):
                out.append(f"{line}: command string {node.value[:60]!r}")
        elif isinstance(node, (ast.List, ast.Tuple)):
            lead: list[str] = []
            for e in node.elts:
                if not (isinstance(e, ast.Constant) and isinstance(e.value, str)):
                    break
                lead.append(e.value)
            if _argv_is_bad(lead, node):
                out.append(f"{line}: command list {lead[:4]!r}")
    return out


def test_ast_detector_catches_the_shapes_it_must():
    for bad in (
        "from google.cloud import storage",
        "from google.cloud import (\n    bigquery,\n    storage,\n)",
        "from google.cloud import storage as gcs",
        "from google.cloud.storage import Client",
        "from google.cloud.storage.blob import Blob",
        "import google.cloud.storage",
        "import google.cloud.storage as s",
        "import gcsfs",
        "from gcsfs import GCSFileSystem",
        "import google.cloud.artifactregistry_v1",
        "from google.cloud import artifactregistry_v1",
        "from google.cloud.artifactregistry_v1 import ArtifactRegistryClient",
        "import google.cloud\nc = google.cloud.storage.Client()",
        "from huggingface_hub import hf_hub_download",
        "from huggingface_hub import (HfApi,\n  snapshot_download)",
        "import huggingface_hub\nhuggingface_hub.hf_hub_download('r', 'f')",
        "fs = HfFileSystem()",
        "import importlib\nimportlib.import_module('google.cloud.storage')",
        "__import__('gcsfs')",
        'subprocess.run(["gh", "release", "download", "t"])',
        'subprocess.run(["gh", "release", "view", "t", "--json", "assets"])',  # asset URLs
        'subprocess.run(("gh", "release", "upload", "t", f))',
        'cmd = ["gh", "release", "create", tag, "--notes", "x"]',
        'cmd = ["gh", "release", "edit", tag]',
        'run(["gsutil", "cp", src, dst])',
        'run(["/usr/bin/gsutil.exe", "ls"])',
        'run(["gcloud", "storage", "cp", a, b])',
        'run(["gcloud", "alpha", "storage", "cp"])',
        'run(["gcloud", "beta", "storage", "ls"])',
        'run(["gcloud", "--quiet", "storage", "ls"])',
        'run(["gcloud", "artifacts", "docker", "images", "list"])',
        'run(["docker", "pull", image])',
        'run(["docker", "image", "pull", image])',
        'run(["huggingface-cli", "download", repo])',
        'run(["hf", "download", repo])',
        'run(["gh", "api", f"repos/{o}/{r}/releases/latest"])',
        'run(["gh", "api", "-H", "Accept: x", "repos/o/r/releases"])',
        'os.system("gsutil cp a b")',
        'os.system("cd x && gsutil cp a b")',
        'os.system("set -e\\ngh release download t")',
        'run(f"gh release download {tag}", shell=True)',
        'run("gcloud storage cp a b", shell=True)',
        'run("docker pull x", shell=True)',
        "x = 'gcloud alpha storage ls'",
    ):
        assert ast_violations(bad), bad
    for good in (
        "from google.cloud import bigquery",
        "from google.cloud import firestore, secretmanager",
        "from huggingface_hub import HfApi",
        'subprocess.run(["gh", "pr", "view", "1"])',
        'subprocess.run(["docker", "build", "-t", "x", "."])',
        'subprocess.run(["gcloud", "run", "deploy", "api"])',
        'assert "gs://bucket/x" in cmd',
        'NOTE = "see # gsutil cp gs://b/x in the runbook"',  # mentioned, not started
        '"""gsutil cp is used by operators."""\nx = 1',  # a docstring is not executed
        'p = "gs://b/plain-mention-in-a-fixture"',
        'run(["echo", "gh", "release", "download"])',
    ):
        assert not ast_violations(good), good
    assert "unparseable" in ast_violations("def (:")[0]


def test_ci_reachable_python_has_no_gcs_registry_or_release_imports_and_commands():
    bad = {
        rel: v for rel, t in _scope().items() if rel.endswith(".py") and (v := ast_violations(t))
    }
    assert not bad, f"code CI runs imports or starts a GCS/registry/release command: {bad}"


# tests/ runs in CI (`pytest tests/`), so a test is CI code too. These two files hold the patterns
# as data, so they are the only exclusions.
SELF_DATA = frozenset({"tests/test_no_gcs_in_ci.py", "tests/test_workflow_policy.py"})


def _test_sources(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted((root / "tests").rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if rel not in SELF_DATA:
            out[rel] = p.read_text("utf-8", errors="replace")
    return out


def test_tests_dir_never_reads_gcs_or_a_registry_or_a_release(tmp_path: Path):
    srcs = _test_sources(ROOT)
    assert len(srcs) > 20, "tests/ walk is broken"
    bad = {rel: v for rel, t in srcs.items() if (v := ast_violations(t))}
    assert not bad, f"a test CI runs reads GCS, a registry or a release: {bad}"
    # the same walk over a planted tests/ dir: a bad import in a nested test file is found
    _plant(
        tmp_path,
        {
            "tests/ok.py": 'X = "gs://only/a/mention"\n',
            "tests/sub/test_bad.py": "from google.cloud import (\n    storage,\n)\n",
            "tests/test_no_gcs_in_ci.py": "import gcsfs\n",  # excluded: holds patterns as data
        },
    )
    planted = _test_sources(tmp_path)
    assert set(planted) == {"tests/ok.py", "tests/sub/test_bad.py"}
    assert {rel for rel, t in planted.items() if ast_violations(t)} == {"tests/sub/test_bad.py"}


def folded_run_blocks(text: str) -> list[str]:
    """`run:` values that YAML folds (`>`, or a plain or quoted scalar over several lines). YAML
    runs them joined; the line scan would see them split, so `gcloud` and `storage cp` on two
    lines would pass. Literal `|` blocks and one-line values are fine."""
    out: list[str] = []

    def walk(node: yaml.Node | None) -> None:
        if isinstance(node, yaml.MappingNode):
            for k, v in node.value:
                if (
                    isinstance(k, yaml.ScalarNode)
                    and k.value == "run"
                    and isinstance(v, yaml.ScalarNode)
                    and v.style != "|"
                    and v.end_mark.line != v.start_mark.line
                ):
                    out.append(f"run at line {v.start_mark.line + 1} is folded")
                walk(v)
        elif isinstance(node, yaml.SequenceNode):
            for v in node.value:
                walk(v)

    walk(yaml.compose(text))
    return out
