"""CI guards: what a GitHub runner may read, sign in to, or publish.

Rules (each fails the build; none only warns). Scope of every rule: all workflows and local
actions, plus every first-party file a workflow runs or imports (ci_import_closure):
  R1  no read from Cloud Storage (gs://, gsutil, gcloud storage, google.cloud.storage).
  R2  no download from a public GitHub release, raw.githubusercontent.com, or the releases API.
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
    r"uploads\.github\.com|gh\s+api\s+\S*/releases|"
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


# ---- R3: no Artifact Registry / container registry pull on a runner -------------------------
REGISTRY = re.compile(
    r"[\w-]+-docker\.pkg\.dev|docker\.pkg\.dev|(?<![\w.])(?:[a-z]+\.)?gcr\.io\b|"
    r"configure-docker|gcloud\s+artifacts"
)
PULL = re.compile(
    r"docker\s+(?:image\s+)?pull|docker\s+(?:run|create)\b|--cache-from|"
    r"docker\s+compose\s+pull|\bcrane\s+(?:pull|export)|\bskopeo\s+copy"
)


def registry_violations(rel: str, text: str) -> list[str]:
    """Outside deploy.yml any registry reference fails; deploy.yml may build and push, never pull."""
    return _hits(PULL if rel == DEPLOY else REGISTRY, text)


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
    ):
        assert registry_violations(DEPLOY, bad), bad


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
    r"sts\.googleapis\.com"
)
ID_TOKEN = re.compile(r"id-token\s*:\s*write|permissions\s*:\s*write-all")


def gcp_auth_violations(text: str) -> list[str]:
    return _hits(GCP_AUTH, text) + _hits(ID_TOKEN, text)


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
    ):
        assert gcp_auth_violations(bad), bad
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
WRITER_ACTION = re.compile(r"^actions/(?:upload-artifact|upload-pages-artifact|cache)(?:/|$)")
RELEASE_WRITE = re.compile(
    r"gh\s+release\s+(?:upload|create|edit)|softprops/action-gh-release|ncipollo/release-action|"
    r"actions/upload-release-asset|uploads\.github\.com"
)
# hf_hub_download and friends write plaintext into ~/.cache/huggingface, which eval-gate.yml caches.
# scripts/release_models.py may import HfApi (its publish path); the download helpers are out.
HF_DOWNLOAD = re.compile(r"hf_hub_download|snapshot_download|HfFileSystem")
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
        if not WRITER_ACTION.match(name) or name == "actions/cache/restore":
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
        if not name.startswith("actions/cache"):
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
    ):
        assert release_write_violations(bad), bad
    assert not release_write_violations("# gh release upload t f\ngh pr create --draft")
    for bad in (
        "p = hf_hub_download(repo_id=r, filename=f)",
        "snapshot_download(r)",
        "fs = HfFileSystem()",
        "from huggingface_hub import hf_hub_download",
    ):
        assert hf_download_violations(bad), bad
    assert not hf_download_violations("from huggingface_hub import HfApi\napi = HfApi()")


def test_no_release_asset_is_written_from_ci():
    bad = {rel: release_write_violations(t) for rel, t in _scope().items()}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"CI (or code it runs) creates or edits a GitHub release asset: {bad}"


def test_ci_reachable_code_does_not_call_huggingface_download_helpers():
    bad = {
        _rel(p): hf_download_violations(p.read_text("utf-8", errors="replace"))
        for p in _ci_reachable()
    }
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, (
        "huggingface_hub download helpers write plaintext into ~/.cache/huggingface, which "
        f"eval-gate.yml caches: {bad}"
    )
