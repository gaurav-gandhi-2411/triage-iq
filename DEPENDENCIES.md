# Dependency Notes

## Suppressed CVEs

### CVE-2026-1839 — transformers 4.x `Trainer._load_rng_state()` unsafe deserialization

> **SUPERSEDED 2026-12-26.** The lock now pins `transformers 5.27.1`. The `--ignore-vuln` line is
> still in `ci.yml` but matched nothing in the audit of the new lock (VERIFIED). Kept as history.

- **Suppressed since:** 2026-05-06
- **CVSS:** 7.8 HIGH (NVD) / 6.5 MEDIUM (CNA)
- **NVD link:** https://nvd.nist.gov/vuln/detail/CVE-2026-1839
- **Affected package:** `transformers==4.57.6`
- **Fix version:** `transformers>=5.0.0rc3`

**Why suppressed:**
The vulnerability is in `Trainer._load_rng_state()` (`src/transformers/trainer.py`), which
uses `torch.load()` without `weights_only=True` during training checkpoint restoration.
The **served inference API** never imports `Trainer`, never loads checkpoint files, and
exposes no model-path or file-upload surface to external callers — that's the surface this
suppression covers. `scripts/deberta_train.py` (an offline training script, not part of the
API) does import `Trainer`, but the attack requires local filesystem write access to a
checkpoint directory plus explicit `Trainer` invocation — neither condition is reachable
through the deployed service.

**Why not fixed immediately:**
The fix requires a double major version bump:
- `sentence-transformers 2.7.0 → 5.4.1` (three skipped majors; embedding behaviour risk)
- `transformers 4.57.6 → 5.x`

No 4.x backport exists (`4.57.6` is the final 4.x release).

**Revisit trigger:**
When a planned dependency refresh is scheduled (not bundled into an unrelated PR).
Prerequisite: `sentence-transformers 5.x` stable for 6+ months with confirmed API
compatibility for `SentenceTransformer.encode()` and `BAAI/bge-base-en-v1.5`.

### PYSEC-2025-217 — transformers X-CLIP checkpoint conversion deserialization RCE

> **SUPERSEDED 2026-12-26.** The lock now pins `transformers 5.27.1`. The `--ignore-vuln` line is
> still in `ci.yml` but matched nothing in the audit of the new lock (VERIFIED). Kept as history.

- **Suppressed since:** 2026-07-10
- **Affected package:** `transformers==4.57.6`
- **Fix version:** none published for the 4.x line (same constraint as CVE-2026-1839 below)

**Why suppressed:**
The vulnerability is in the X-CLIP model's checkpoint-conversion script
(`convert_x_clip_original_pytorch_checkpoint_to_pytorch.py`), which requires explicitly
running that conversion utility against an untrusted checkpoint file. TriageIQ never
imports X-CLIP, never runs any checkpoint-conversion script, and loads exactly one
HuggingFace model (`BAAI/bge-base-en-v1.5`, hardcoded in
`src/triage_iq/models/similar_issues.py`) via `SentenceTransformer.encode()` — no
conversion utilities anywhere in the pipeline. No reachable surface.

**Revisit trigger:** Same as CVE-2026-1839 — bundled into the same future
`sentence-transformers`/`transformers` major-version refresh.

### CVE-2026-4372 — transformers config injection RCE via `_attn_implementation_internal`

> **SUPERSEDED 2026-12-26.** The reasoning below no longer holds in one respect: **`kernels` IS
> now installed.** `transformers 5.27.1` requires it and imports it at model load (VERIFIED). The
> reason this is safe is now the version alone: the lock pins `transformers 5.27.1`, past the fix
> in 5.3.0. The `--ignore-vuln` line is still in `ci.yml` but matched nothing in the audit of the
> new lock (VERIFIED). The `ci.yml` comment saying `kernels` is not installed is also stale.

- **Suppressed since:** 2026-07-10
- **CVSS:** Critical (unauthenticated RCE, widely reported)
- **Affected package:** `transformers==4.57.6` (vulnerable range 4.56.0–5.2.x)
- **Fix version:** `transformers>=5.3.0`

**Why suppressed:**
The vulnerability requires the optional `kernels` package to be installed (the exploitable
kernel-dispatch path) AND a way for an attacker to supply an untrusted `config.json` that
gets loaded. Checked directly: the `kernels` package is not installed and is not pulled in
by anything in `requirements.lock` (`pip show kernels` → not found). TriageIQ also loads
exactly one fixed, project-controlled model (`BAAI/bge-base-en-v1.5`) — there is no code
path where an external caller can supply an arbitrary model config to be loaded. Both
preconditions for exploitation are absent.

**Why not fixed immediately:** Same triple-major-version-bump blocker as CVE-2026-1839
(`transformers>=5.3.0` requires `sentence-transformers>=5.x`).

**Revisit trigger:** Same as CVE-2026-1839 — this is the more urgent of the two open
transformers findings if the dependency refresh becomes reachable sooner; re-check first.

### CVE-2025-3000 — torch `torch.jit.script` memory corruption on scripted classes with list attributes

- **Suppressed since:** 2026-07-10
- **CVSS:** 5.3 MEDIUM
- **Affected package:** `torch` (recorded against `torch==2.11.0`; the lock pins `torch==2.15.0+cpu`
  since #314; pip-audit cannot audit `+cpu` builds because they are not on PyPI, so whether 2.15.0 is
  affected is unverified; the no-reachable-surface reasoning below does not depend on the version)
- **Fix version:** none published (`pip-audit` reports no fix version for this advisory)

**Why suppressed:**
The vulnerability requires calling `torch.jit.script` on a scripted class with a list
attribute. Checked directly: TriageIQ never calls `torch.jit.script`, `torch.jit.trace`,
`torch.compile`, or any TorchScript API anywhere in the codebase (`grep` across
`src/`, `tests/`, `eval/`, `scripts/` — zero matches). `sentence-transformers`'
default `.encode()` inference path used here does not invoke TorchScript compilation
either. No reachable surface.

**Revisit trigger:** No fix version is currently published upstream — nothing to upgrade
to. Re-check when PyTorch ships a patched release, or if this codebase ever adds
TorchScript-based model export/optimization (it does not today).

### PYSEC-2026-2290 — transformers LightGlue model-loading path RCE via `trust_remote_code` override

> **SUPERSEDED 2026-12-26.** The lock now pins `transformers 5.27.1`. The `--ignore-vuln` line is
> still in `ci.yml` but matched nothing in the audit of the new lock (VERIFIED). Kept as history.

- **Suppressed since:** 2026-07-16
- **Affected package:** `transformers==4.57.6`
- **Fix version:** none published for the 4.x line (same constraint as the other open
  transformers findings above)

**Why suppressed:**
The vulnerability is in the LightGlue model's loading path: `LightGlueConfig` reads
`trust_remote_code` from an untrusted `config.json` and propagates it into nested
`AutoConfig.from_pretrained()` calls, overriding a caller's explicit
`trust_remote_code=False`. Checked directly: TriageIQ never loads a LightGlue model, and
the only raw `AutoModel.from_pretrained()` call anywhere in the codebase
(`scripts/w3_t4_train.py:317`) loads a single hardcoded, project-controlled model ID
(`BAAI/bge-base-en-v1.5`, the same constant used by the production retriever in
`src/triage_iq/models/similar_issues.py`) — never a dynamic or attacker-suppliable repo
ID. No reachable surface: no LightGlue model, no untrusted config source.

**Why not fixed immediately:** Same triple-major-version-bump blocker as the other open
transformers findings (`transformers>=5.x` requires `sentence-transformers>=5.x`).

**Revisit trigger:** Same as the other transformers findings above — bundled into the
same future major-version dependency refresh.

### CVE-2026-9856 — transformers `save_pretrained()` path traversal via `chat_template` keys

> **SUPERSEDED 2026-12-26.** The lock now pins `transformers 5.27.1`. The `--ignore-vuln` line is
> still in `ci.yml` but matched nothing in the audit of the new lock (VERIFIED). Kept as history.

- **Suppressed since:** 2026-09-05
- **Affected package:** `transformers==4.57.6`
- **Fix version:** `transformers>=5.10.0` (same constraint as the other open transformers
  findings above)

**Why suppressed:**
The vulnerability is in `PreTrainedTokenizerBase.save_pretrained()` / `ProcessorMixin.
save_pretrained()`: dictionary keys from a loaded `chat_template` are used directly as
output filenames without path-traversal validation. A malicious Hugging Face Hub
repository's `tokenizer_config.json` can supply a `chat_template` dict whose keys escape
the intended save directory (e.g. `../../`-style keys), so calling `save_pretrained()` on
a tokenizer/processor loaded from that repo can write attacker-controlled content to an
attacker-chosen path. Checked directly: the only `.save_pretrained()` call sites anywhere
in this codebase are in four offline training scripts (`scripts/d2_train.py`,
`scripts/d3_train.py`, `scripts/deberta_train.py`, `scripts/w3_t4_train.py`), and every one
loads its tokenizer via a hardcoded `BASE_MODEL` constant (`BAAI/bge-base-en-v1.5` or
`microsoft/deberta-v3-base`) — never a dynamic, configurable, or attacker-suppliable model
ID. `src/triage_iq/models/similar_issues.py` loads a tokenizer via `SentenceTransformer`
for inference only and never calls `save_pretrained()`. No reachable surface: this
codebase never saves a tokenizer/processor loaded from an untrusted repository.

**Why not fixed immediately:** Same triple-major-version-bump blocker as the other open
transformers findings (`transformers>=5.x` requires `sentence-transformers>=5.x`).

**Revisit trigger:** Same as the other transformers findings above — bundled into the
same future major-version dependency refresh.

### PYSEC-2026-3447 — setuptools `FileList` MANIFEST.in exclude-pattern Unicode-normalization bypass

- **Suppressed since:** 2026-07-16
- **Affected package:** `setuptools` (not a pinned dependency in `requirements.lock`;
  TriageIQ never lists setuptools as a runtime or build requirement. pip-audit resolves it
  transitively through `torch`, whose declared `setuptools` range sets the version audited:
  `torch 2.11.0+cpu` capped it at `<82`; `torch 2.15.0+cpu` requires `>=77.0.3`)
- **Fix version:** `setuptools>=83.0.0`

**Why suppressed:**
The vulnerability requires building a source distribution (`sdist`) with a `MANIFEST.in`
containing `exclude`/`global-exclude`/`recursive-exclude`/`prune` directives, on a
filesystem with Unicode NFD/NFC normalization behavior (macOS APFS/HFS+). Checked
directly: this repo has no `MANIFEST.in`, no `setup.py`/`setup.cfg` (packaging config is
`pyproject.toml`, tool-config only per this project's conventions) — it is never built as
a distributable sdist. CI and production both run on Linux (`ubuntu-latest` /
`Dockerfile.prod`'s Linux base image), not macOS, so the filesystem precondition is also
absent. Both preconditions for exploitation are unmet.

**Why not fixed immediately:** Not a pinned dependency — there is no `requirements.lock`
line to bump. The version pip-audit reports is whatever `torch`'s declared `setuptools`
range allows (see above), not the runner's Python installation.

**Revisit trigger:** If this repo ever starts building/publishing an sdist (it does not
today), pin `setuptools>=83.0.0` explicitly as a build dependency at that time.

### PYSEC-2026-3716 — datasets folder-based dataset builder path traversal

> **RESOLVED 2026-10-07 — no longer suppressed.** The lock-drift blocker described below was
> fixed in #139; a scoped regen (`--upgrade-package datasets`) now moves exactly `datasets
> 4.8.5 -> 5.0.1` (with `fsspec` 2026.2.0 -> 2026.6.0, which datasets 4.x capped). pip-audit
> reports nothing for it and the `--ignore-vuln` entry is deleted. The entry below is kept as
> history. `datasets` is still never imported by repo code.

- **Suppressed since:** 2026-08-27
- **Affected package:** `datasets==4.8.5` (`requirements.lock`; declared directly in
  `requirements.txt` alongside `transformers`/`sentence-transformers`, but never imported
  directly anywhere in this codebase — `grep -rn "^import datasets\|^from datasets"` across
  `src/`, `eval/`, `scripts/`, `tests/` returns zero matches; it is pulled in for the
  HF ecosystem tooling those packages use, not called by TriageIQ's own code)
- **Fix version:** `datasets>=5.0.1` (published; not yet pinned here — see below)

**Why suppressed:**
The vulnerability is in `datasets`' folder-based dataset builders (e.g. the `imagefolder`/
`audiofolder` builders): a crafted `file_name` metadata field is joined to the dataset
directory without path-traversal validation, then read and embedded into output when
`save_to_disk()` or `push_to_hub()` is called on the loaded dataset. Checked directly:
TriageIQ never calls `datasets.load_dataset()` with a folder-based builder, never calls
`save_to_disk()`/`push_to_hub()` anywhere, and never loads a dataset folder from an
untrusted or attacker-suppliable source — all data ingestion in this repo goes through its
own `pandas`/`parquet`-based pipeline (`src/triage_iq/data/`), not `datasets`' loaders. No
reachable surface: the vulnerable call chain is never invoked, directly or transitively.

**Why not fixed immediately:** A fixed release (`datasets==5.0.1`) is published, but bumping
to it is not a safe standalone one-line pin edit right now. `requirements.txt`'s
`sentence-transformers` floor was already raised to `>=5.7.0,<6.0` by Dependabot PR #69
(2026-08-11) without a matching `requirements.lock` regeneration — the committed lock still
has `sentence-transformers==2.7.0`, which no longer satisfies `requirements.txt`'s own
constraint. Any fresh `pip-compile requirements.txt --output-file=requirements.lock` run
(even one scoped with `--upgrade-package datasets`) re-resolves against that already-bumped
floor and silently pulls `sentence-transformers` 2.7.0→5.7.0 and `transformers` 4.57.6→5.16.1
along with it — the exact triple-major-version refresh that CVE-2026-1839, PYSEC-2025-217,
CVE-2026-4372, and PYSEC-2026-2290 above are deliberately deferring pending 6+ months of
`sentence-transformers` 5.x stability and confirmed `.encode()` API compatibility. Bumping
`datasets` alone requires first resolving the `requirements.txt`/`requirements.lock` drift
without triggering that refresh (e.g. temporarily re-pinning `sentence-transformers` back to
its `<3.0` floor for the regen, then restoring the `>=5.7.0` floor once the major refresh is
actually scheduled) — not something to do as a side effect of one CVE bump.

**Revisit trigger:** (1) Resolve the `requirements.txt`/`requirements.lock` drift on
`sentence-transformers` as its own reviewed change; (2) then bump `requirements.lock`'s
`datasets` pin to `>=5.0.1` and drop this suppression — no source code change needed since
the package isn't imported directly.

### CVE-2026-63374 / CVE-2026-64847 — anyio TLS IDNA-2003 host check; process-pool stderr hang

> **RESOLVED 2026-10-07 — no longer suppressed.** Scoped regen `--upgrade-package anyio` now
> moves exactly `anyio 4.13.0 -> 4.14.2` (the drift blocker was fixed in #139). Both
> `--ignore-vuln` entries are deleted; kept below as history.

- **Suppressed since:** 2026-09-23 (surfaced by pip-audit on PR #131; newly published, not
  caused by that PR's diff)
- **Affected package:** `anyio==4.13.0` (`requirements.lock`; transitive via
  starlette/httpx/uvicorn — never imported by TriageIQ's own code)
- **Fix version:** `anyio>=4.14.2` (published; GHSA-82r6-8w77-94w6, GHSA-5p39-cfhj-2xmp)

**Why suppressed:**
- CVE-2026-63374: `connect_tcp()`/`TLSStream.wrap()` can validate a **non-ASCII** host name
  after IDNA-2003 conversion, so an attacker who hijacks a connection to an internationalized
  domain can present a certificate for the different ASCII name. Checked directly: `grep -rn
  anyio src/` returns zero matches. Every outbound LLM client is the **synchronous**
  `groq.Groq` (`src/triage_iq/api/app.py`, `models/triage.py`, `evaluation/triage_eval.py`);
  sync httpx does not route through anyio's TLS stream. Every outbound host is a hardcoded
  ASCII constant (`api.groq.com` via the SDK default, `api.github.com`, `localhost` Ollama),
  and no request input is ever used as a connection host.
- CVE-2026-64847: anyio **process-pool** workers (`anyio.to_process`) can block on an
  undrained stderr pipe. TriageIQ never uses anyio process pools; `to_process` appears
  nowhere in `src/`, `eval/` or `scripts/`.

**Why not fixed immediately:** Same blocker as PYSEC-2026-3716 above: any `pip-compile`
regen, including `--upgrade-package anyio`, re-resolves the drifted `sentence-transformers`
floor and pulls in the deferred 2.7.0→5.7.0 / transformers 4→5 refresh. Confirmed directly
2026-09-23 in a `python:3.11-slim` container: the scoped regen also moved `groq` 1.2.0→1.7.0
and `sentence-transformers` 2.7.0→5.7.0. Hand-editing the lock is not allowed.

**Revisit trigger:** The same drift resolution as PYSEC-2026-3716. Once the lock regenerates
cleanly, anyio lands at ≥4.14.2 and both suppressions drop. (**Update 2026-10-05:** the drift
is resolved, see "Version floors realigned" below; this entry and PYSEC-2026-3716 can now be
cleared by a scoped `--upgrade-package` regen. Not done in this change.)

### PYSEC-2026-4164 — sentence-transformers local model loading bypasses `trust_remote_code`

> **SUPERSEDED 2026-12-26.** The lock now pins `sentence-transformers 6.3.0` (fix was 5.6.0). The
> `--ignore-vuln` line is still in `ci.yml` but matched nothing in the audit of the new lock
> (VERIFIED). Kept as history.

- **Suppressed since:** 2026-10-05 (published 2026-10-01; surfaced by pip-audit on PR #137,
  whose diff touches neither `requirements.lock` nor `ci.yml`: main fails identically)
- **Affected package:** `sentence-transformers==2.7.0` (`requirements.lock`)
- **Fix version:** `sentence-transformers>=5.6.0` only (a 2→5 major upgrade, see below)

**Why suppressed:** exploitation needs `SentenceTransformer(...)` to load a local model
directory that contains attacker-authored custom Python modules. Checked directly:
- The one model-loading call site in served code is
  `src/triage_iq/models/similar_issues.py:121`, `SentenceTransformer(model_name)`, where
  `model_name` comes from the hardcoded `SUPPORTED_MODELS` table (`BAAI/bge-base-en-v1.5` by
  default). No request field, env var or file path reaches it.
- `docker/Dockerfile.prod` bakes that model into the image at build time
  (`SentenceTransformer('BAAI/bge-base-en-v1.5')`, lines 28-31) and sets `HF_HUB_OFFLINE=1`
  (line 74), so the serving container downloads nothing at runtime and cannot be pointed at a
  different repo.
- bge-base-en-v1.5 is a plain BERT checkpoint with no custom modules.
- Every other `SentenceTransformer(` / `CrossEncoder(` call is in an offline `scripts/` file
  (training, mining, latency probes); none is imported by the API.

**Would become reachable if:** (a) a model name or local path derived from request input,
config an operator does not control, or a downloaded/user-supplied directory reached
`SentenceTransformer(...)`; (b) the baked model in the image were replaced by one whose repo
ships custom modules; or (c) `HF_HUB_OFFLINE=1` were dropped and the model ID became
changeable at runtime. Re-run this analysis for any change touching those three.

**Revisit trigger:** the deliberate sentence-transformers 2→5 upgrade (own change, own eval;
see "Version floors realigned" below). The suppression drops with it.

### PYSEC-2026-4174 — transformers downloads custom generation code before trust consent

> **SUPERSEDED 2026-12-26.** The lock now pins `transformers 5.27.1`. The `--ignore-vuln` line is
> still in `ci.yml` but matched nothing in the audit of the new lock (VERIFIED). Kept as history.

- **Suppressed since:** 2026-10-05 (published 2026-10-01; same provenance as above)
- **Affected package:** `transformers==4.57.6` (`requirements.lock`)
- **Fix version:** none published for the 4.x line at the time of writing (CI's pip-audit
  output lists no fix version)

**Why suppressed:** the flaw is on the `generate()` path when a model repo supplies custom
generation code. This codebase never runs a Hugging Face text-generation model. Checked
directly: `grep -rnE "\.generate\(|custom_generate|generation_config|GenerationMixin"` over
`src/`, `scripts/`, `eval/`, `tests/` returns one hit, `eval/record_cassettes.py:541`, which is
the Ollama client's `.generate(...)` (an unrelated HTTP API), not transformers. The only
transformers surfaces in use are `AutoModel`/`AutoTokenizer`/`AutoModelForSequenceClassification`
`from_pretrained(...)` in offline training/eval scripts and the sentence-transformers encoder in
the served path; neither calls `generate()`. LLM synthesis goes to Groq over HTTP.

**Would become reachable if:** any code calls `generate()` on a transformers model, particularly
with `trust_remote_code=True`, a `custom_generate` argument, or a model/repo ID that is not
hardcoded and trusted (for example a local text-generation fallback for when Groq is down).

**Revisit trigger:** a published fix version for the installed major, or the transformers 4→5
refresh that accompanies the sentence-transformers upgrade.

### CVE-2026-92786 — lightgbm text-model parser: unvalidated node values

- **Suppressed since:** 2026-12-26
- **Expires:** 2027-02-20 (nothing enforces the date automatically)
- **Tracking issue:** #411
- **GHSA:** GHSA-fhjh-xqqj-cjf5 (high); upstream lightgbm-org/LightGBM#7357, open
- **Affected package:** `lightgbm<=4.7.0`; `requirements.lock` pins `4.7.0`
- **Fix version:** none. 4.7.0 is the latest release on PyPI (VERIFIED 2026-12-26)
- **Scoped regen:** `pip-compile ... --upgrade-package lightgbm` exits 0 and moves no pin (VERIFIED)

**The vulnerable code runs in production.** Do not read this suppression as "we do not use
SHAP". The advisory text describes the out-of-bounds **write**, which needs
`predict(pred_contrib=True)`. The upstream issue says the same missing validation also gives an
out-of-bounds **read** in ordinary `predict()` through `split_feature`, and this service calls
`predict()` on every request. The vulnerable parser runs at startup. What an attacker needs is
control of the model text.

**Load path** (VERIFIED by runtime trace, 8 Boosters from 2 files):
`api/loader.py:197` `_load_predictor` -> `models/resolution.py:555` `joblib.load` of
`resolution_predictor_{microsoft_vscode,kubernetes_kubernetes}.pkl` -> pickle ->
`Booster.__setstate__` (`lightgbm/basic.py:3857-3869`, 4.7.0) ->
`LGBM_BoosterLoadModelFromString`.

**Request path** (VERIFIED by reading the code):
- `POST /triage` takes five fields (`api/schemas.py:11-19`): `repo`, `title` (max 512), `body`
  (max 32,000), `issue_number`, `created_at`. There is no file or model upload route: the app's
  routes are `/triage`, `/health`, `/metrics`, `/eval/summary`, `/` and the FastAPI docs routes.
- `repo` is a two-value `Literal` (`schemas.py:8`). `store.get` (`app.py:317`) selects a bundle
  loaded at startup, whose file name comes from the fixed `_REPO_SLUGS` table
  (`loader.py:32`, `:446`). No request value forms a path or model text.
- `title`, `body`, `issue_number` and `created_at` (`app.py:322-325`) go through
  `engineer_features` (`models/triage.py:1266`, `models/resolution.py:169`) into a numeric
  feature matrix (lengths, date parts, author counts, PCA of the text embedding). That matrix
  reaches `predict` at `resolution.py:425`, `:435-436` and `:509`. Request data changes feature
  **values** only, not the model's `split_feature` indices or tree structure.
- `pred_contrib` is never passed (VERIFIED: runtime trace of 7 `predict` calls; a whole-word
  search for `pred_contrib` and `shap` in `src/`, `scripts/`, `eval/` finds nothing).

**Where the model files come from:** GCS. `deploy.yml` runs `scripts/verify_model_manifest.py`
before the download and build steps; it compares each object's SHA-256 with the committed
`data/models/MANIFEST.sha256` and exits 1 on a mismatch, which fails the job (the step has no
`continue-on-error`, and the build step has no `if: always()`) (VERIFIED by reading; a failing
run was not exercised). The files are downloaded again by the next step, so the check is not on
the exact bytes baked. The runtime check (`loader.py:460`) only logs a warning.

**Residual risk:** someone able to replace those pickles could already run code through pickle
itself, so this CVE adds nothing to that (BELIEVED; follows from how pickle works, not tested).

**Would become reachable by an outside party if:** (a) a LightGBM model, pickled or text, is
accepted from a request, a user upload or a third-party source; (b) request data can choose which
model file is loaded; (c) a model is taken from a bucket or repository that people outside this
project can write to. `pred_contrib=True` on such a model would add the out-of-bounds write.

**Revisit trigger:** a LightGBM release that validates the parsed values (scoped regen, compare
predictions, drop the ignore), or 2027-02-20, whichever comes first.

## Version floors realigned to the shipped lock (2026-10-05)

Two floors in `requirements.txt` had been raised past what `requirements.lock` (and therefore
production, which installs from the lock) ever shipped:

| Package | `requirements.txt` was | Lock / production ships | Now |
|---|---|---|---|
| sentence-transformers | `>=5.7.0,<6.0` (Dependabot PR #69, 2026-08-11) | `2.7.0` | `>=2.7.0,<3.0` |
| groq | `>=1.6.0` | `1.2.0` | `>=1.2.0,<1.6` |

**How it happened:** Dependabot edits `requirements.txt` floors but never regenerates the
lock, and nothing checked that the two agreed. The lock therefore kept shipping the old
versions while `requirements.txt` described different ones. The first visible symptom was
indirect: any scoped `pip-compile --upgrade-package X` regen (for a CVE) silently also moved
sentence-transformers 2.7.0→5.7.0 and groq 1.2.0→1.7.0, which is why PYSEC-2026-3716 and the
anyio CVEs were suppressed instead of fixed (entries above).

**What changed:** only the two constraints in `requirements.txt`. Zero installed packages
change: a no-upgrade `pip-compile` regen in `python:3.11-slim` now reproduces the committed
lock with no non-comment diff (`scripts/check_lock_in_sync.py`, exit 0, 79 pinned lines).

**Guard against recurrence:** CI job `lock-in-sync` runs `scripts/check_lock_in_sync.py` on
every push/PR and fails on any non-comment difference between the committed lock and a
fresh no-upgrade regen. Verified to fail when `groq>=1.6.0` is re-introduced.

**Deliberate future changes (each is its own PR with its own evaluation):**
- **sentence-transformers 2→5** (and the transformers 4→5 refresh that comes with it).
  Changes the embedding code path for retrieval, so it needs a retrieval re-evaluation
  (recall@k on the gold set), a check for embedding shift against the prebuilt FAISS indexes
  (built with the currently shipped embedder), cassette invalidation, and a fresh
  baseline per the baseline-promotion rules. Clears PYSEC-2026-4164, 4174 and the older
  transformers suppressions.
  *(Done 2026-12-26, see the CVE-2026-145808 entry at the end of this file. Retrieval was compared
  by parity with the served indexes instead of a new recall@k run; the cassette replay gate was
  not run locally.)*
- **groq 1.2→1.7.** groq is the live LLM client, so the upgrade can change request/response
  handling (structured output, retries, error types) in production; it needs a cassette
  re-record or replay check, the eval regression gate, and a staged deploy.

Dependabot will keep proposing the raised floors; do not merge those PRs without doing the
corresponding change above, and regenerate the lock in the same PR (the CI check enforces it).

### PYSEC-2026-4175 / -4176 / -4177 — urllib3 (fixed, not suppressed)

Published 2026-10-01. Fixed by a scoped `pip-compile --upgrade-package urllib3` regen,
`urllib3` 2.7.0→2.8.0 (diff touches only that line). No suppression needed.

### CVE-2026-104874 (multidict) / CVE-2026-104851 (fsspec) — fixed, never suppressed

Published after 2026-10-05; they failed the blocking audit for every PR. Fixed 2026-10-07 by the
same scoped regen: `multidict 6.7.1 -> 6.9.1`, `fsspec 2026.2.0 -> 2026.6.0`. Neither package is
imported by repo code (transitive: multidict via aiohttp, fsspec via `datasets`/huggingface-hub).
The whole regen touched exactly four pins (multidict, fsspec, datasets, anyio): no
sentence-transformers, groq or transformers movement.

### CVE-2026-145808 — transformers `serve` model-pin bypass (fixed by upgrade, 2026-12-26)

- **GHSA:** GHSA-p9cj-vqc4-6qf6 (high)
- **Affected:** `transformers<5.25.0`. **Fixed:** `5.25.0`. The lock had `4.57.6`.
- **Outcome:** upgraded to `transformers 5.27.1`; not suppressed.

**Scoped lock regens** (Linux, the lock header's command; all VERIFIED):

| Regen | Result |
|---|---|
| `--upgrade-package transformers==5.25.0`, `requirements.txt` unchanged | fails: `sentence-transformers 2.7.0` requires `transformers>=4.34.0,<5.0.0` |
| `transformers>=5.25.0` + `sentence-transformers`, its `<3.0` cap lifted | fails: `datasets 5.0.1` requires `huggingface-hub<2.0`, `transformers>=5.25` requires `>=2.4.0` |
| as above, also freeing `huggingface-hub` and `tokenizers` | fails on the same conflict |
| as above, also freeing `datasets`, `safetensors`, `hf-xet`, `click` | resolves; this is the committed lock |

`requirements.txt` floors are now `transformers>=5.25.0,<6.0` and
`sentence-transformers>=6.3.0,<7.0`. A no-upgrade regen of the new lock changes no
non-comment line (VERIFIED, 82 lines).

**Pins that moved:**

- Changed: `click` 8.3.3 -> 8.5.1, `datasets` 5.0.1 -> 5.2.0, `hf-xet` 1.5.1 -> 1.8.2,
  `huggingface-hub` 0.36.2 -> 2.8.0, `safetensors` 0.7.0 -> 0.8.0, `sentence-transformers`
  2.7.0 -> 6.3.0, `tokenizers` 0.22.2 -> 0.23.3, `transformers` 4.57.6 -> 5.27.1,
  `fsspec[http]` -> `fsspec` (same version)
- Added: `httpcore2`, `httpx2`, `kernels` 0.19.3, `markdown-it-py`, `mdurl`, `pygments`, `rich`,
  `shellingham`, `tomlkit`, `truststore`, `typer`
- Removed: `aiohappyeyeballs`, `aiohttp`, `aiosignal`, `attrs`, `frozenlist`, `multidict`,
  `pillow`, `propcache`, `yarl`

**What was checked** (evidence in `reports/dependency_upgrade_2026-12-26/`; Windows, CPU torch,
unless stated):

- Tests (VERIFIED): 1360 passed, 3 skipped, 0 failed, the same counts as on the old lock.
- Retrieval parity against the served indexes (VERIFIED). Criterion, fixed before the run:
  corpus strings and token ids identical for 100% of the sample, max absolute embedding
  difference <= 1e-4, top-10 id lists identical except swaps between scores within 1e-5.
  Sample: 100 issues per repo (20 longest bodies, 80 at seed 42). Result: 0 string mismatches
  (200), 0 token id mismatches, max embedding difference 0.0, top-10 identical 300 of 300 across
  the three indexes. Old-lock embeddings differ from the stored index vectors by under 5e-07.
- Model load (VERIFIED): classifiers, predictors and indexes load through `ModelStore.load_all`.
  A fresh download into an empty `HF_HOME`, as `Dockerfile.prod` does, then loads with
  `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and gives identical embeddings.
- Offline code (VERIFIED, import check only): all 12 names that `scripts/`, `eval/` and
  `kaggle/kernels` take from `transformers` and `sentence_transformers` still resolve. The
  scripts were not run, so changed arguments or behaviour would not show.
- Not checked: a Docker build, tests or parity on Linux, the eval-gate cassette replay.
- One type-only change was needed for mypy: `sentence-transformers 6` types `max_seq_length` as
  `int | None` (`models/similar_issues.py`, `cast`).
- `transformers 5.25+` requires Python 3.11 or later (from the resolver output); CI and the image
  use 3.11, `pyproject.toml` still says `>=3.10`.

**Reachability before the upgrade:** the flaw is in the `serve` command's `/load_model` and
`/v1/audio/transcriptions` handlers, which do not enforce `force_model`. `4.57.6` has no
`/load_model` route, but it does have `force_model` and the transcription route
(`transformers/commands/serving.py`) (VERIFIED). That code starts only from the
`transformers serve` command line; production runs `uvicorn triage_iq.api.app:app`
(`docker/Dockerfile.prod`), and the serve module was never imported in a runtime trace of model
load and prediction (VERIFIED). No request field can start it.

### CVE-2026-137940 — Pillow `ImageMath` integer divide/modulo crash (not suppressed)

- **GHSA:** GHSA-rr9w-vmjp-9cg9 (medium)
- **Affected:** `pillow<=13.0.0`. **Fix version:** none released; 13.0.0 is the latest on PyPI
  (VERIFIED 2026-12-26).
- **Scoped regen:** `--upgrade-package pillow` exits 0 and moves no pin (VERIFIED).
- **Outcome:** `pillow` is no longer in the production lock, because `sentence-transformers 6.3.0`
  does not require it (`2.7.0` was the only lock package that did). No ignore was added. The new
  lock's audit does not report it, and a production-pins environment loads no `PIL` module
  (VERIFIED).

**Not covered:** `matplotlib` in `requirements-dev.txt` still installs Pillow in CI and on
development machines. CI audits `requirements.lock` only.

**Reachability before the upgrade** (VERIFIED by runtime trace on the old lock): `PIL.Image` was
imported at model load (`sentence_transformers` -> `transformers` vision-availability check), but
`PIL.ImageMath`, `PIL._imagingmath` and `PIL.TiffImagePlugin` were never imported, and
`PIL.Image.open` was called 0 times. The API takes JSON strings only; an image link in an issue
body is not fetched or decoded.
