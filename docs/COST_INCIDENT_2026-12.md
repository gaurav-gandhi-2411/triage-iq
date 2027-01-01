# Cost incident, December 2026

What happened, what now stops it, and what to check before the project is linked to a billing
account again. Written 2027-01-01. VERIFIED means seen in a file, an API response or a run log
(cited). BELIEVED means inferred (reason given).

## Cause

CI on GitHub-hosted runners downloaded the model set from `gs://triageiq-prod-260812-models` on
every push. Each eval-gate job downloaded the whole set, then the drift guard
(`scripts/verify_model_manifest.py`) downloaded it again to hash it, and eval-gate ran on push to
every branch plus on `pull_request`. That is 8 full downloads per commit
(`docs/COST_GUARDRAILS.md`, "The 2026-12 incident"). Nothing in GitHub or GCP limited it: the
runner held a service account with `roles/storage.objectViewer` on the bucket, and every
workflow in the repo could sign in as it.

A second problem followed. The model files and the vscode retrain inputs hold scraped issue text
with credential-shaped strings and email addresses. For a while they were public: GitHub release
assets (`models-484582d02891`, `vscode-retrain-data`) and a plaintext Actions cache that any fork
PR could restore.

## Numbers

| Figure | Value | Source |
|---|---|---|
| Bucket egress, Dec 2026 | 649.9 GiB (Oct: 850.9 GiB) | `docs/COST_GUARDRAILS.md` (VERIFIED there from billing export) |
| Worst day | 303.5 GiB on 2026-12-29, 96 eval-gate runs | Cloud Monitoring `storage.googleapis.com/network/sent_bytes_count`, summed per bucket for 2026-12-29 UTC, re-queried 2027-01-01 (VERIFIED) |
| Price | $0.12/GiB internet egress after the 100 GB/month free tier | Google Cloud Storage pricing, read 2027-01-01 ([S2] in COST_GUARDRAILS) |
| Cost | about $67 in Dec, $91 in Oct, before tax; GG's figure about INR 6,300 over two weeks | COST_GUARDRAILS; INR from GG (BELIEVED, not re-derived) |
| One model set | 939,813,363 bytes (0.875 GiB), 21 files | `data/models/MANIFEST.sha256`, HF dataset tag `models-484582d02891` |

## What now prevents it

Three layers, each enough on its own for the original path.

**1. Credentials (GCP side, applied 2027-01-01).**

| Control | State | Evidence |
|---|---|---|
| WIF provider `gh-actions-provider` condition | `repository_id=="1241492449" && repository=="gaurav-gandhi-2411/triage-iq" && ref=="refs/heads/main" && workflow_ref=="gaurav-gandhi-2411/triage-iq/.github/workflows/deploy.yml@refs/heads/main"` | `gcloud iam workload-identity-pools providers describe` (VERIFIED) |
| Deployer impersonation | only `principalSet://.../gh-actions-pool/attribute.workflow_ref/gaurav-gandhi-2411/triage-iq/.github/workflows/deploy.yml@refs/heads/main` (was: the whole repo) | SA `getIamPolicy` (VERIFIED) |
| Deployer on the models bucket | no role (was `roles/storage.objectViewer`) | `gcloud storage buckets get-iam-policy` (VERIFIED) |
| `triageiq-billing-monitor` | no impersonation binding, no project role (was `roles/browser` plus repo-wide impersonation) | project and SA policies (VERIFIED) |
| Proof | a throwaway workflow on a non-main branch failed at sign-in: `The given credential is rejected by the attribute condition.` (STS 400); the bucket read step never ran | run 53178734057, 2027-01-01 (VERIFIED; branch, workflow and run deleted after) |

So a workflow other than `deploy.yml` on `main` cannot get a GCP token. Even `deploy.yml` can
no longer read a bucket object.

**2. CI tests (repo side).** They run inside the required `test` check (`ci.yml`, every
pull request and every push to main; `main` branch protection requires `test`, admins included).
Each guard fails the build. Each was proven by planting one violation in a scratch copy
(2027-01-01; all failed, all restored green).

| Guard | Test | Planted violation that failed it |
|---|---|---|
| No Cloud Storage read in a workflow, action, or any script CI runs or imports | `test_no_gcs_in_ci.py::test_workflow_has_no_gcs_read`, `::test_script_run_by_ci_has_no_gcs_read`, `::test_nothing_ci_runs_imports_a_gcs_file`, `::test_gcs_inventory_is_pinned` | `gsutil cp gs://...` in ci.yml |
| No download from a public GitHub release (workflows and CI-reachable code) | `::test_workflow_has_no_public_release_fetch`, `::test_nothing_reachable_from_ci_fetches_a_public_release` | `urlopen(".../releases/download/...")` in `scripts/release_models.py` |
| No Artifact Registry / container registry use on a runner outside deploy.yml; deploy.yml may push, never pull | `::test_no_registry_pull_on_a_runner` | `docker pull us-central1-docker.pkg.dev/...` in eval-gate.yml; `docker pull $IMAGE` in deploy.yml |
| No Dockerfile builds from a registry image | `::test_no_dockerfile_builds_from_a_registry_image` | `FROM us-central1-docker.pkg.dev/...` in Dockerfile.prod |
| GCP sign-in (auth action, gcloud auth, OIDC token request, `id-token: write`) only in deploy.yml | `::test_gcp_sign_in_only_in_deploy_yml`, `::test_gcp_auth_allowed_is_exactly_deploy_yml` | `google-github-actions/auth` step in ci.yml |
| No model, index or training file in an artifact or cache, except the encrypted model cache; every upload path pinned | `::test_upload_inventory_is_pinned_and_safe`, `::test_the_models_action_only_writes_an_encrypted_cache` | `upload-artifact path: data/models/` in ci.yml; `cp -r .model-assets .model-cache/` in the models action |
| No release asset written from CI | `::test_no_release_asset_is_written_from_ci` | `gh release upload t f.pkl` in record-cassette.yml |
| No huggingface_hub download helper in CI code (it writes plaintext into the cached `~/.cache/huggingface`) | `::test_ci_reachable_code_does_not_call_huggingface_download_helpers` | `hf_hub_download(` in `scripts/release_models.py` |
| No push trigger on all branches | `test_workflow_policy.py::test_push_never_triggers_on_all_branches` | `push:` with no branches in ci.yml |
| Concurrency group with `cancel-in-progress: true` (deploy.yml exempt: it queues) | `::test_every_workflow_cancels_superseded_runs`, `::test_deploy_exemption_is_only_deploy_yml` | `cancel-in-progress: false` in ci.yml |
| `timeout-minutes` (1..180) on every job | `::test_every_job_has_a_timeout` | removed from ci.yml's test job |
| No schedule more often than hourly (live and paused crons; year simulated minute by minute) | `::test_no_schedule_more_frequent_than_hourly` | live `*/30 * * * *` in health-monitor.yml |
| These tests stay inside the required check, and pytest's exit code decides the job (one command; no `|| true`, `;`, `set +e`, step `if`/`timeout-minutes`/`continue-on-error`, or `PYTEST_ADDOPTS`) | `::test_ci_yml_keeps_this_suite_inside_the_required_test_check` | `pytest tests/ --ignore=tests/test_workflow_policy.py` in ci.yml |
| No Pages publisher (this repo has no Pages site) | `test_no_gcs_in_ci.py::test_nothing_publishes_to_github_pages` | `uses: actions/deploy-pages` (planted in the detector test) |
| No GCS, registry or release import or command in Python CI runs or in `tests/` (AST: multi-line imports, `gcsfs`, list-form commands) | `::test_ci_reachable_python_has_no_gcs_registry_or_release_imports_and_commands`, `::test_tests_dir_never_reads_gcs_or_a_registry_or_a_release` | `from google.cloud import (storage,)` in a test file; `["gh", "release", "download"]` (planted in `::test_ast_detector_catches_the_shapes_it_must`) |
| No `pull_request_target`, no workflow that dispatches another | `test_workflow_policy.py::test_no_pull_request_target_and_no_workflow_dispatch_chains` | `gh workflow run ci.yml` (planted in the detector test) |

Rows after the first table were added 2027-01-02 after an independent reviewer got violations past
the first version. Their planted cases live in the detector tests (`*_catches_the_shapes_it_must`)
or in `tmp_path` repos, not in a scratch copy of this repo. Scan surface: workflows; local actions
named by any `uses: ./path`; scripts under `.github/`, `scripts/`, `tools/`, `deploy/`, `eval/` or
named after `bash|sh|python3 <path>`; their imports; Makefiles (when CI runs `make`); `tests/`.
Shell lines are joined across backslash continuations before every line pattern.

**3. No data where a fork can read it.** Models come from the private Hugging Face dataset
`gauravgandhi2411/triageiq-ci-models` (`scripts/release_models.py`), cached only as AES-256
ciphertext keyed from `HF_TOKEN` (`.github/actions/models/action.yml`). Both releases are drafts
(unauthenticated asset URLs return 404; the public releases list is empty, VERIFIED 2027-01-01).
The plaintext `models-<hash>` caches were deleted 2027-01-01.

## Worst case per path at 300 commits a day

Prices as above; INR at about 80.8 per USD, derived from the incident figures (BELIEVED).

| Path | Trigger | Runs/day | Before (Dec 2026) | Now |
|---|---|---|---|---|
| eval-gate.yml, Cloud Storage reads | push (every branch) + PR | 600 | 8 downloads/commit = 7.0 GiB = $0.84 = INR 68/commit; INR 20,400/day | no GCS read in any workflow (test), no token (WIF), no bucket role: INR 0 |
| eval-gate.yml on the 369 stale remote branches that still carry the old gsutil workflow | push to that branch + PR | up to 600 | same as above | sign-in refused (proved, run 53178734057) and no bucket role: INR 0 |
| ci.yml | push main + PR | 300 | INR 0 (no GCP) | INR 0 |
| deploy.yml | manual dispatch only | 0 from commits | image push to AR (ingress free), candidate revision, smoke requests | same; a re-enabled push trigger would deploy once per matching main push (queued) |
| health-monitor.yml, post-deploy-smoke.yml | dispatch only (paused) | 0 | up to 48/day each on the old 30-min schedule | at most 24/day if re-enabled (test); no GCP sign-in |
| record-cassette.yml | dispatch only | 0 | Secret Manager read | no GCP sign-in |
| Fork PRs | pull_request | 300 | no secrets, no token | same; cache is ciphertext |

## Detection: daily cost monitor (designed, NOT enabled)

For the day a guard is bypassed. It reads two Cloud Monitoring metrics for the last 24 hours and
fails the run (GitHub emails the owner) above a threshold.

Metrics (descriptors read from the Monitoring API 2027-01-01, VERIFIED):

- `storage.googleapis.com/network/sent_bytes_count`: DELTA INT64, bytes, labels `response_code`,
  `method`; resource label `bucket_name`. It does not separate internet egress from traffic
  inside Google, so the threshold is on all bytes sent. Nothing should read the models bucket
  now (the image carries its own model files), so the expected value is 0.
- `run.googleapis.com/container/billable_instance_time`: DELTA DOUBLE, seconds, summed over
  instances; resource label `service_name`.

The exact query was run once on 2027-01-01. For the last 24 hours it returned 0 bytes (no series)
and 0 s. For 2026-12-29 it returned 303.5 GiB for `triageiq-prod-260812-models`, so the incident
would have failed the monitor on its worst day.

Thresholds (fail when exceeded):

| Metric | Threshold / 24 h | Why |
|---|---|---|
| bytes sent, any one bucket | 1 GiB | free tier 100 GB/month (about 3.3 GB/day), shared by the billing account. One full model set is 0.875 GiB, so one deliberate download passes and a second one fails |
| Cloud Run billable instance time, any one service | 3,000 s | the vCPU tier (180,000 vCPU-s/month) at 2 vCPU covers 90,000 instance-s a month, i.e. 3,000 s a day; one min-instance alone is 86,400 s/day |

Cost: one run a day on a public-repo runner ($0). The query returns 2 to 3 time series per run,
under 100 a month, against Monitoring's free 1 million time series returned per billing account
per month (Google Cloud Observability pricing, read 2027-01-01). Data leaving Google: only the
query responses (a few KB of JSON). It reads no bucket, image or service.

Identity (create at relink; only this workflow, only on main, only schedule or manual runs,
metrics read only; `roles/monitoring.viewer` has 35 permissions, none in storage, run,
secretmanager, artifactregistry or iam, VERIFIED with `gcloud iam roles describe`):

```bash
ACCT=--account=gaurav.gandhi1129@gmail.com
PROJ=--project=triageiq-prod-260812
gcloud iam service-accounts create triageiq-cost-monitor $PROJ $ACCT \
  --display-name="TriageIQ cost monitor (read-only metrics)"
gcloud projects add-iam-policy-binding triageiq-prod-260812 $ACCT --condition=None \
  --member=serviceAccount:triageiq-cost-monitor@triageiq-prod-260812.iam.gserviceaccount.com \
  --role=roles/monitoring.viewer
# A second provider in the same pool: one attribute condition per provider. The deployer's
# binding is scoped to deploy.yml's workflow_ref, so a token from this provider cannot reach it.
gcloud iam workload-identity-pools providers create-oidc gh-cost-monitor \
  --workload-identity-pool=gh-actions-pool --location=global $PROJ $ACCT \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.workflow_ref=assertion.workflow_ref" \
  --attribute-condition='assertion.repository_id=="1241492449" && assertion.ref=="refs/heads/main" && assertion.workflow_ref=="gaurav-gandhi-2411/triage-iq/.github/workflows/cost-monitor.yml@refs/heads/main" && assertion.event_name in ["schedule", "workflow_dispatch"]'
gcloud iam service-accounts add-iam-policy-binding \
  triageiq-cost-monitor@triageiq-prod-260812.iam.gserviceaccount.com $PROJ $ACCT \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/1014562031321/locations/global/workloadIdentityPools/gh-actions-pool/attribute.workflow_ref/gaurav-gandhi-2411/triage-iq/.github/workflows/cost-monitor.yml@refs/heads/main"
gh variable set GCP_COST_MONITOR_PROVIDER --repo gaurav-gandhi-2411/triage-iq \
  --body projects/1014562031321/locations/global/workloadIdentityPools/gh-actions-pool/providers/gh-cost-monitor
```

To enable it, one PR adds `.github/workflows/cost-monitor.yml` (the YAML below, unchanged) and makes
two edits in `tests/test_no_gcs_in_ci.py`:

1. `GCP_AUTH_ALLOWED = {".github/workflows/deploy.yml", ".github/workflows/cost-monitor.yml"}`
2. `test_gcp_auth_allowed_is_exactly_deploy_yml` asserts
   `{DEPLOY, ".github/workflows/cost-monitor.yml"} == GCP_AUTH_ALLOWED`. Its name then reads wrong;
   rename it in the same edit.

`tests/test_workflow_policy.py` needs no change. The YAML passes R1 only because the Cloud
Monitoring metric namespace `storage.googleapis.com/network/` is exempt (a metric type, not an API
path); a URL-form `https://storage.googleapis.com/...` is still a read, even for a bucket named
`network`.

Checked 2027-01-02 in a scratch copy of the repo at the commit that adds the guard changes, with
this YAML written to `.github/workflows/cost-monitor.yml` (VERIFIED, pytest output):

| Step | Result |
|---|---|
| Workflow added, no test edits | 1 failed, 117 passed: `test_gcp_sign_in_only_in_deploy_yml` (the auth action and the `id-token: write` grant) |
| Only edit 1 | 1 failed, 117 passed: `test_gcp_auth_allowed_is_exactly_deploy_yml` |
| Edits 1 and 2 | `test_no_gcs_in_ci.py`, `test_workflow_policy.py`, `test_deploy_paths_filter.py`, `test_smoke_quota_pass.py`: 135 passed |

```yaml
name: Cost monitor (daily)
on:
  schedule:
    - cron: '23 6 * * *'
  workflow_dispatch:
concurrency:
  group: cost-monitor
  cancel-in-progress: true
jobs:
  check:
    runs-on: ubuntu-latest
    timeout-minutes: 5
    permissions:
      contents: read
      id-token: write
    steps:
      - uses: google-github-actions/auth@v3
        with:
          workload_identity_provider: ${{ vars.GCP_COST_MONITOR_PROVIDER }}
          service_account: triageiq-cost-monitor@triageiq-prod-260812.iam.gserviceaccount.com
      - uses: google-github-actions/setup-gcloud@v3
      - name: Fail above the thresholds (fails closed if the query fails)
        env:
          MAX_BUCKET_BYTES: "1073741824"   # 1 GiB / 24 h per bucket
          MAX_RUN_SECONDS: "3000"          # billable instance-seconds / 24 h per service
        run: |
          set -euo pipefail
          TOKEN=$(gcloud auth print-access-token)
          END=$(date -u +%Y-%m-%dT%H:%M:%SZ); START=$(date -u -d '-24 hours' +%Y-%m-%dT%H:%M:%SZ)
          q() {  # metric type, group-by label -> JSON on stdout; curl -f fails on any HTTP error
            curl -fsS -G -H "Authorization: Bearer ${TOKEN}" \
              "https://monitoring.googleapis.com/v3/projects/triageiq-prod-260812/timeSeries" \
              --data-urlencode "filter=metric.type=\"$1\"" \
              --data-urlencode "interval.startTime=${START}" --data-urlencode "interval.endTime=${END}" \
              --data-urlencode "aggregation.alignmentPeriod=86400s" \
              --data-urlencode "aggregation.perSeriesAligner=ALIGN_SUM" \
              --data-urlencode "aggregation.crossSeriesReducer=REDUCE_SUM" \
              --data-urlencode "aggregation.groupByFields=$2"
          }
          q storage.googleapis.com/network/sent_bytes_count resource.label.bucket_name > gcs.json
          q run.googleapis.com/container/billable_instance_time resource.label.service_name > run.json
          python3 - <<'PY'
          import json, os, sys
          bad = []
          for f, label, limit, unit in (
              ("gcs.json", "bucket_name", int(os.environ["MAX_BUCKET_BYTES"]), "bytes"),
              ("run.json", "service_name", float(os.environ["MAX_RUN_SECONDS"]), "s"),
          ):
              for s in json.load(open(f)).get("timeSeries", []):  # no series = 0
                  name = s["resource"]["labels"].get(label, "?")
                  total = sum(float(next(iter(p["value"].values()))) for p in s["points"])
                  print(f"{f}: {name} = {total:,.0f} {unit} (limit {limit:,.0f})")
                  if total > limit:
                      bad.append(f"{name}: {total:,.0f} {unit} > {limit:,.0f}")
          if bad:
              print("::error::cost threshold exceeded in the last 24 h: " + "; ".join(bad))
              sys.exit(1)
          PY
```

It does not check whether billing is enabled. `gcloud billing projects describe` still reports
`billingEnabled: true` for this project while the billing account itself is closed (VERIFIED
2027-01-01), so that field alone would have given a false pass. Reading the account's `open` flag
needs a role on the billing account, not the project.

## Pre-relink checklist

Run in order, each with `--account=gaurav.gandhi1129@gmail.com`.

1. Confirm the credential layer is still in place (no changes expected):
   `gcloud iam workload-identity-pools providers describe gh-actions-provider --workload-identity-pool=gh-actions-pool --location=global --project=triageiq-prod-260812 --format="value(attributeCondition)"`
   and `gcloud storage buckets get-iam-policy gs://triageiq-prod-260812-models` (no
   `triageiq-deployer` entry).
2. Confirm `main` CI is green and contains `tests/test_workflow_policy.py` and the extended
   `tests/test_no_gcs_in_ci.py`.
3. Link billing (GG).
4. Narrow Artifact Registry to the one repo. This was refused while billing was closed
   (`PERMISSION_DENIED: This API method requires billing to be enabled.`, 2027-01-01):
   `gcloud artifacts repositories add-iam-policy-binding triageiq --location=us-central1 --project=triageiq-prod-260812 --member=serviceAccount:triageiq-deployer@triageiq-prod-260812.iam.gserviceaccount.com --role=roles/artifactregistry.writer`
   then, after one successful deploy,
   `gcloud projects remove-iam-policy-binding triageiq-prod-260812 --member=serviceAccount:triageiq-deployer@triageiq-prod-260812.iam.gserviceaccount.com --role=roles/artifactregistry.writer --condition=None`.
5. First deploy after relink: watch the "Authenticate to GCP" step. The deployer binding is now
   the `attribute.workflow_ref` principalSet (not exercised by a real deploy yet). If that step
   fails with a permission error on `iam.serviceAccounts.getAccessToken`, restore the old binding
   (the provider condition still limits sign-in to deploy.yml on main):
   `gcloud iam service-accounts add-iam-policy-binding triageiq-deployer@triageiq-prod-260812.iam.gserviceaccount.com --project=triageiq-prod-260812 --role=roles/iam.workloadIdentityUser --member="principalSet://iam.googleapis.com/projects/1014562031321/locations/global/workloadIdentityPools/gh-actions-pool/attribute.repository/gaurav-gandhi-2411/triage-iq"`
6. The live service still has `maxInstanceCount` 3; the next deploy applies `--max-instances 1`
   from deploy.yml.
7. Create the cost monitor identity and workflow (section above) and run it once by hand.
8. Add the repository Actions secret `GROQ_API_KEY` before re-enabling health-monitor.yml or
   running record-cassette.yml. They no longer sign in to GCP, so they cannot read Secret
   Manager.
9. Optional hardening: `gcloud storage buckets update gs://triageiq-prod-260812-models --public-access-prevention`
   (today "inherited", not enforced; no public member exists).

## What these guards do not catch

- A workflow that downloads from a Google URL the patterns do not know (for example a signed URL
  built at runtime). The credential layer still stops a signed-in read; an anonymous public
  object would not need credentials, and no bucket is public today.
- A script started through a dynamically built shell string, which the reachability walk cannot
  follow. More generally, anything assembled at runtime: a command or URL joined from pieces
  (`"gs:" + "//"`, `f"{tool} release download"`), `eval`, `getattr`, base64.
- Code in other languages. Python, shell, PowerShell and Makefiles are scanned; a `node x.js`,
  `npm run` script (package.json), Go or Ruby program that reads GCS or a release is not. A
  third-party action (`uses: owner/repo@v1`) is judged by name only, not by what it does inside,
  and a reusable workflow from another repo is not read.
- In Python and in `tests/`, a command string is flagged only where the command starts (line start,
  or after `;`, `&`, `|`, `(`). `env X=1 gsutil ...` or `sudo gsutil ...` inside a Python string
  passes; the same line in a workflow is caught by the unanchored line patterns.
- `tests/` imports of first-party modules are not followed (a test that imports
  `tools/groq_budget/gcs_state.py` and calls it against a real bucket passes; the inventory
  `KNOWN_GCS_FILES` only stops CI entry points from importing it). `tests/` files that are not
  Python are not read, and `tests/test_no_gcs_in_ci.py` and `tests/test_workflow_policy.py` are
  excluded from the AST scan because they hold the patterns as data.
- `gh api` against releases is caught when `/releases` is a literal in the command; a path built
  from variables is not. GraphQL `releases(` is caught, other GraphQL shapes are not.
- A Google API host other than storage, the registry and the token services (for example
  `run.googleapis.com`) reached with `curl`. It needs a token, which only deploy.yml and the
  monitor can get, but no test reads for it.
- Triggers: `workflow_run` and `repository_dispatch` chains are not policed (only
  `pull_request_target` and `gh workflow run`/the dispatches API written in a workflow file; a
  script that dispatches is not read for it). Concurrency is checked at workflow level only, and
  `cancel-in-progress` cancels only within one group, so a workflow that sets its own group per
  branch name still runs once per branch.
- A `run:` folded with `>` or spread over several plain lines is refused, but other multi-line
  values (for example `with: script: >` for github-script) are scanned line by line, so a command
  split across lines there can pass.
- Cost that does not come from GitHub: public traffic to the Cloud Run URL (it is `allUsers`
  invokable), UptimeRobot probes, a human running `gsutil` locally. The daily monitor is the
  control for those.
- `deploy.yml` itself: it is allowed to sign in and push images. Its push trigger is commented
  out. Re-enabling it deploys on matching pushes to main, queued, not cancelled.
- Scraped-issue-derived data that is committed to the repo (about 47.7 MB of parquet, jsonl and
  cassette files in `data/`, `eval/` and `reports/`). These tests stop new uploads, not files
  already in git history.
