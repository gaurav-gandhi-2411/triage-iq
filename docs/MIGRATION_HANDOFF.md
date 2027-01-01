# Migration handoff: TriageIQ to a new GCP project

For GG. Nothing here has been done. Billing account `01285B-91E4CB-70AD7E` is closed and
`triageiq-prod-260812` serves 500 ("billing is disabled") since 2026-12-31 09:54 UTC. Values
below are read from the live service and the repo on 2026-12-31 (VERIFIED unless marked).

## Day one, before anything is deployed

1. **Budget alert.** On the new billing account, create a budget scoped to the project:
   - amount INR 100;
   - alert thresholds at 1%, 50% and 100% of actual spend, plus 100% of forecasted spend;
   - email to the account owner.

   A budget only alerts; it does not stop spending. Zero spend therefore also depends on the
   settings below.
2. **Create the project as `gaurav.gandhi1129@gmail.com`** and confirm that account is Owner with
   `gcloud projects get-iam-policy`. This follows the sole-identity mandate.
3. **Enable only these APIs:** `run`, `artifactregistry`, `secretmanager`, `iamcredentials`,
   `sts`, `logging`, `monitoring`. Do not enable `storage` for the CI path, `cloudbuild` or
   `compute`.

## What must NOT be recreated

- **No bucket in the CI path.** CI gets models from the private Hugging Face dataset (secret `HF_TOKEN`)
  (`scripts/release_models.py`, `.github/actions/models`). Do not create
  `<project>-models` or give the deployer SA `storage.objectViewer`.
  `tests/test_no_gcs_in_ci.py` fails any PR that adds a GCS read to CI.
- **No image retention.** Use the delete-after-serving design below, or a cleanup policy that keeps
  at most one image. One image (about 2.5 GB) already exceeds the 0.5 GB free tier.
- **No minimum instances and no always-on CPU:** `--min-instances 0 --cpu-throttling`. One
  always-on 4 GiB instance uses about 30× the account's memory free tier.
- **No tagged test revisions left behind.** The old service still has 9 tags
  (d921, d924, d925, vsidx-served, vsidx-v2, vsidx-v2-llm, sig-nollm, sig-v1, candidate). They
  cost nothing idle, but each tag is a URL that can cold-start an instance.
- **No GCS-backed cloud recording** (`scripts/cloud_recording/`, `tools/groq_budget/gcs_state.py`)
  unless GG decides it, with its cost stated first.

## Cloud Run service `triageiq-api`

| Setting | Value |
|---|---|
| Region | us-central1 (Cloud Run free tier and lower prices, BELIEVED) |
| CPU / memory | 2 vCPU / 4 GiB |
| Instances | min 0, max 1 per revision (`deploy.yml`; was 3 until 2027-01; service-level max was 10). One instance caps spend and makes the in-memory rate limits global |
| Concurrency / timeout | 8 / 300 s |
| CPU allocation | request-based (`--cpu-throttling`), startup CPU boost on |
| Startup probe | `httpGet /health :8080`, timeout 10 s, period 10 s, failureThreshold 30 |
| Ingress / auth | all, `--allow-unauthenticated` |
| Runtime service account | `triageiq-api-runtime@<project>` with no project roles; `secretAccessor` on the two secrets only |

Env flags on the live revision (`gcloud run services describe`, VERIFIED):

| Flag | Value |
|---|---|
| `ENVIRONMENT` | `prod` |
| `TRIAGE_CLEAN_REQUEST_BODY` | `1` |
| `TRIAGE_VSCODE_CLASSIFIER` | `family_v2` |
| `TRIAGE_K8S_INDEX` | `v2` |
| `TRIAGE_RESOLUTION_EVIDENCE` | `1` |
| `TRIAGE_K8S_RECENT_MEDIAN` | `1` |

Flags the code reads that are **not set** in production, so they run at their code defaults:
- `TRIAGE_K8S_CLASSIFIER` (the `sig/*` classifier, D99, default off);
- `TRIAGE_PROMPT_SCORE_SHARES` (D99.2, default off);
- `TRIAGE_VSCODE_INDEX`, `TRIAGE_RATE_LIMIT_FALLBACK`, `TRIAGE_CLASSIFIER_DECIDES_COMPONENT`,
  `TRIAGE_ENABLE_ABSTENTION_GATE`, `TRIAGE_PRIORITY_MODEL`, `TRIAGE_PROMPT_INCLUDE_BUCKET`;
- `TRIAGE_PROMPT_INCLUDE_ATTRIBUTION` (default `1`), `TRIAGE_LLM_TIME_BUDGET_S` (default `15`),
  `TRIAGE_MAX_TOKENS` (default `2048`);
- `CORS_ALLOWED_ORIGINS`.

Recreate the six set flags exactly; deploy.yml's `--update-env-vars` line already carries them.

## Secrets (names only)

- **Secret Manager:**
  - `groq-api-key` → env `GROQ_API_KEY`;
  - `metrics-token` → env `METRICS_TOKEN`.
- **GitHub repository secret:** `SMOKE_TEST_METRICS_TOKEN`. It must equal `metrics-token`.
- **GitHub repository variable:** `GCP_WIF_PROVIDER`.

## Workload Identity Federation (GitHub Actions → GCP, no keys)

`scripts/setup_wif.sh` with `PROJECT_ID` changed:
- pool `gh-actions-pool`, OIDC provider `gh-actions-provider`, issuer
  `https://token.actions.githubusercontent.com`;
- attribute mapping `google.subject=assertion.sub, attribute.repository=assertion.repository,
  attribute.actor=assertion.actor`;
- **condition** `attribute.repository == 'gaurav-gandhi-2411/triage-iq'`;
- `roles/iam.workloadIdentityUser` for that principalSet on `triageiq-deployer@<project>`.

It prints the provider name; set it as the `GCP_WIF_PROVIDER` variable.

Deployer SA `triageiq-deployer@<project>` roles (from `deploy/scripts/setup_gcp.sh`, minus the
bucket):
- `artifactregistry.writer` on the repo;
- `run.developer` on the service;
- `iam.serviceAccountUser` on the runtime SA;
- `secretmanager.secretAccessor` on both secrets.

## Image build

`deploy.yml`:
- the models action fetches the files from the private Hugging Face dataset (secret `HF_TOKEN`);
- then `docker build -f docker/Dockerfile.prod -t <region>-docker.pkg.dev/<project>/triageiq/api:<sha>`;
- push;
- `gcloud run deploy … --no-traffic --tag=candidate`;
- smoke test against the candidate URL;
- `update-traffic --to-latest`.

Models are baked into the image; the service reads no bucket at runtime.

To switch deploys back on:
1. Replace `triageiq-prod-260812` in the deploy.yml `env` block, the WIF service-account lines in
   the workflows, `scripts/setup_*.sh` and `deploy/scripts/*.sh`.
2. Uncomment the `push:` block in deploy.yml.
3. Uncomment the `schedule:` lines in `health-monitor.yml` and `post-deploy-smoke.yml` (each file
   says which lines).
4. Point the health monitor and UptimeRobot at the new URL.

## Image storage design: delete after serving (NOT active)

**Evidence.**
- Revision `00104-zax` started from zero on 2026-12-28 and answered `/health` 200 after the
  cleanup policy had deleted its image. This is recorded in
  `deploy/artifact-registry-cleanup-policy.README.md` and `docs/OPEN_DECISIONS.md` §8.
- That day's metrics show 70.9 billable instance-seconds and one 200 on tag `d921` (VERIFIED,
  Monitoring and request logs).
- Cloud Run therefore serves, and cold-starts, a revision from its own copy of the image (BELIEVED
  from that one observation; the Cloud Run docs page was not read).

**Limits** (BELIEVED, not tested):
- A new revision, such as a flag change, needs an image, so it means a rebuild and redeploy.
- Rolling traffic back to an older revision should still work.

Proposed step, after "Promote candidate to live traffic", only on success:

```yaml
      # Keep $0 image storage: the serving revision runs from Cloud Run's copy of its image.
      # Deletes every version in the repo, including this run's, only after promotion succeeded.
      - name: Delete images after serving (cost guardrail)
        if: success()
        run: |
          for d in $(gcloud artifacts docker images list ${{ env.IMAGE }} \
                       --format='value(version)'); do
            gcloud artifacts docker images delete "${{ env.IMAGE }}@$d" --delete-tags --quiet
          done
```

Before activating it:
1. On the new project, deploy once.
2. Delete that image and force a cold start of the revision with `/health` after 15 minutes idle.
3. Shift traffic to the previous revision and back.

Activate the step only if both work.

Risk: if Cloud Run ever drops its copy, the revision cannot start and a rebuild is needed (about
10 minutes, from git and the private Hugging Face dataset).
