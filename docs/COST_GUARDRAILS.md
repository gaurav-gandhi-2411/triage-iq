# Cost guardrails

Zero spend is a hard rule. This file lists every paid service TriageIQ touches, the free tier it
must stay under, what was measured, and what would push it over. Written 2026-12-31 after the
GCS egress incident (below).

Every free-tier figure is **BELIEVED**: it comes from Google's and the vendors' public pricing
pages as last read, not re-read on 2026-12-31. Check each one against the pricing page before
relying on it. Measured figures are **VERIFIED** from the Cloud Monitoring API for project
`triageiq-prod-260812` (December 2026 unless stated). The query script and its output are
described in the PR that added this file.

**Free tiers are per billing account, not per project.** Cloud Run's and Cloud Storage's monthly
allowances are shared by every project on the account. The closed account
`01285B-91E4CB-70AD7E` also billed `reviewiq-prod-260813`, `stylemaitri-prod-260813` and
`dealhunter-prod-260812`. A cost that is free for one project alone can be billed once the others
are added.

## The rule

Before any change that adds a download, a deploy, an image or a scheduled job, state its cost at
the expected volume (per run × runs per day × 30) against the free tier of this table, in the PR
body. If you cannot state it, the change is not ready.

## Services

| Service | Free tier (BELIEVED) | Measured, Dec 2026 (VERIFIED) | What pushes it over |
|---|---|---|---|
| Cloud Storage egress | 100 GB/month from North America (excl. China, Australia) | 649.9 GiB (Oct: 850.9). After this PR, CI reads nothing from GCS | Any repeated download to a machine outside Google. One full model set is 0.875 GiB, so about 114 downloads a month use the whole tier |
| Cloud Storage storage | 5 GB-month Standard in us-central1/us-east1/us-west1 | 0.875 GiB (21 objects) | More than 5 GB of models, or a bucket in another region (no free storage there) |
| Cloud Storage operations | 5,000 Class A, 50,000 Class B per month | 30,987 ReadObject (Class B) | CI listing or reading object by object (12,763 reads on 12-29 alone) |
| Cloud Run CPU | 180,000 vCPU-s/month, request-based billing | 15,138 vCPU-s (8.4%) | `--min-instances` ≥ 1 or `--no-cpu-throttling`. At 2 vCPU / 4 GiB the tier covers 90,000 instance-seconds (25 hours) of active time a month, shared across the account |
| Cloud Run memory | 360,000 GiB-s/month | 18,592 GiB-s (5.2%) | Same as CPU. One always-on 4 GiB instance uses 10.7M GiB-s a month, 30× the tier. `dealhunter` (min 1 instance) used 5.25M GiB-s in Dec |
| Cloud Run requests | 2,000,000/month | 9,652 | Not a realistic risk at this traffic; the CPU and memory tiers run out first |
| Artifact Registry | 0.5 GB storage/month | 12.7 GB on 2026-12-29; policy keeps 3 images (≤ 7.5 GB) | Every image retained. One image is about 2.5 GB, so even one image is over the tier. See the delete-after-serving design in `docs/MIGRATION_HANDOFF.md` |
| Cloud Logging | 50 GiB ingestion per project/month | 0.02 GiB | Debug-level request-body logging, or a log loop |
| Secret Manager | 6 active secret versions, 10,000 access operations/month | 2 secrets; 230 API calls | New secret versions on every deploy, or reading a secret per request instead of at start |
| Cloud Monitoring | GCP system metrics free; uptime checks free tier | not billed | Custom metrics over the free allotment, or many uptime checks |
| IAM, STS, IAM Credentials (WIF) | no charge | 2,036 STS, 1,378 token calls | — |
| Cloud Build | not enabled (images build on GitHub runners) | 0 | Enabling it for builds |
| Network egress from Cloud Run | 1 GB/month North America | about 0 GiB | Large responses at volume |

Outside GCP, all $0 today:

| Service | Limit (VERIFIED where quoted) | Use |
|---|---|---|
| Hugging Face private storage | Free user or org: "Best-effort" public storage, "100GB" private storage (huggingface.co/docs/hub/storage-limits, read 2026-12-31) | Model files for CI, private dataset `gauravgandhi2411/triageiq-ci-models`, tag `models-<manifest hash>`, 21 files, 939,813,363 bytes. Was a public GitHub release until 2026-12-31 (now a draft): the files hold scraped issue text. |
| GitHub Actions cache | 10 GB per repo; entries unused for 7 days are evicted (BELIEVED) | `.model-cache`, the model files encrypted with HF_TOKEN (fork PRs can restore base-branch caches), keyed on `MANIFEST.sha256`, about 0.7 GB |
| GitHub Actions minutes | free for public repos (BELIEVED) | CI |
| Groq | free-tier tokens per day (TPD) per model | `/triage`, recordings, smoke tests |
| Hugging Face Spaces | free CPU Space | demo UI |
| UptimeRobot | free plan | 27 probe IPs, about 8,400 `HEAD /health` a month |

## The 2026-12 incident

**What happened.** Every eval-gate job downloaded the model set from GCS twice: once in the
download step, then again in the drift guard (`scripts/verify_model_manifest.py` re-downloaded
every file to hash it). Each commit on a PR branch ran eval-gate twice (push on every branch plus
pull_request). That is 8 full downloads per commit.

**Size.** 12-29 had 96 eval-gate runs and 303.5 GiB of egress. CI step timings explain 98% of the
bytes on 12-29 and 12-30 hour by hour; the rest is retries and one cancelled step.

**Cost.** About $67 in Dec and $91 in Oct at $0.12/GiB (BELIEVED price), before tax.

**Fix.**
- CI fetches the files from a private Hugging Face dataset (HF_TOKEN), at most once per run and only when the manifest
  changes (actions/cache).
- The drift guard hashes the downloaded files instead of downloading them again.
- One run per commit.
- `tests/test_no_gcs_in_ci.py` fails if any workflow, local action or script run by CI reads GCS.
