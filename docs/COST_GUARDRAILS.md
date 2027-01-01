# Cost guardrails

Zero spend is a hard rule. This file lists every paid service TriageIQ touches, the free tier it
must stay under, what was measured, and what would push it over. Written 2026-12-31 after the
GCS egress incident (below).

Every Google Cloud free-tier figure and price below was re-read on **2027-01-01** from the page
named in [Sources](#sources) and is **VERIFIED** against that page's text, except where a cell says
UNVERIFIED. Google changes these pages; re-read them before relying on a figure. Measured figures are **VERIFIED** from the Cloud Monitoring API for project
`triageiq-prod-260812` (December 2026 unless stated). The query script and its output are
described in the PR that added this file.

**Free tiers are per billing account, not per project.** Cloud Run's and Cloud Storage's monthly
allowances are shared by every project on the account (Cloud Run pricing: "The free tier usage is
aggregated across projects by billing account"; Artifact Registry: "Pricing applies to billing
accounts, not individual Google Cloud projects"). Cloud Logging's allowance is per project. The closed account
`01285B-91E4CB-70AD7E` also billed `reviewiq-prod-260813`, `stylemaitri-prod-260813` and
`dealhunter-prod-260812`. A cost that is free for one project alone can be billed once the others
are added.

## The rule

Before any change that adds a download, a deploy, an image or a scheduled job, state its cost at
the expected volume (per run × runs per day × 30) against the free tier of this table, in the PR
body. If you cannot state it, the change is not ready.

## Services

| Service | Free tier (VERIFIED 2027-01-01, see Sources) | Measured, Dec 2026 (VERIFIED) | What pushes it over |
|---|---|---|---|
| Cloud Storage egress | 100 GB/month from North America to each Google Cloud data transfer destination (Australia and China excluded) [S2]. Beyond it, $0.12/GiB for the first 10 TiB to worldwide destinations excl. Asia and Australia [S2] | 649.9 GiB (Oct: 850.9). After this PR, CI reads nothing from GCS | Any repeated download to a machine outside Google. One full model set is 0.875 GiB, so about 114 downloads a month use the whole tier |
| Cloud Storage storage | 5 GB-months Standard, only in US-WEST1, US-CENTRAL1, US-EAST1 [S2, S6] | 0.875 GiB (21 objects) | More than 5 GB of models, or a bucket in another region (no free storage there) |
| Cloud Storage operations | 5,000 Class A, 50,000 Class B per month [S2, S6] | 30,987 ReadObject (Class B) | CI listing or reading object by object (12,763 reads on 12-29 alone) |
| Cloud Run CPU | 180,000 vCPU-s/month, request-based billing (instance-based: 240,000) [S1, S6] | 15,138 vCPU-s (8.4%) | `--min-instances` ≥ 1 or `--no-cpu-throttling`. At 2 vCPU / 4 GiB the tier covers 90,000 instance-seconds (25 hours) of active time a month, shared across the account |
| Cloud Run memory | 360,000 GiB-s/month, request-based (instance-based: 450,000) [S1, S6] | 18,592 GiB-s (5.2%) | Same as CPU. One always-on 4 GiB instance uses 10.7M GiB-s a month, 30× the tier. `dealhunter` used 5.25M GiB-s in Dec. Its min instances: current live value 1, target 0, applied at relink (GCP refuses the change while billing is closed; the deploy config is already 0, agentic-travel-booking-system #166; the change is the first command after that project is linked to billing) |
| Cloud Run requests | 2 million/month [S1, S6] | 9,652 | Not a realistic risk at this traffic; the CPU and memory tiers run out first |
| Artifact Registry | 0.5 GiB-month storage, per billing account [S3, S6] | 12.7 GB on 2026-12-29; policy keeps 3 images (≤ 7.5 GB) | Every image retained. One image is about 2.5 GB, so even one image is over the tier. See the delete-after-serving design in `docs/MIGRATION_HANDOFF.md` |
| Cloud Logging | first 50 GiB per project per month [S4, S6] | 0.02 GiB | Debug-level request-body logging, or a log loop |
| Secret Manager | 6 active secret versions, 10,000 access operations per month [S5, S6] | 2 secrets; 230 API calls | New secret versions on every deploy, or reading a secret per request instead of at start |
| Cloud Monitoring | uptime checks: 1 million executions a month per project free [S4]. System metrics free: UNVERIFIED (not re-read) | not billed | Custom metrics over the free allotment, or many uptime checks |
| IAM, STS, IAM Credentials (WIF) | IAM API: "free of charge" [S7]. WIF/STS: UNVERIFIED (the WIF page states no price) | 2,036 STS, 1,378 token calls | — |
| Cloud Build | not enabled (images build on GitHub runners) | 0 | Enabling it for builds |
| Network egress from Cloud Run | 1 GiB/month within North America [S1] | about 0 GiB | Large responses at volume |

### Sources

Read 2027-01-01. Figures are as the page text states them.

- [S1] https://cloud.google.com/run/pricing
- [S2] https://cloud.google.com/storage/pricing (Always Free usage limits, and data transfer)
- [S3] https://cloud.google.com/artifact-registry/pricing
- [S4] https://cloud.google.com/stackdriver/pricing
- [S5] https://cloud.google.com/secret-manager/pricing
- [S6] https://docs.cloud.google.com/free/docs/free-cloud-features (redirected from cloud.google.com)
- [S7] https://cloud.google.com/iam/pricing

Outside GCP, all $0 today:

| Service | Limit (VERIFIED where quoted) | Use |
|---|---|---|
| Hugging Face private storage | Free user or org: "Best-effort" public storage, "100GB" private storage (huggingface.co/docs/hub/storage-limits, read 2026-12-31) | Model files for CI, private dataset `gauravgandhi2411/triageiq-ci-models`, tag `models-<manifest hash>`, 21 files, 939,813,363 bytes. Was a public GitHub release until 2026-12-31 (now a draft): the files hold scraped issue text. |
| GitHub Actions cache | 10 GB per repo; entries unused for 7 days are evicted (BELIEVED) | `.model-cache`, the model files encrypted with HF_TOKEN (fork PRs can restore base-branch caches), keyed on `MANIFEST.sha256`: 939,861,649 bytes per entry (`gh cache list`, 2027-01-01). The plaintext `models-<hash>` entries were deleted on 2027-01-01 |
| GitHub Actions minutes | "GitHub Actions usage is free for standard GitHub-hosted runners in public repositories" (docs.github.com/en/actions/concepts/billing-and-usage, read 2027-01-01) | CI |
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

**Cost.** About $67 in Dec and $91 in Oct at $0.12/GiB (price VERIFIED 2027-01-01, [S2]), before tax.

**Fix.**
- CI fetches the files from a private Hugging Face dataset (HF_TOKEN), at most once per run and only when the manifest
  changes (actions/cache).
- The drift guard hashes the downloaded files instead of downloading them again.
- One run per commit.
- `tests/test_no_gcs_in_ci.py` fails if any workflow, local action or script run by CI reads GCS.
