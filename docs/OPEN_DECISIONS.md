# Decisions waiting on GG

As of 2026-12-28 (night), most important first. The ten decisions of 2026-12-27 are recorded as D97 in `docs/DECISION_LOG_2026-10.md`; what was done
about them is in `docs/RUN_STATUS.md`. VERIFIED means checked on that date or read from the named file. BELIEVED means inferred.

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | #402, both vscode indexes in the image | Merge | The index test, then the vscode recording |
| 2 | k8s answers are scored against labels production does not predict | Report k8s component match as not measurable for now | A fair component number in the 150-issue gate |
| 3 | #425, public text for the 35.1-day estimate | Merge | README and `/eval/summary` still say 3.04 days |
| 4 | #424, the flag in `deploy.yml` | Merge | Nothing; a recreated service would lose the flag |
| 5 | #415, torch audit in CI | Merge | Nothing; torch is unaudited until then |
| 6 | #326, monthly vscode retrain | Merge | Keeping the vscode classifier current |
| 7 | Second model on a Groq limit | Leave it off; decide after the last results | Nothing |
| 8 | Image storage at $0 | Keep three images for now | Nothing; about $0.50 a month |

## 1. #402: put both vscode indexes in the image

**State.** Updated with `main`. `eval-gate.yml` now downloads the two index folders, which was why its checks failed. Old images are deleted.

**Why v2 is worth testing** (`docs/QP_VSCODE_INDEX_V2_RESULTS_2026-11.md`, 1,705 duplicate queries): it finds the original issue in the top 5 for 30.8%
[28.7, 33.0] of queries, against 3.5% [2.7, 4.4] with the served index. On the 65 queries both can answer it is worse, 30 against 45.

**Effect of merging.** One deploy, with about 0.5 GB more per image. What is served does not change.

**Step for GG.** Mark #402 ready and merge it. The orchestrator then runs the pre-registered test of latency and memory (#400) and reports. It uses about 220,000
Groq tokens. No cutover follows without GG.

## 2. The k8s labels in the 150-issue set

**Evidence (VERIFIED).** 72 of the 74 recorded k8s issues have a `sig/*` gold label and the other 2 have `other`. Production's k8s classifier predicts `area/*`
names such as `kubectl` or `apiserver`. Exact match is therefore 0 of 74, and would be 0 for any model. ADR-0067 chose `sig/*` as the target, and the classifier
trained on it (95.4% top-3) was never put into production.

**Why it matters.** The 150-issue gate would show 0% for k8s components, and the judge sees the same `sig/*` gold when it scores the component.

| Option | Cost |
|---|---|
| Report it as not measurable for k8s | None. The gap stays visible. |
| Serve the `sig/*` classifier | It changes every k8s prompt, so all 75 answers have to be recorded again (3 to 4 days of tokens). |
| Map `area/*` to `sig/*` for scoring | A mapping has to be written and agreed before any scoring. |

**Recommendation.** The first now. The second is the real fix. If GG wants it, it should come before the baseline, so the k8s half is recorded only once more.

**Step for GG.** Reply with the option.

## 3. #425: public text for the 35.1-day estimate

Production has served it since 2026-12-28. The number check passes (221 numbers, 0 uncovered). **Step for GG.** Mark ready and merge. It triggers one deploy.

## 4. #424: the flag in `deploy.yml`

Deploys already keep the flag; the last two did (VERIFIED). **Step for GG.** Mark ready and merge. It triggers one deploy.

## 5. #415: audit torch in CI

Up to date with `main`. A long OSV outage would block merges until a rerun. **Step for GG.** Mark ready and merge.

## 6. #326: monthly vscode retrain

The data was refreshed on 2026-12-28: 114,483 issues, up to that day. The workflow itself has never run.

**Steps for GG.**
1. In Settings > Actions > General, allow GitHub Actions to create pull requests.
2. Mark #326 ready, merge it, and start it once by hand from the Actions tab.

## 7. gpt-oss-20b when Groq limits gpt-oss-120b

**State.** Built and merged, off (`TRIAGE_RATE_LIMIT_FALLBACK`, #422). The response and the UI name the model that answered.

**Evidence so far (24 of 30 issues, `D:\triageiq-data\fallback_probe_2026-12`).**

| | k8s | vscode |
|---|---|---|
| Usable answer | 7 of 15 | 7 of 9 |
| Left out required fields | 6 | 2 |
| Ran out of output tokens | 2 | 0 |
| Component exact match | not measurable, see 2 | 6 of 9 |

The last 6 vscode issues need the next daily allowance. Judge scores exist for 3 k8s issues only (20b 14, 14, 12; 120b 14, 14, 13), too few to conclude anything.

**Reading.** A failed fallback gives the same signals-only answer as today, so switching it on would not make a limited request worse. It would help only
about half of k8s requests. The earlier figure of 19 valid answers out of 20 did not hold up here.

**Recommendation.** Leave it off until the last results are in. Nothing for GG to do yet.

## 8. Image storage at $0

**Today.** Three images of 1.8 GB. The free tier is 0.5 GB. At $0.10 per GB a month that is about $0.50 (BELIEVED, from the public price). The cleanup policy
deletes only images older than 14 days and always keeps 15 versions, which is five images, so storage grows back with new deploys.

| Route | Storage | Risk |
|---|---|---|
| **A. Delete each image once its revision serves** | $0 | A revision keeps running without its image: `00104-zax` started from zero on 2026-12-28 although its image is gone (VERIFIED). Switching traffic back to an older revision should work too (BELIEVED). A flag change needs a new revision, which probably needs the image (BELIEVED), so it would mean a rebuild and deploy. It relies on Cloud Run's own copy. |
| B. Public image on Docker Hub | $0 | Code and models become public, and pull limits apply. BELIEVED to be supported by Cloud Run; not checked. |
| C. Shrink the image below 0.5 GB | $0 | Not realistic with the models, indexes and torch inside. |
| D. Load models from a bucket at start | Lower, not $0 | Slower cold starts, and the runtime account needs a new permission. |

**Recommendation.** Keep three images while the index test runs, because it needs new revisions from a stored image. After that, A is the only practical route to $0.

**Step for GG, optional.** In the Artifact Registry console, open the `triageiq` repository and change `keep-minimum-versions` from 15 to 9 (three images).

## Waiting, no decision needed yet

- **The vscode recording** starts after GG has chosen the index (after 1). Benchmarks stay capped at 20,000 tokens a day while it runs.
- **2027-02-20:** the ignore for CVE-2026-92786 (lightgbm) expires; see issue #411.
- **Mid-February 2027 (BELIEVED):** the k8s confirmation set reaches 500 labelled issues.
