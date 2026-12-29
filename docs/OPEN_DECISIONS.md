# Decisions waiting on GG

As of 2026-12-29, most important first. GG's instructions of that morning are recorded as D98 in `docs/DECISION_LOG_2026-10.md`. VERIFIED means checked on that date
or read from the named file. BELIEVED means inferred.

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | Serve the k8s `sig/*` classifier | Yes, before any baseline | A fair k8s component score; further 150-issue recording on gpt-oss-120b |
| 2 | Let the web page fix be pushed, then merge #425 | Yes, in that order | README and `/eval/summary` still say 3.04 days |
| 3 | vscode index v2 | Wait for the full-answer timing | The vscode recording |
| 4 | #429, repo copy of the image policy | Merge | Nothing; the live policy is already set |
| 5 | #415, torch audit in CI | Merge | Nothing; torch is unaudited until then |
| 6 | #326, monthly vscode retrain | Merge | Keeping the vscode classifier current |
| 7 | gpt-oss-20b on a Groq limit | Leave it off until the fix is tested | Nothing |
| 8 | Image storage at $0 | Decide after the index test | Nothing; about $0.70 a month |

## 1. Serve the k8s `sig/*` classifier

Production predicts `area/*` names, while the gold labels are `sig/*`, so k8s component match is 0 of 74 whatever the model does. The `sig/*` model is ready behind a
flag that is off and was tested on Cloud Run without traffic. Evidence, rollout and rollback: `docs/K8S_SIG_CLASSIFIER_ROLLOUT_2026-12.md`.

**Cost.** All 75 k8s issues have to be recorded again: about 475,000 tokens, 3 to 4 days.

**Steps for GG.**
1. Reply that the cutover may go ahead.
2. Upload the model file with the command in the rollout plan.
3. Approve the shipping PR, which changes two workflow files.

## 2. The web page fix, then #425

#425 publishes the 35.1-day estimate and marks every number as served or not. With today's web page, the Eval page would then print "+-46%", because the page
subtracts errors from two different time windows. The fix is committed locally in `triage-iq-ui`, on `fix/eval-served-resolution-wording`. A hook stops this session from
pushing to that repository.

**Steps for GG.**
1. In a session started in `triage-iq-ui`, push the branch and open a PR with the text in `D:\triageiq-data\pending_ui_pr\pr.md`. Merge it.
2. Mark #425 ready and merge it. It triggers one deploy.

## 3. vscode index v2

**Quality** (`docs/QP_VSCODE_INDEX_V2_RESULTS_2026-11.md`, 1,705 duplicate queries): it finds the original issue in the top 5 for 30.8% [28.7, 33.0] of queries, against
3.5% [2.7, 4.4] with the served index. On the 65 queries both can answer it is worse, 30 against 45.

**Cloud Run test (#400), stage A, 2026-12-29 (VERIFIED).** Retrieval is faster: median 473 ms against 595 ms, paired difference -89 ms [-144, -38], 75 issues. Memory
peaked at 60% against 40%; the limit is 85%. The timing of full answers (stage B) needs two days of Groq tokens. Nothing for GG to do yet.

## 4. #429: repo copy of the image policy

The live policy keeps three images since 2026-12-29 (D98.5). The PR makes the file and its notes match. **Step for GG.** Mark ready and merge. No deploy.

## 5. #415: audit torch in CI

A long OSV outage would block merges until a rerun. **Step for GG.** Mark ready and merge.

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
| Component exact match | not measurable, see 1 | 6 of 9 |
| Judge score of usable answers, of 15 | 12.43, against 12.71 for gpt-oss-120b on the same 7 | 12.43, no gpt-oss-120b answers to compare |

All 8 incomplete answers lack the same last two fields. One fix is pre-registered in `docs/FALLBACK_SCHEMA_ORDER_PREREG_2026-12.md` and built in #431; it has not been
tested on Groq yet.

**Correction.** An earlier version said that switching the fallback on would not make a limited request worse. As built in #422 it would: when the fallback also fails,
the visitor loses the list of similar issues that they get today. #431 fixes that too.

**Recommendation.** Leave it off until the 30 issues have been run again with the fix. Nothing for GG to do yet.

## 8. Image storage at $0

**Today.** 12.7 GB after the day's deploys and test images (VERIFIED). The daily cleanup should bring it to three images, at most 7.5 GB, about $0.70 a month (BELIEVED:
$0.10 per GB above a free 0.5 GB, from the public price). Since #402 an image is 2.5 GB instead of 1.8 GB.

| Route | Storage | Risk |
|---|---|---|
| **A. Delete each image once its revision serves** | $0 | A revision keeps running without its image: `00104-zax` started from zero on 2026-12-28 although its image is gone (VERIFIED). Switching traffic back to an older revision should work too (BELIEVED). A flag change needs a new revision, which probably needs the image (BELIEVED), so it would mean a rebuild and deploy. It relies on Cloud Run's own copy. |
| B. Public image on Docker Hub | $0 | Code and models become public, and pull limits apply. BELIEVED to be supported by Cloud Run; not checked. |
| C. Shrink the image below 0.5 GB | $0 | Not realistic with the models, indexes and torch inside. |
| D. Load models from a bucket at start | Lower, not $0 | Slower cold starts, and the runtime account needs a new permission. |

**Recommendation.** Keep three images while the index test runs. After it, remove the index that lost from the image, then choose between a small monthly cost and A.

## Waiting, no decision needed yet

- **The vscode recording** starts after GG has chosen the index (3) and has decided 1. Benchmarks stay capped at 20,000 tokens a day while it runs.
- **2027-02-20:** the ignore for CVE-2026-92786 (lightgbm) expires; see issue #411.
- **About 2027-02-20 (BELIEVED):** the k8s confirmation set reaches 500 labelled issues. It had 216 on 2026-12-29.
