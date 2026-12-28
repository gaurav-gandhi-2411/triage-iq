# Decisions waiting on GG

As of 2026-12-27, most important first. This replaces the open items in `docs/QUEUE_FOR_GG.md`, which is kept as history.
VERIFIED means checked on that date or read from the named file. BELIEVED means inferred.

| # | Decision | Recommendation | Blocks |
|---|---|---|---|
| 1 | How to merge #320 (k8s estimate of 35.1 days) | Merge it behind a flag that is off by default | Replaying the recording; correcting the k8s estimate |
| 2 | vscode v2 index and #402 | Run the agreed test, after trimming old images | The vscode recording |
| 3 | The vscode recording, 75 issues | Start it once 1 and 2 are settled | The 150-issue eval gate |
| 4 | `k8s-143136`, the last k8s issue | Count it as a model failure | Finishing the k8s half |
| 5 | Groq per-minute limit | Fall back to a second model | More than about one full answer a minute |
| 6 | #415, torch audit in CI | Merge | Nothing; torch is unaudited until then |
| 7 | #362, retrain data script | Merge | 8 |
| 8 | #326, monthly vscode retrain | Merge after a data refresh | Keeping the vscode classifier current |
| 9 | Backing up the recording | Approve a copy to D: | Nothing; 74 recorded answers have no second copy |
| 10 | Daily collection | Move it to Windows Task Scheduler | Collection when no session is open |
| 11 | #184, recording on Cloud Run | Close | Nothing |
| 12 | Dependabot #405 to #408 | Merge two, close two | Nothing |

## 1. #320: serve the k8s 35.1-day estimate

**What it blocks.** Production tells k8s users 3.0 days, the median of 2014-2016 issues. The 2023-2025 median is 35.1 days (ADR-0074). The 74
recorded k8s answers were made with #320's code: 74 of 74 replay on it and 0 of 74 on `main` (VERIFIED).

**What stops it merging today (VERIFIED).**
- Both eval-gate jobs fail. They replay the old 64-issue set, and #320 changes every k8s prompt, so the recorded answers no longer match.
- It conflicts with `main` in `README.md` and `docs/readme_numbers.json`. The orchestrator can fix that.
- D92.6 says it merges only after the recording.

**Can the gate pass with 74 of 150 recorded? No.** CI still reads the 64-issue set. If it is switched to the 150-issue set, replay stops at the first
missing answer, and 76 are missing. The gate also needs a baseline made from the finished recording, with judge scores; none of the 150 has been judged.
Even 150 of 150 needs the judge pass, the switch and a baseline that GG approves.

**Recommendation.** Put the new estimate behind a flag that is off by default, like the other production changes. The 64-issue prompts then stay the
same, so the gate should pass, and the recording should replay from `main` with the flag on (both BELIEVED; checked with zero tokens before merging).
Turning the flag on in production stays a separate decision. The alternative is to wait for the recording, the judge pass and the baseline.

**Step for GG.** Reply: "Put #320 behind a default-off flag and merge it when green." This changes the order set in D92.6.

## 2. vscode v2 index and #402

**What it blocks.** The recording depends on which vscode index is served, so the 75 vscode issues wait for this.

**Evidence** (`docs/QP_VSCODE_INDEX_V2_RESULTS_2026-11.md`, 1,705 duplicate queries from the test split):

| | served index | v2 index |
|---|---|---|
| Queries whose original is in the index | 5.6% [4.6, 6.8] | 95.8% [94.8, 96.7] |
| Original found in the top 5, all queries | 3.5% [2.7, 4.4] | 30.8% [28.7, 33.0] |
| Original found in the top 5, the 65 queries both can answer | 45 of 65 | 30 of 65 |

v2 still has to pass the agreed Cloud Run test of latency and memory (`docs/QP_VSCODE_INDEX_V2_LATENCY_PREREG_2026-11.md`). That test needs #402,
which puts both candidate indexes in the image.

**What stops #402 (VERIFIED).** It adds about 0.5 GB to each stored image. Image storage is 10.7 GB, already far above the 0.5 GB free tier, so it probably
costs about $1 a month today (BELIEVED, at $0.10 per GB). Its CI also fails, because `eval-gate.yml` does not download the two new index folders.

**Recommendation.** Run the test, but first keep three deploys' images instead of five. That frees about 3.6 GB and #402 adds about 1.5 GB, so
storage goes down. If GG prefers no change at all, close #402 and record on the served index.

**Steps for GG.**
1. In the Artifact Registry console, open the `triageiq` repository, edit the cleanup policy `keep-minimum-versions` and change 15 to 9. Three versions are
   one deploy, so the current revision and `00122-lej` stay.
2. Reply: "Add the two index folders to `eval-gate.yml` in #402." This is a workflow edit.
3. Merge #402 when it is green. It deploys, but serving does not change. The orchestrator then runs the test, which uses about 220,000 Groq tokens.

## 3. The vscode recording

**What it blocks.** The switch to the 150-issue set, its baseline, and any LLM quality number for what production serves today.

**Evidence.** None of the 75 vscode issues is recorded. At the k8s median of 6,333 tokens per issue they need about 475,000 tokens, or 3 to 4 days of the
160,000-token daily allowance.

**Recommendation.** Record on the index chosen in 2, with the estimate from 1 in place. Recording earlier risks doing it twice.

**Step for GG.** After 1 and 2, reply: "Start the vscode recording." The current instruction is not to record any vscode issue.

## 4. `k8s-143136`

**What it blocks.** The k8s half stays at 74 of 75, and the recorder will not continue past it.

**Evidence (VERIFIED, recorder logs of 2026-12-26).** Both attempts hit the 2,048-token output limit before the answer was complete. The longest of the
other 74 answers used 1,570 tokens. Production has the same limit, so a user sending this issue would probably get the signals-only answer (BELIEVED).

**Recommendation.** Count it as a model failure and report 74 of 75. Raising the limit for one issue would record something production does not do.

**Step for GG.** Reply: "Count k8s-143136 as a model failure." The recorder and the "no fallback answers" test then need a small change to accept one named failure.

## 5. Groq per-minute limit

**What it blocks.** When requests arrive close together, some get the signals-only answer: classifier, similar issues and estimate, with no written plan.

**Evidence.** Limits are Groq's published ones for `openai/gpt-oss-120b`: 8,000 tokens and 10 requests a minute, 200,000 tokens and 100 requests a day. The
Limits page of our Groq account is the authority. All keys on the account share them.

| Tokens per `/triage` request | prompt p50 / max | completion p50 / max | total p50 / max |
|---|---|---|---|
| Production logs, 7 answered requests | 4,731 / 4,910 | 1,120 / 1,242 | 5,851 / 6,152 |
| Recorded k8s issues, 74 | 5,108 / 5,312 | 1,208 / 1,570 | 6,333 / 6,618 |

- **Safe rate: 1 request a minute**, because two need more than 8,000 tokens.
- **With Groq's prompt cache: about 3 a minute.** Cached tokens are not charged, which leaves about 2,200 per request. This cannot be relied on: 4 of 7
  production answers and 27 of 74 recorded ones used the cache.
- **The daily limit is tighter:** about 31 uncached requests a day for the whole account.

| Option | Requests a minute, no cache | Quality cost |
|---|---|---|
| Smaller prompt | Still 1, unless total use falls below 4,000 tokens | High risk: without the examples, `gpt-oss-20b` broke the answer format in 3 of 8 calls (ADR-0053, ADR-0054). Discards the recording. |
| **Second model on a per-minute 429** (`gpt-oss-20b`) | About 2, and about twice the daily total (BELIEVED: each model has its own limit) | Affects only requests that would otherwise get no written plan. 19 of 20 answers were valid; a judge difference of -0.2 on 10 issues is too small a sample to tell. Its longest answer came within 10 tokens of the output limit. |
| Short wait and retry within 15 s | No change on average | None, but it already exists. It helps when Groq asks for less than 15 s; on 2026-12-27 it asked for 26 s and 18 s. |

**Recommendation.** Add the second model, behind a flag that is off by default, with the model named in the response. Leave the prompt and the retry alone.

**Step for GG.** Reply: "Build the second-model fallback behind a default-off flag." It costs nothing beyond free Groq tokens for a test.

## 6. #415: audit torch in CI

**What it blocks.** Nothing. Until it merges, CI does not check torch for known vulnerabilities, because `pip-audit` skips the `+cpu` build.

**Evidence.** Real runs are in the PR: the locked version is clean, torch 2.7.0 fails, and an unreachable OSV fails after three tries.

**Recommendation.** Merge. A long OSV outage would block merges until a rerun.

**Step for GG.** Review and merge #415 when it is green. The ignore for CVE-2025-3000 can then go too: that CVE is fixed in 2.13.0 and we use 2.15.0.

## 7. #362: the script that prepares retrain data

**What it blocks.** Refreshing the data that #326 trains on, in a repeatable way.

**Evidence.** 151 lines, CI green. It reproduces the published files byte for byte and leaves out account fields. The merge gate fails it only because its
path matches a protected pattern.

**Recommendation.** Merge.

**Step for GG.** Mark #362 ready and merge it.

## 8. #326: monthly vscode retrain

**What it blocks.** Keeping the vscode classifier current. The served model is from 2026-10-22. In the confirmation set, 62% of issues (615 of 987) are in
areas its offline predecessor does not know (`reports/qp1_vscode_confirmation_2026-12.json`).

**Evidence.** CI is green and the scripts it calls are on `main`. It never deploys: a passing model only opens a PR. The published data ends on 2026-10-22, so a
run on 2 January would train on old data. The workflow itself has never run.

**Recommendation.** Merge after 7 and a data refresh.

**Steps for GG.**
1. Reply: "Refresh the vscode-retrain-data release." It publishes public issue text again, so it needs a yes.
2. In Settings > Actions > General, allow GitHub Actions to create pull requests.
3. Mark #326 ready, merge it, and start it once by hand from the Actions tab.

## 9. Back up the recording

**Evidence (VERIFIED).** The 74 recorded answers are untracked files in one worktree. They cost about 470,000 tokens, 3 to 4 days of allowance.

**Recommendation.** Copy them to D:. Nothing is deleted.

**Step for GG.** Reply: "Copy the recording to D:."

## 10. Daily collection

**What it blocks.** The k8s confirmation needs 500 labelled issues and had 214 on 2026-12-26. Collection runs only while a Claude session is open; it stopped from
2026-10-29 to 2026-12-26. The next run catches up on missed days.

**Recommendation.** Use Windows Task Scheduler.

**Step for GG.** Run once in PowerShell. This is untested, and the laptop has to be on at that time:

```powershell
schtasks /Create /TN "TriageIQ collection" /SC DAILY /ST 13:30 /TR "powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\triageiq-data\bin\run_confirm_scrape.ps1"
```

## 11. #184: recording job on Cloud Run

**Evidence.** It needs a new storage permission and another stored image, and whether it stays free is unverified. About 75 issues remain, which the
laptop can record in 3 to 4 days.

**Recommendation.** Close it. The branch keeps the work.

**Step for GG.** Close #184.

## 12. Dependabot #405 to #408

**Evidence (VERIFIED).** All four only raise a minimum version. #405 (datasets) and #408 (tiktoken) match what is already locked and pass CI. #406 (pydantic) and
#407 (slowapi) fail, because the lock would have to change too.

**Recommendation.** Merge #405 and #408. Close #406 and #407 until the next planned lock update.

**Step for GG.** Do that, or reply: "Handle the Dependabot PRs as recommended."

## No longer waiting

- **#138 and #94** (GitHub Actions updates) merged on 2026-12-18.
- **#412, #413 and #410** merged on 2026-12-27.
- **The priority model** was closed by D92.7.

## Dates to keep

- **2027-02-20:** the ignore for CVE-2026-92786 (lightgbm) expires; see issue #411.
- **Mid-February 2027 (BELIEVED):** the k8s confirmation set reaches 500 labelled issues.
