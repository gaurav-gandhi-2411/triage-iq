# Serving the k8s `sig/*` classifier: evidence, rollout and rollback

2026-12-29, D98.1. Prepared only. Production still serves the `area/*` classifier. The cutover and the re-recording are GG's decisions.
VERIFIED means measured or read on this date. BELIEVED means inferred.

## Summary

Production predicts `area/*` names for kubernetes, for example `kubectl`. ADR-0067 made `sig/*` the target in October because `area/*` labels cover only 6.9% of
2023-26 issues. The `sig/*` model is ready behind a flag that is off (#428), and it was tested on Cloud Run without traffic. It costs almost nothing to run. What
it needs from GG is a file upload, a small workflow change, the cutover itself, and 3 to 4 days of Groq tokens to record the 75 k8s issues again.

## Why it was not served until now (VERIFIED from the documents)

- The model was scored on 2026-10-23. Only its predictions were saved, not the model file.
- `QP3B_DESIGN_2026-10.md` says that serving the new classifiers is GG's cutover.
- The brief of 2026-10-27 listed the cutovers for GG's decision: k8s index, resolution evidence, priority model. **It left out the k8s classifier.** So GG was never
  asked, and D92 did not include it. This was the orchestrator's omission.
- ADR-0075 noted on 2026-10-29 that the k8s gold labels are `sig/*` while the served names are not, but did not raise it as a decision.

## Does the loader reproduce the offline result? (VERIFIED)

The model was fitted again on Kaggle with the frozen October settings; nothing was tuned. Scored through the serving code, **1,384 of 1,384** 2026 test issues get
the same three names in the same order as in October. The largest probability difference is 0.00000015. The offline result therefore stands: top-3 95.4%
[94.3, 96.5], top-1 77.1% [74.9, 79.3].

File: `component_classifier_kubernetes_kubernetes_sig_v1_2026-10-20.joblib`, 21,039,857 bytes, sha256
`469a8c35ab33f34c9ad068723f10741e8486fcac7cffe50b7e300bb0e673c68f`. It is at `D:\triageiq-data\kaggle_out\sig_tfidf_k8s\k8s_sig_v1.joblib`.

## Cost of running it (VERIFIED)

| | `area/*` today | `sig/*` |
|---|---|---|
| Classifier step on Cloud Run, 40 issues, p50 / p95 | 5.0 / 9.4 ms | 6.4 / 20 ms |
| Memory on Cloud Run, highest p99 of 4 GiB | 40% | 41% |
| Memory to load the model, laptop | 23 MB | 57 MB |
| Image size | 2.51 GB | about 21 MB more |

Two `sig/*` requests took longer in this step, 39 and 117 ms.

## Candidate against production

**Without the LLM, 40 fixed issues** (2026 test issues with a `sig/*` label, seed 42, none from the 150-issue set). The right label is first for 34 and in the top 3
for 40 of 40. Similar issues, resolution estimate, interval, bucket and priority are the same on all 40. Only the component fields differ.

**Full answers, the first 5 of those issues, production against candidate.** All 10 answers were complete and passed the grounding check. The label was right on 5 of 5.
Estimate, interval, bucket and priority were the same. Similar issues differed in one way: on 3 of the 5, the LLM listed 3 of the 5 retrieved issues with the `sig/*`
prompt, against all 5 in production. Five issues are too few to say whether that is a pattern. Time per answer was 3.3 to 4.8 s, except 17.8 s for the candidate's first
request; production's first request took 4.8 s.

Raw answers: `D:\triageiq-data\sig_candidate_2026-12\`. Revisions `triageiq-api-00146-fig` (tag `sig-v1`) and `00145-vev` (tag `sig-nollm`, Groq unreachable), 0% traffic.

## What visitors and API clients would see

- **API.** `predicted_component` and `classifier_top3` carry the label as it is, for example `sig/node` instead of `kubelet`. No field changes its name or type.
  A client that matches on today's `area/*` names would break. `other` is a possible value; it was in the top 3 for none of the 1,384 test issues.
- **Web UI.** The component badge shows the full name. In "Under the hood", the label column cuts names longer than about 17 characters, such as
  `sig/cluster-lifecycle`. That view also says "temperature-calibrated", which is not true for this model, nor for today's vscode model.

## What depends on the k8s component

| Piece | Effect |
|---|---|
| Prompt | Lists the three names and scores, so **every k8s prompt changes**. It calls the scores independent probabilities; this model's scores sum to 1. The same is already true for vscode. |
| Grounding check | Compares names exactly with the top 3. Works unchanged. |
| Signals-only answer (Groq limit) | Uses the first name. Works unchanged. |
| Resolution estimate, interval, bucket | No component input. Same on 40 of 40. |
| Similar issues and resolution evidence | The search uses title and body only. Same on 40 of 40. |
| Component override rule (flag, off) | Written for the old names. Check it before that flag is ever used with this model. |
| Recorded answers | The 74 recorded k8s answers no longer match their prompts and must be recorded again. |
| Quality gate | k8s component match becomes measurable. Today it is 0 of 74 by construction. |
| README, `docs/EVALUATION.md`, `/eval/summary`, portfolio page | Describe the `area/*` model and need new text after a cutover. |

## Rollout

Only if GG decides to go ahead.

1. **GG: upload the file.**
   ```
   gcloud storage cp D:/triageiq-data/kaggle_out/sig_tfidf_k8s/k8s_sig_v1.joblib gs://triageiq-prod-260812-models/models/component_classifier_kubernetes_kubernetes_sig_v1_2026-10-20.joblib --account=gaurav.gandhi1129@gmail.com --project=triageiq-prod-260812
   ```
2. **GG: approve one shipping PR.** It changes workflow files, so it has not been written. It adds:
   - the bucket path of the file to the download list in `deploy.yml` (one place) and `eval-gate.yml` (two places), next to the vscode `family_v2` line;
   - the line `469a8c35ab33f34c9ad068723f10741e8486fcac7cffe50b7e300bb0e673c68f  data/models/component_classifier_kubernetes_kubernetes_sig_v1_2026-10-20.joblib` to `MANIFEST.sha256`;
   - a `COPY` line in `docker/Dockerfile.prod` and an entry in `scripts/publish_models.py`.

   The upload must come first, because the deploy checks every listed file. Merging changes nothing served.
3. **Candidate** from that image with `TRIAGE_K8S_CLASSIFIER=sig_v1` and no traffic. Smoke test, then the comparison above again.
4. **Promote only if** the k8s names are `sig/*`; similar issues, estimate, interval, bucket and priority match production; vscode is unchanged; no answer is degraded
   for a reason other than a Groq limit; and memory stays under 85%.
5. **Check live**, then update the public text and the UI label column.
6. **Record the 75 k8s issues again.** About 75 x 6,300 = 475,000 tokens: 3 to 4 days at 160,000 a day. The baseline comes after that, and is GG's.

**Order.** Do this before the vscode recording and before any baseline, so each half of the 150 issues is recorded only once more.

## Rollback

Send traffic back, then remove the setting so the next deploy does not bring it back:

```
gcloud run services update-traffic triageiq-api --region us-central1 --project triageiq-prod-260812 --account=gaurav.gandhi1129@gmail.com --to-revisions <revision before the cutover>=100
gcloud run services update triageiq-api --region us-central1 --project triageiq-prod-260812 --account=gaurav.gandhi1129@gmail.com --remove-env-vars TRIAGE_K8S_CLASSIFIER --no-traffic
```

The `area/*` model stays in the image. Roll back if startup fails, k8s answers show no component, or errors rise. A wrong or missing file stops the new revision from
starting, so it never gets traffic.

## The confirmation set (ADR-0069)

The k8s conformal confirmation has **not** been run. It needs at least 500 labelled issues that are at least 30 days old and newer than all training and test data.
On 2026-12-29 there are 216 (of 230 aged issues). At about 5 a day it is reached around 20 February 2027 (BELIEVED). It does not block the cutover: serving shows
the top 3 and uses no conformal set.

One point to disclose then: ADR-0069 asks for the same model file. No file was saved in October, so the confirmation would use the refitted one, which gives the same
top 3 on all 1,384 test issues.

## Recommendation

Go ahead. The model predicts the labels the project chose and current issues carry, and running it costs almost nothing. The real price is the 3 to 4 days of tokens,
and it is lowest now, before the baseline.
