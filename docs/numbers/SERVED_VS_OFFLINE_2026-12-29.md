# Served versus offline: every number in README.md and docs/EVALUATION.md (2026-12-29)

Served configuration: checked against the live service settings on 2026-12-30. Line numbers refer to the two files as merged in #425.
Status values: served now; served model, old data; earlier configuration (includes the previous index); previous model;
offline, not served; external limit or config (limits, definitions, parameters). "Changed" means #425 changed the line.

Checked when the table was built: every claim number that `scripts/readme_numbers_check.py` counts on either file appears in a
row for that line, and every number declared in `docs/readme_numbers.json` and `docs/numbers/evaluation.json` is in the table.
The other `docs/numbers/*.json` manifests describe other documents and are outside this table.

| number | where | what it measures | status | source report | changed |
|---|---|---|---|---|---|
| 4.8 (n=5) | README:3, README:28 | warm end-to-end client p50, seconds | earlier configuration | `reports/latency_summary.json`, `reports/latency_replay_2026-10-07.txt` | yes |
| 41 | README:28, README:142, README:154 | cold-start median, seconds | earlier configuration | `reports/latency_replay_2026-10-07.txt`, `reports/latency_summary.json` | yes |
| 50 ; 1.85 0 ; 11 | README:22 | text of the example request body | external limit or config | identifier, no source | no |
| 10 ; 30 | README:27, README:163 | rate limit per hour and per day per IP | external limit or config | `src/triage_iq/config.py` | no |
| 95 | README:34, README:55, README:56, EVAL:64, EVAL:68, EVAL:74, EVAL:76, EVAL:80 | confidence level of the intervals (definition) | external limit or config | definition (manifest constant), `docs/architecture/adr/0025-resolution-bucket-trust-and-deployment-correction.md`, `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md` | yes |
| 47 | README:40 | number of classes of the 2014-16 component classifier | served now | definition (manifest constant) | yes |
| 671 | README:40, EVAL:11 | k8s 2014-16 test rows | served model, old data | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 6.9 | README:40, EVAL:11 | share of 2023-26 k8s issues carrying an area/* label (%) | served now | `docs/architecture/adr/0067-k8s-component-taxonomy-sig.md` | yes |
| 85.99 [83.16, 88.41] ; 86.0 | README:40, README:78, EVAL:11 | k8s area/* top-3 accuracy | served model, old data | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 54.84 [51.06, 58.57] ; 54.8 | README:41, README:78, EVAL:12 | k8s area/* top-1 accuracy | served model, old data | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 1,521 | README:42, EVAL:18, EVAL:19, EVAL:20 | vscode family_v2 holdout size | served now | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 60.4 [57.9, 62.9] | README:42, README:77, EVAL:18 | vscode family_v2 strict top-3 | served now | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 11.4 [9.9, 13.0] | README:42, EVAL:18 | previous vscode classifier, strict top-3, same holdout | previous model | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 15.1 [13.3, 16.9] | README:42, EVAL:18 | most-common-three baseline, strict top-3, same holdout | offline, not served | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 1,191 | README:43, EVAL:20 | vscode holdout issues with an in-class label | served now | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 77.2 [74.6, 79.6] | README:43, EVAL:20 | vscode family_v2 in-family top-3 | served now | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 14.5 [12.5, 16.5] | README:43, EVAL:20 | previous vscode classifier, in-family top-3 | previous model | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 19.2 [17.0, 21.4] | README:43, EVAL:20 | most-common-three baseline, in-family top-3 | offline, not served | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 37.7 [35.2, 40.2] | EVAL:19 | vscode family_v2 strict top-1 | served now | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 7.3 [6.1, 8.7] | EVAL:19 | previous vscode classifier, strict top-1 | previous model | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 9.1 [7.6, 10.5] | EVAL:19 | most-common baseline, strict top-1 | offline, not served | `reports/vscode_family_v2_served_holdout_2026-10.json` | yes |
| 1,384 | README:44, EVAL:27, EVAL:28, EVAL:29 | k8s sig/* 2026 test size | offline, not served | `reports/qp1_k8s_strict_rescore_2026-10.json`, `reports/served_artifacts_offline_scoring_2026-10.json`, `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json` | yes |
| 30.9 [28.5, 33.4] | README:44, EVAL:28 | sig/* majority-class top-1 baseline | offline, not served | `reports/qp1_tfidf_lr_kubernetes__kubernetes_2026-10.json` | yes |
| 55.3 [52.6, 57.9] | README:44, EVAL:28 | sig/* most-common top-3 baseline | offline, not served | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 765 | EVAL:28 | sig/* baseline top-3 hits | offline, not served | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 2 | EVAL:27 | sig/* gold labels that are 'other' | offline, not served | `reports/qp1_k8s_strict_rescore_2026-10.json` | yes |
| 95.4 [94.3, 96.5] | README:44, EVAL:27 | sig/* model top-3 | offline, not served | `reports/qp1_k8s_strict_rescore_2026-10.json` | yes |
| 77.1 [74.9, 79.3] | README:44, EVAL:27 | sig/* model top-1 | offline, not served | `reports/qp1_k8s_strict_rescore_2026-10.json` | yes |
| 0.05 | README:45, README:46, EVAL:29, EVAL:30, EVAL:31 | conformal alpha | external limit or config | `reports/qp1_vscode_phase1_2026-10.json`, `reports/qp1_vscode_confirmation_2026-12.json` | yes |
| 0.1 ; 1 | EVAL:29, EVAL:30 | RAPS lambda and k_reg | external limit or config | `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json`, `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 95.4 | README:45, EVAL:29 | fixed top-3 sets coverage, k8s sig/* | offline, not served | `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json` | yes |
| 3.0 | EVAL:29 | fixed top-3 set size | offline, not served | `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json` | yes |
| 99.5 at 12.9 | EVAL:29 | pre-registered non-randomised APS coverage and set size | offline, not served | `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json` | yes |
| 96.3 [95.2, 97.2] ; 2.77 | README:45, EVAL:29 | k8s sig/* conformal coverage and set size (exploratory) | offline, not served | `reports/qp1_conformal_features_kubernetes__kubernetes_2026-10.json` | yes |
| 95.0 [94.3, 95.6] ; 6.8 | README:45, EVAL:30 | vscode in-family conformal coverage and set size (exploratory) | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 87.0 | README:45, EVAL:30 | vscode in-family fixed top-3 coverage | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 4,016 ; 9,598 | EVAL:30 | vscode 2026 test sizes, in-family and all labelled | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 39.7 [38.8, 40.7] ; 7.1 | EVAL:30 | vscode conformal coverage and set size, all labelled | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 41.8 [40.9, 42.8] | EVAL:30, EVAL:25 | vscode coverage bound (in-family share) | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 372 ; 987 | README:46, EVAL:31 | vscode confirmation set, in-family and all labelled | offline, not served | `reports/qp1_vscode_confirmation_2026-12.json` | yes |
| 96.0 [93.5, 97.5] ; 6.36 | README:46, EVAL:31 | vscode confirmation, in-family coverage and set size | offline, not served | `reports/qp1_vscode_confirmation_2026-12.json` | yes |
| 36.2 [33.2, 39.2] | README:46, EVAL:31 | vscode confirmation, all-labelled coverage | offline, not served | `reports/qp1_vscode_confirmation_2026-12.json` | yes |
| 95 | EVAL:31 | coverage target (%) | external limit or config | definition (manifest constant) | yes |
| 66 | README:47, EVAL:33 | k8s clean retrieval subset size | earlier configuration | `reports/track2_k8s_clean_eval.json` | yes |
| 39.39 [27.3, 51.5] ; 39.4 | README:47, README:85, EVAL:33 | k8s related R@5, previous index | earlier configuration | `reports/track2_k8s_clean_eval.json` | yes |
| 6 | README:47, EVAL:33 | labelled queries for the served k8s v2 index | served now | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 53.50 [46.5, 60.5] ; 53.5 | README:48, README:86, EVAL:36 | vscode duplicate R@5, served index, 2014-16 set | served model, old data | `reports/lever12_eval_results.json` | yes |
| 1,705 ; 95 ; 55 | README:49, EVAL:37 | vscode 2026 duplicate queries, answerable, hits | served now | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 57.9 [47.8, 67.3] | README:49, EVAL:37 | vscode duplicate R@5 among answerable, served index | served now | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 3.2 [2.5, 4.2] | README:49, README:87, EVAL:37 | vscode duplicate R@5 over all queries, served index | served now | `reports/served_artifacts_offline_scoring_2026-10.json` | yes |
| 80 | README:50 | duplicate retrieval target (%) | external limit or config | `docs/architecture/adr/0076-vscode-duplicate-retrieval-track-closed.md` | yes |
| 16.7 | README:50 | CPU seconds per query of the best offline stack | offline, not served | `docs/Q5B_XENC_RERANK_RESULTS_2026-10.md` | yes |
| 1,705 | README:50, EVAL:40 | 2026 duplicate test size | offline, not served | `reports/r9_xenc_rerank_test_2026-10.json` | yes |
| 21.5 [19.6, 23.5] | README:50, EVAL:40 | BM25 R@5 | offline, not served | `reports/q5a_vscode_dup_dense_test_2026-10.json` | yes |
| 43.3 [41.0, 45.6] | README:50, EVAL:42 | best offline R@5 | offline, not served | `reports/r9_xenc_rerank_test_2026-10.json` | yes |
| 40.4 [38.0, 42.7] | EVAL:41 | fine-tuned dense + RRF R@5 | offline, not served | `reports/r9_xenc_rerank_test_2026-10.json` | yes |
| 80 | EVAL:42 | duplicate retrieval target (%) | external limit or config | `docs/architecture/adr/0076-vscode-duplicate-retrieval-track-closed.md` | yes |
| 2.93 [1.52, 4.40] | EVAL:42 | paired gain of the cross-encoder over R8, points | offline, not served | `reports/r9_xenc_rerank_test_2026-10.json` | yes |
| 300 | EVAL:43 | rerank latency budget, ms | external limit or config | `docs/Q5B_XENC_RERANK_RESULTS_2026-10.md` | yes |
| 64.6 [62.3, 66.9] | EVAL:43 | R@50 of the best offline stack | offline, not served | `reports/r9_xenc_rerank_test_2026-10.json` | yes |
| 16,669 | EVAL:43 | rerank latency median, ms | offline, not served | `docs/Q5B_XENC_RERANK_RESULTS_2026-10.md` | yes |
| 355 | README:51, EVAL:44 | prior-PR answerable test queries | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 71.5 [66.6, 76.0] | README:51, EVAL:44 | prior-PR hybrid R@10 | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 67.3 [62.3, 72.0] | README:51, EVAL:44 | prior-PR TF-IDF R@10 | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 49.0 ; 5.4 | README:51, EVAL:44 | prior-PR popularity and random R@10 | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 65.4 [60.3, 70.1] ; 57.7 [52.6, 62.8] | EVAL:45 | prior-PR R@5, hybrid and TF-IDF | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 4.2 [-0.3, +8.8] | EVAL:46 | paired gain hybrid minus TF-IDF, points | offline, not served | `reports/qp2_prior_pr_eval_kubernetes__kubernetes_2026-10.json` | yes |
| 35.10 | README:52, README:60, README:150, EVAL:50, EVAL:51, EVAL:82 | k8s resolution point served, days | served now | `reports/eval_summary.json` | yes |
| 32.95 [31.29, 34.66] ; 26.0 | README:52, EVAL:54 | k8s bucket accuracy vs majority, 2014-16 test | served model, old data | `reports/eval_summary.json` | yes |
| 6.95 [5.55, 8.36] | README:95, EVAL:54 | k8s bucket gain over majority, points | served model, old data | `reports/eval_summary.json` | yes |
| 3.84 | README:53, README:60, README:150, EVAL:57, EVAL:82 | vscode resolution point served, days | served now | `reports/eval_summary.json`, `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 80 | README:54, README:94, EVAL:55, EVAL:60 | nominal interval coverage (%) | external limit or config | `reports/eval_summary.json` | yes |
| 77.3-84.5 | README:54, EVAL:55 | k8s interval coverage bounds, 2023-25 validation | served now | `reports/eval_summary.json` | yes |
| 885 ; 749 | EVAL:55 | k8s validation issues, eligible and closed | served now | `reports/eval_summary.json`, `reports/k8s_constant_35d_calibration.json` | yes |
| 91.32 [89.19, 93.19] | EVAL:55 | k8s closed-only interval coverage | served now | `reports/eval_summary.json` | yes |
| 82.7 [78.5, 86.2] | README:54, EVAL:60, EVAL:82 | vscode interval coverage, April 2026 window | served now | `reports/eval_summary.json`, `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 370 | EVAL:60 | vscode held-out issues | served now | `reports/eval_summary.json` | yes |
| 40 ; 60 | EVAL:60, EVAL:82 | vscode calibration / held-out split (%) | external limit or config | definition (manifest constant), `docs/architecture/adr/0059-artifact-fingerprinting-and-provenance-gate.md`, `docs/DECISION_LOG_2026-10.md` | yes |
| 93.7 | EVAL:60 | vscode median interval width, days | served now | `reports/eval_summary.json` | yes |
| 749 | EVAL:50, EVAL:51 | k8s 2023-25 closed validation issues | served now | `reports/eval_summary.json`, `reports/k8s_constant_35d_calibration.json` | yes |
| 69.84 [64.68, 74.82] | EVAL:50 | served 35.10 d point, mean absolute error, days | served now | `reports/eval_summary.json` | yes |
| 75.76 | EVAL:50 | previous 3.04 d point, mean AE on the same validation issues | earlier configuration | `docs/DECISION_LOG_2026-10.md` | yes |
| 34.63 [34.30, 34.89] | README:150, EVAL:51 | served 35.10 d point, median absolute error, days | served now | `reports/k8s_constant_35d_calibration.json` | yes |
| 3.04 | README:150, EVAL:50, EVAL:51, EVAL:52, EVAL:53, EVAL:76, EVAL:82 | previous k8s resolution point, days | earlier configuration | `reports/eval_summary.json`, `docs/DECISION_LOG_2026-10.md` | yes |
| 31.48 | README:150, EVAL:51 | previous 3.04 d point, median AE on 2023-25 validation | earlier configuration | `docs/DECISION_LOG_2026-10.md` | yes |
| 3.15 [-8.50, +5.14] | EVAL:51 | paired median AE difference, days | offline, not served | `docs/DECISION_LOG_2026-10.md` | yes |
| 2,992 | EVAL:52 | k8s 2014-16 test rows | served model, old data | `reports/eval_summary.json` | yes |
| 3.52 | README:150, EVAL:52, EVAL:76 | previous 3.04 d point, median AE on 2014-16 test | earlier configuration | `reports/eval_summary.json`, `docs/DECISION_LOG_2026-10.md` | yes |
| 7.28 | README:150, EVAL:52, EVAL:76 | learned k8s model median AE, 2014-16 test | offline, not served | `reports/eval_summary.json`, `docs/DECISION_LOG_2026-10.md` | yes |
| 102.09 [93.89, 110.63] | README:150, EVAL:53 | learned k8s model mean AE | offline, not served | `reports/eval_summary.json` | yes |
| 104.23 | README:150, EVAL:53 | previous 3.04 d point, mean AE, 2014-16 test | earlier configuration | `reports/eval_summary.json` | yes |
| 2.06 [1.84, 2.45] | README:150, EVAL:53 | learned model gain over the previous point (% and days CI) | offline, not served | `reports/served_k8s_metrics.json`, `reports/eval_summary.json` | yes |
| 3.53 | README:150, EVAL:57 | vscode served median, mean AE, April 2026 window | served now | `reports/eval_summary.json` | yes |
| 616 ; 3.79 | EVAL:57 | vscode window size and served median AE | served now | `reports/eval_summary.json` | yes |
| 5.45 | README:150, EVAL:58 | vscode learned model mean AE | offline, not served | `reports/eval_summary.json` | yes |
| 5.80 ; 1.91 [1.72, 2.09] | EVAL:58 | vscode learned model median AE and loss vs naive | offline, not served | `reports/eval_summary.json` | yes |
| 91.4 ; 0.0 | EVAL:59 | vscode bucket output equals the naive prior | served now | `reports/eval_summary.json` | yes |
| 15 | README:55, EVAL:62, EVAL:63, EVAL:64 | judge scale maximum | external limit or config | definition (manifest constant) | yes |
| 64 | README:55, README:56, README:64, EVAL:64, EVAL:68, EVAL:69, EVAL:76, EVAL:78, EVAL:80 | 64-issue gold set size | earlier configuration | `reports/eval_baseline.json`, `reports/component_match_agreement_2026-10-16.json`, `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md`, `docs/DECISION_LOG_2026-10.md` | yes |
| 12.09 (80.6%) [11.64, 12.52] | README:55, EVAL:64 | judge mean, overall | earlier configuration | `reports/eval_baseline.json`, `reports/judge_mean_ci.json` | yes |
| 12.73 (84.8%) | EVAL:62 | judge mean, vscode | earlier configuration | `reports/eval_baseline.json` | yes |
| 11.96 (79.7%) | EVAL:63 | judge mean, k8s | earlier configuration | `reports/eval_baseline.json` | yes |
| 11 | README:64, README:152, EVAL:62, EVAL:65, EVAL:66, EVAL:67, EVAL:76 | vscode gold issues | earlier configuration | `reports/eval_baseline.json`, `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md` | yes |
| 53 | README:64, EVAL:63, EVAL:65, EVAL:66, EVAL:67, EVAL:76 | k8s gold issues | earlier configuration | `reports/eval_baseline.json`, `docs/architecture/adr/0061-baseline-2026-09-23-k8s-grounding-1-of-53.md` | yes |
| 68.8 [56.6, 78.8] ; 44 | README:56, README:64, EVAL:68, EVAL:69, EVAL:80 | component accuracy, exact matches of 64 | earlier configuration | `reports/component_match_agreement_2026-10-16.json` | yes |
| 20 | README:64, EVAL:65, EVAL:68, EVAL:69, EVAL:78, EVAL:80 | wrong-component plans | earlier configuration | `reports/component_match_agreement_2026-10-16.json`, `docs/DECISION_LOG_2026-10.md` | yes |
| 4 ; 0.0 ; 0 ; 7.55 | EVAL:65 | floor-fail counts and rates by repo | earlier configuration | `reports/eval_baseline.json`, `reports/component_match_agreement_2026-10-16.json` | yes |
| 0.0 ; 0 | EVAL:66 | ungrounded plans | earlier configuration | `reports/eval_baseline.json` | yes |
| 1 | EVAL:66, EVAL:76 | k8s grounding ratchet | external limit or config | `eval/test_invariants.py`, `docs/architecture/adr/0061-baseline-2026-09-23-k8s-grounding-1-of-53.md` | yes |
| 9.1 ; 1 ; 7.5 ; 4 | EVAL:67 | LLM override of classifier top-1 | earlier configuration | `reports/eval_baseline.json` | yes |
| 0 ; 1 ; 2 | EVAL:69 | judge rubric score levels | external limit or config | definition (manifest constant) | yes |
| 5 ; 49 ; 44 ; 11 ; 4 ; 1.70 ; 1.38 | EVAL:69 | judge component_match counts and means | earlier configuration | `reports/component_match_agreement_2026-10-16.json` | yes |
| 44 ; 5 ; 11 ; 4 ; 59 (92.2%) ; 1.70 ; 1.38 | EVAL:80 | judge component_match agreement with exact match | earlier configuration | `reports/component_match_agreement_2026-10-16.json` | no |
| 15 ; 0 ; 1 ; 2 | EVAL:80 | wrong plans and judge score levels (15 = wrong plans not scored 2) | earlier configuration | definition (manifest constant) | no |
| 3 | EVAL:70 | dimension maximum | external limit or config | `src/triage_iq/evaluation/triage_eval.py` | yes |
| 1.67 ; 1.58 ; 1.68 ; 1.57 ; 1.64 ; 5 ; 11 ; 0.21 | EVAL:70 | resolution-reasonableness judge dimension, before and after | earlier configuration | `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 2000 ; 42 | EVAL:74 | bootstrap resamples and seed | external limit or config | `docs/architecture/adr/0025-resolution-bucket-trust-and-deployment-correction.md` | no |
| 2000 ; 42 | README:64 | bootstrap resamples and seed | external limit or config | `reports/lever12_eval_results.json` | yes |
| 150 | README:64 | size of the unfinished re-recording set | external limit or config | `docs/architecture/adr/0075-ci-eval-set-150.md` | yes |
| 150 | EVAL:76 | size of the unfinished re-recording set | external limit or config | `docs/architecture/adr/0075-ci-eval-set-150.md` | yes |
| 0.45 ; 0.22 | EVAL:76 | regression-gate bands of the 64-set | external limit or config | `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md` | yes |
| 0 ; 1 [0.3, 9.9] ; 0.0 [6.8] ; 53 | EVAL:76 | grounding ratchet Wilson intervals | earlier configuration | `docs/architecture/adr/0061-baseline-2026-09-23-k8s-grounding-1-of-53.md` | yes |
| 10.26 ; 8.64 ; 15 ; 18.9 ; 63.6 ; 0 ; 53 | EVAL:76 | retired 8B judge rows | previous model | `docs/architecture/adr/0061-baseline-2026-09-23-k8s-grounding-1-of-53.md`, `docs/DECISION_LOG_2026-10.md`, `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md`, `docs/architecture/adr/0058-gate-proof-and-ratchet-sizing.md`, `docs/architecture/adr/0037-classifier-confidence-framing-judge-regression.md` | yes |
| 0.156 [-0.51, +0.20] ; 95 | EVAL:76 | judge mean change of the classifier retrain | earlier configuration | `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md` | yes |
| 12.03 ; 12.09 ; 12.27 ; 12.73 ; 11.98 ; 11.96 ; 0.45 | EVAL:76 | before and after the 2026-10-11 re-record | earlier configuration | `docs/DECISION_LOG_2026-10.md`, `docs/architecture/adr/0052-no-valid-grounding-baseline-exists.md` | yes |
| 1.67 ; 1.58 | EVAL:76 | resolution-reasonableness dimension before and after | earlier configuration | `docs/architecture/adr/0004-classifier-calibration.md`, `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 20 ; 64 ; 5 | EVAL:78 | grounding note counts | earlier configuration | `docs/DECISION_LOG_2026-10.md` | no |
| 43.07 [39.37, 46.85] ; 17.73 | README:58, EVAL:17 | k8s majority baseline top-3 and top-1, 2014-16 | served model, old data | `reports/classifier_majority_baseline.json` | yes |
| 28.84 [24.73, 33.33] ; 13.71 | EVAL:17 | vscode majority baseline, previous classifier rows | previous model | `reports/classifier_majority_baseline.json` | yes |
| 47 ; 423 | EVAL:9 | previous vscode classifier classes and test rows | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 85.82 [82.17, 88.82] | EVAL:9 | previous vscode top-3 | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 69.98 [65.44, 74.15] | EVAL:10 | previous vscode top-1 | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 0.5165 | EVAL:13 | previous vscode macro F1 | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 0.4266 | EVAL:13 | k8s macro F1 | served model, old data | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 28 ; 35 | EVAL:14 | class counts of the classifiers before the retrain | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 68.09 [63.50, 72.35] ; 83.61 [80.62, 86.22] | EVAL:14 | pre-retrain classifiers on the same test rows | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 17.73 [13.06, 22.40] ; 15.37 [10.35, 20.38] ; 17.97 | EVAL:15 | previous vscode retrain vs pre-retrain | previous model | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 2.38 [-0.56, +5.33] ; 2.68 [-6.68, +1.32] ; 47 ; 35 | EVAL:16 | k8s retrain vs pre-retrain, paired | served model, old data | `reports/classifier_old_vs_new_paired_2026-09-23.json` | yes |
| 9,598 ; 36.4 [35.5, 37.4] | EVAL:21 | vscode Phase 1 recipe strict top-3 | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 27.5 [26.7, 28.5] | EVAL:22 | vscode Phase 1 recipe strict top-1 | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 58.8 [57.9, 59.8] | EVAL:23 | vscode Phase 1 recipe lenient top-3 | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 4,016 ; 87.0 [85.9, 88.0] | EVAL:24 | vscode Phase 1 recipe in-family top-3 | offline, not served | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 4.4 [4.0, 4.8] ; 7.6 [7.1, 8.1] | EVAL:26 | previous vscode classifier vs naive, 2026 test | previous model | `reports/qp1_vscode_phase1_2026-10.json` | yes |
| 5 | README:75, README:83, README:92, README:101, EVAL:32, EVAL:47, EVAL:56, README:127, README:3, README:28 | latency sample size | earlier configuration | `reports/latency_summary.json`, `reports/latency_replay_2026-10-12.txt` | yes |
| 6 | README:75 | classifier p50, ms | earlier configuration | `reports/latency_replay_2026-10-07.txt` | no |
| 1.1 | README:83 | retrieval p50, s | earlier configuration | `reports/latency_replay_2026-10-07.txt` | no |
| 53 | README:92 | resolution p50, ms | earlier configuration | `reports/latency_replay_2026-10-07.txt` | no |
| 3.1 | README:101 | LLM p50, s | earlier configuration | `reports/latency_replay_2026-10-07.txt` | no |
| 56 | README:117, EVAL:34 | share of the unfiltered k8s retrieval population that is invalid (%) | earlier configuration | `reports/track2_k8s_clean_eval.json` | yes |
| 24.67 [18.0, 31.3] | README:117, EVAL:34 | k8s related R@5 unfiltered, previous index | earlier configuration | `reports/track2_k8s_clean_eval.json`, `reports/lever12_eval_results.json` | yes |
| 150 | EVAL:34 | unfiltered k8s queries | earlier configuration | `reports/lever12_eval_results.json` | yes |
| 9.3 ; 23.3 | EVAL:35 | k8s R@1 and R@10, previous index | earlier configuration | `reports/d1_clean_eval_baseline.json` | yes |
| 27.0 ; 59.5 | EVAL:38 | vscode duplicate R@1 and R@10, before the query instruction | earlier configuration | `reports/d1_clean_eval_baseline.json` | yes |
| 19 ; 57.89 [36.8, 78.9] | EVAL:39 | vscode related R@5, served index, 2014-16 set | served model, old data | `reports/lever12_eval_results.json` | yes |
| 7.0 | EVAL:32 | classifier p50, ms (2026-10-11) | earlier configuration | `reports/latency_replay_2026-10-12.txt` | yes |
| 1,622 | EVAL:47 | retrieval p50, ms (2026-10-11) | earlier configuration | `reports/latency_replay_2026-10-12.txt` | yes |
| 3 ; 93.9 | EVAL:56 | quantile models and resolution p50, ms | earlier configuration | `reports/latency_replay_2026-10-12.txt`, definition (manifest constant) | yes |
| 75 | README:127 | seconds between latency calls | external limit or config | `reports/latency_replay_2026-10-12.txt` | yes |
| 5,977 ; 4,834 ; 6,976 | README:131 | client p50 before and after, and max, ms | earlier configuration | `reports/latency_summary.json` | no |
| 4,772 ; 4,232 | README:132 | server total, ms | earlier configuration | `reports/latency_summary.json` | no |
| 8.6 ; 6.2 | README:133 | classifier stage, ms | earlier configuration | `reports/latency_summary.json` | no |
| 1,008 ; 1,108 | README:134 | retrieval stage, ms | earlier configuration | `reports/latency_summary.json` | no |
| 586 ; 52.6 | README:135 | resolution stage, ms | earlier configuration | `reports/latency_summary.json` | no |
| 2,842 ; 3,060 | README:136 | LLM stage, ms | earlier configuration | `reports/latency_summary.json` | no |
| 8,000 | README:138 | Groq free-tier tokens per minute | external limit or config | `reports/latency_replay_2026-10-12.txt` | yes |
| 6,000 | README:138 | tokens per triage | earlier configuration | `reports/latency_replay_2026-10-12.txt` | yes |
| 15 | README:138 | LLM time budget, s | external limit or config | `src/triage_iq/api/loader.py` | yes |
| 1.5 ; 1.8 ; 51 ; 133 | README:138 | degraded response time and pre-budget waits, s | earlier configuration | `reports/latency_summary.json` | yes |
| 8 ; 2 ; 3 ; 32 ; 6.2 ; 16.2 ; 11 ; 1 ; 1.2 ; 25 ; 14.9 | README:140 | one concurrency run of 2026-10-16 | earlier configuration | `reports/latency_summary.json` | no |
| 303 ; 21 ; 73 | README:142 | cold-start sample size and range, s | earlier configuration | `reports/latency_summary.json` | yes |
| 7 | README:151 | vscode resolution test window, days | served now | `docs/architecture/adr/0041-resolution-stale-split-recency-weighting.md` | yes |
| 64 | README:152 | 64-issue gold set size | earlier configuration | `reports/eval_baseline.json` | yes |
| 1 ; 512 | README:170 | title length limits | external limit or config | `src/triage_iq/api/schemas.py` | no |
| 32,000 ; 800 | README:171 | body length limits | external limit or config | `src/triage_iq/prompts/triage_prompt.py`, `src/triage_iq/api/schemas.py` | no |
| 60 | README:211 | CI coverage gate (%) | external limit or config | pyproject.toml | no |
| 13,315 ; 40.9 | EVAL:48 | served vscode index vectors and size, MB | served now | `reports/served_index_facts.json` | yes |
| 8 ; 7 | EVAL:49 | identifiers inside an HTML comment, not rendered | external limit or config | `docs/architecture/adr/0040-retrieval-truncation-and-query-instruction.md`, `docs/architecture/adr/0009-resolution-predictor-diagnosis.md` | no |
| 2 ; 20 ; 598 ; 113 ; 95.9 | EVAL:82 | learned k8s model gain over the previous point and its tail share | offline, not served | `docs/DECISION_LOG_2026-10.md`, `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 7 | EVAL:82 | vscode test window, days | served now | `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 0.049 | EVAL:82 | vscode test-window median resolution, days | served now | `docs/architecture/adr/0064-train-median-point-estimate.md` | yes |
| 0.71 ; 54.2 ; 74.6 ; 80.81 ; 76.2 | EVAL:82 | values of the served state before ADR-0064 | earlier configuration | `docs/DECISION_LOG_2026-10.md`, `docs/architecture/adr/0062-k8s-resolution-embeddings-at-serving.md` | yes |
| 47 ; 6,710 ; 5,368 ; 671 | EVAL:98 | served k8s classifier classes and training split | served now | `docs/architecture/adr/0056-eval-gold-taxonomy-broader-than-classifier-label-space.md`, `docs/architecture/adr/0049-d3-k8s-regression-mechanism-disentanglement.md` | yes |
| 4,226 ; 3,380 ; 423 | EVAL:98 | previous vscode classifier training split | previous model | `docs/architecture/adr/0056-eval-gold-taxonomy-broader-than-classifier-label-space.md` | yes |
| 4,923 ; 23,928 | EVAL:99 | training rows of the served resolution predictors | served now | `reports/resolution_feature_counts.json` | yes |
| 13,315 ; 7,733 | EVAL:100 | vectors in the served indexes | served now | `reports/served_index_facts.json`, `docs/architecture/adr/0075-ci-eval-set-150.md` | no |
| 29,994 | EVAL:100, EVAL:102 | previous k8s index size | earlier configuration | `reports/served_index_facts.json` | yes |
| 11 ; 4,226 | EVAL:102 | thousands of labelled issues; previous vscode share | previous model | `docs/architecture/adr/0056-eval-gold-taxonomy-broader-than-classifier-label-space.md` | yes |
| 6,710 | EVAL:102 | served k8s classifier labelled issues | served now | `docs/architecture/adr/0056-eval-gold-taxonomy-broader-than-classifier-label-space.md` | yes |
| 47 | README:76 | number of classes of the served k8s classifier | served now | `reports/classifier_old_vs_new_paired_2026-09-23.json` | no |

## reports/eval_summary.json (public at `GET /eval/summary`), one row per block and repo

| block | repo | what it holds | status | source report |
|---|---|---|---|---|
| `leakage.removal_reason`, `prior_metrics_invalidated` | both | leakage correlation and fill rates; retracted improvement figures | earlier configuration (retracted) | ADR-0009 |
| `leakage.honest_metrics.k8s` | kubernetes | 2026-05-30 retrain: MAE, naive MAE, raw interval coverage | earlier configuration | `reports/w6_resolution_diagnosis.json` |
| `leakage.honest_metrics.vscode` | vscode | 2026-05-30 retrain: MAE, naive MAE, raw coverage, bucket delta | earlier configuration | `reports/w6_resolution_diagnosis.json` |
| `leakage.deployment` | vscode | deployment-correction dates and one before/after example | earlier configuration | ADR-0009 |
| `calibration.repos.kubernetes_kubernetes` | kubernetes | temperature, test and eval-set ECE of the served classifier | served model, old data | `reports/multilabel_classifier_final_training.json`, `eval/test_invariants.py` |
| `calibration.repos.microsoft_vscode` | vscode | the same for the classifier replaced on 2026-10-29 | previous model | `reports/multilabel_classifier_final_training.json`, `eval/test_invariants.py` |
| `calibration.previous_classifier` | both | the retired 28/35-class classifier | previous model | ADR-0004 |
| `judge.per_repo`, `judge.overall` | vscode | committed CI judge baseline of 2026-10-11 | earlier configuration | `reports/eval_baseline.json` |
| `judge.per_repo`, `judge.overall` | kubernetes | committed CI judge baseline of 2026-10-11 | earlier configuration | `reports/eval_baseline.json` |
| `reranker` | pooled | rejected cross-encoder test | offline, not served | `reports/phase2_robustness.json` |
| `conformal.by_repo` | kubernetes | model Q10/Q90 + CQR v2 coverage and widths | previous model | `reports/cqr_conformal_adjustments_v2.snapshot.json` |
| `conformal.by_repo` | vscode | served interval coverage and widths, April 2026 window | served now | `reports/vscode_naive_serving_eval.json`, `reports/cqr_conformal_adjustments_v2.snapshot.json` |
| `conformal.by_repo.*.stored_calibration_pre_recentring` | vscode | coverage before the interval was re-centred | earlier configuration | `reports/cqr_conformal_adjustments_v2.snapshot.json` |
| `resolution_served`: `served_point_days`, `served` | kubernetes | 35.10 d point scored on 2023-2025 validation | served now | `reports/k8s_constant_35d_calibration.json` |
| `resolution_served`: `n_test`, `previous_served` | kubernetes | previous 3.04 d point on the 2014-2016 test | earlier configuration | `reports/served_k8s_metrics.json` |
| `resolution_served`: `learned_model_not_served` | kubernetes | learned model on the 2014-2016 test | offline, not served | `reports/served_k8s_metrics.json`, `reports/k8s_gain_tail.json` |
| `resolution_served`: `bucket` | kubernetes | bucket classifier on the 2014-2016 test | served model, old data | `reports/served_k8s_metrics.json` |
| `resolution_served`: `interval` (`lower_days`, `upper_days`, `coverage_validation_*`) | kubernetes | served fixed interval | served now | `reports/k8s_constant_35d_calibration.json` |
| `resolution_served`: `interval` (`coverage_raw_full_test`, `coverage_cqr_v2_heldout*`, `n_heldout`) | kubernetes | previous interval | previous model | `reports/served_k8s_metrics.json` |
| `resolution_served`: `served`, `bucket`, `interval` | vscode | served median, bucket prior, interval (April 2026 window) | served now | `reports/vscode_naive_serving_eval.json`, `reports/d7_resolution_before_after.json` |
| `resolution_served`: `learned_model_not_served` | vscode | learned model, April 2026 window | offline, not served | `reports/vscode_naive_serving_eval.json`, `reports/d7_resolution_before_after.json` |
