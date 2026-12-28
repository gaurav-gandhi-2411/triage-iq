# Linux image and recording checks for #412: results (2026-12-27)

The pass rule is in `linux_image_prereg.md`, committed before any build. Numbers come from `linux_image_results.json`,
`linux_image_per_issue.jsonl` and `recording_check.json`; the scripts are in `linux_scripts/`. Old = `main` at `e6d9276`; new = #412 at
`b2cb045`. Zero Groq tokens: the containers had no network and a dummy key, and the recording checks ran with a dummy key and network
connections blocked or never opened. An independent verifier recomputed the gates from the raw data.

## Gates

| Gate | Limit | Result | |
|---|---|---|---|
| Retriever top-5 identical | 300 of 300 | 300 of 300 | pass |
| Classifier top-3 identical | 300 of 300 | 300 of 300 | pass |
| Minimum cosine similarity | >= 0.9999 | 1.0 (mean 1.0; all 300 embeddings bit-identical) | pass |
| Peak server memory after load, new | < 3,481.6 MiB | 1,015 MiB (old 977) | pass |
| Peak server memory after 20 requests, new | < 3,481.6 MiB | 2,643 MiB, the higher of two runs (2,289 and 2,643; old 2,570 and 2,705) | pass |
| Retrieval p50, new minus old | <= 100 ms | -6.5 ms (2,179 against 2,186) | pass |
| No silently skipped stage | 0 | 0 | pass |

A planted neighbour swap, label change and embedding change were each detected (`planted_errors`).

## Reported, not gated

- k8s `emb_*` features, resolution estimates and intervals, retrieval scores, classifier confidences: difference 0.0 on every issue.
- Both images built. New: exit 0 in 556 s. Old: the image exists and its log reaches the end, but its exit code was not saved. `pip check`
  is clean in both.
- Compressed image size: new 1,802,483,037 bytes, old 1,799,183,876, current production 1,799,122,653 (`imageSizeBytes` of
  `sha256:e34565f6cc57...` in Artifact Registry, read 2026-12-27).
- Container memory including file cache peaked at 3,435 MiB on the new image and 3,296 MiB on the old one. No out-of-memory events.
- Retrieval p95 with `--cpus=2`: new 10,762 ms, old 10,510 ms. The libraries start 8 threads and are throttled to 2 CPUs on a busy laptop.
  Per repo the p50 difference was -309 ms (vscode) and +389 ms (k8s).
- With `--cpuset-cpus=0,1`: p50 new 744 ms, old 739 ms; p95 new 1,520 ms, old 1,544 ms; per-repo p50 differences -9.6 and +2.1 ms. The
  per-repo gap above did not repeat. Outputs were identical again.
- **Startup is slower.** In the four server runs the new image took 37 and 50 s, the old one 19 and 21 s, but the new one ran first. An added
  alternating test (six pairs, not pre-registered) gives medians of 14.7 s new and 11.8 s old; the new image was slower in five of six pairs.

None of these times represent Cloud Run. They compare two images on one laptop.

## Deviations from the stated method

1. The first interleaved run was killed at about 240 of 300 issues when the laptop ran low on memory. Its replies were held in memory and
   lost, and no comparison had been computed. The whole run was repeated from the first issue with the same sample, order and limits.
2. The repeat was split into parts saved to disk (six for `--cpus=2`, two for `--cpuset-cpus`). Each part reloads both workers and discards its
   own ten warm-up requests per image.
3. Docker's file cache was cleared twice between runs to get back above the 8 GiB free-RAM limit.
4. The startup test was added after the slower first starts were seen.
5. The after-requests memory figure is from a server given 20 requests, up to 8 at once, not the 300. With no network the synthesis stage
   returned its fallback plan. The 300 issues went to separate worker processes, which peaked at 1,973 MiB (new) and 1,926 MiB (old).

## Recording set (150 issues)

Run on copies; the original files' hashes are unchanged.

| | #412's code | code of #320, which made the recording |
|---|---|---|
| Requests that differ between the old and new lock | 0 of 150 | 0 of 150 |
| Recorded k8s entries valid, old lock | 0 of 74 | 74 of 74 |
| Recorded k8s entries valid, new lock | 0 of 74 | 74 of 74 |
| Prompt template hash | `5f845ce8697e3e7f`, as recorded | the same |
| Preflight and leakage check | clean, same under both locks | clean, same under both locks |

The library upgrade changes no prompt and invalidates no entry. The recording was made with the code of draft PR #320, which serves a 35.1-day
k8s point estimate; `main` serves 3.0 days, so all 75 k8s requests differ from the recorded ones under either lock. **The recording can only
be replayed from `main` once #320 is merged.** Replay on the merged tree was not tested; #320 also changes the k8s interval. The 75th
entry, `k8s-143136`, has no plan and is not validated.

## What was not checked

Bodies over 20,000 characters (the source data is cut there), Cloud Run itself, amd64 hosts other than this laptop's, GPU, and offline
training scripts under the new versions.
