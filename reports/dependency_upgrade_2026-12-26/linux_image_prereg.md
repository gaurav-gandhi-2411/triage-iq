# Linux image check for #412: pass rule, stated before any build or measurement

Written 2026-12-27, before either image was built. The rule comes from GG's instruction of the same date. Nothing below is
changed after a result is seen; any deviation is listed in the results file as a deviation.

## Images

| name | lock and source | recipe |
|---|---|---|
| `triageiq-local:old` | `main` at `e6d9276` (what production serves) | that commit's `docker/Dockerfile.prod` |
| `triageiq-local:new` | #412 at `b2cb045` | that commit's `docker/Dockerfile.prod` (identical file) |

Both contexts come from `git archive` (LF line endings) plus the same copy of `data/`, checked against `data/models/MANIFEST.sha256`.
Built locally, never pushed.

## Containers

`--memory=4g --cpus=2 --network none`, with the five production flags: `ENVIRONMENT=prod`, `TRIAGE_CLEAN_REQUEST_BODY=1`,
`TRIAGE_VSCODE_CLASSIFIER=family_v2`, `TRIAGE_K8S_INDEX=v2`, `TRIAGE_RESOLUTION_EVIDENCE=1`. The Groq key is a dummy string. With no
network, a Groq token cannot be spent.

## Sample

150 issues per repo (300 total) from `D:/triageiq-data/derived_v2/<repo>/issues.parquet`: the 20 longest bodies plus 130 drawn with
seed 42 from the rest, after removing duplicate numbers and empty titles. The list of numbers is written to a file and hashed before
either container runs. Each issue goes through the served code path (`ModelRegistry`/loader, request-body cleaning as in
`api/app.py`, `TriageAssistant._collect_signals`), with its number and `created_at` passed.

## Gates (all must hold)

1. **Retriever top-5**: the ordered list of issue numbers is identical on every one of the 300 issues.
2. **Classifier top-3**: the ordered list of labels is identical on every one of the 300 issues.
3. **Query embedding**: minimum cosine similarity, old against new, is >= 0.9999 (the mean is reported too).
4. **Peak memory**: below 85% of 4 GiB, that is below 3,481.6 MiB. Measured on the new image as the server process's `VmHWM` after all
   models and indexes are loaded. The value after the requests below is held to the same limit. The container's cgroup
   `memory.peak` (which also counts page cache) is reported, not gated.
5. **Retrieval latency**: new p50 minus old p50 is <= 100 ms, over the same 300 requests.

A run in which a stage was silently skipped is a failure, not a pass: every issue must return five neighbours or the same smaller
number in both images, a classifier label other than `unknown`, and no "failed" warning from the pipeline.

## Reported, not gated

- k8s `emb_*` resolution features: maximum absolute difference, number of issues with any difference, and whether the resolution
  point estimate and interval differ.
- Image size, build result, time to first healthy `/health`, retrieval p95, classifier confidence differences.
- Latency again with `--cpuset-cpus=0,1` instead of `--cpus=2`. With `--cpus=2` the libraries still see every host core and are throttled,
  so this second setting shows whether the comparison depends on that.

## Latency method

One worker per image, both alive at once, one request at a time across the two. For each issue both images are measured back to back and
the order alternates (old first on even positions, new first on odd ones). Ten warm-up requests per image are discarded. The time is
the pipeline's own `_t_retrieve`. Free RAM on the laptop must be at least 8 GiB before the workers start, and is recorded.

## If a gate fails

Stop and report the mismatch and the cost of a fix. No re-run with a different sample or limit.
