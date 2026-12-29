# Artifact Registry cleanup policy

`deploy.yml` pushes a new tagged image on every push to `main` (a `:<sha>` tag plus `:latest`)
with no retention step. Left unmanaged, this grows without bound — the `triageiq` repo in
`expense-tracker-498014` reached 32 images (~39 GB reported, ~13 GB measured directly from image
manifests once the count came down — the registry's cached `sizeBytes` lags actual deletions by
some unknown interval, so trust a fresh manifest-level check over that field if the numbers look
stale) after about a week of active development.

`artifact-registry-cleanup-policy.json` in this directory keeps the 9 most recent versions, which
is **three images** (one image push creates three versions), and deletes anything both older than
1 day *and* outside that window. GG lowered it from 15 versions and 14 days on 2026-12-29 (D98.5)
so that storage does not grow back. A push can therefore remove the image of an older rollback
revision a day later. Cloud Run keeps its own copy of a deployed revision's image: `00104-zax`
started from zero on 2026-12-28 after its image had been deleted. The policy does not know about Cloud Run traffic
directly — Artifact Registry cleanup policies can't express "keep whatever a live revision
references" natively — so the count-based keep rule is the safety margin instead. Before ever
lowering `keepCount`, cross-check against `gcloud run revisions list --service=<name> --format="table(name,active,ImageDigest)"`
for every project this policy is applied to, to confirm the live/candidate image digests fall
well inside the kept window.

## Applying it

```bash
gcloud artifacts repositories set-cleanup-policies triageiq \
  --project=<PROJECT_ID> \
  --location=us-central1 \
  --policy=deploy/artifact-registry-cleanup-policy.json \
  --no-dry-run
```

Applied to `expense-tracker-498014`'s `triageiq` repo (2026-08-12), alongside a one-time manual
cleanup of 22 stale images. Also applied to `triageiq-prod-260812`'s `triageiq` repo (2026-08-12,
via the `gaurav.gandhi1129@gmail.com` account) — baseline at application time was 3 images
(~1.29 GiB each, ~3967 MB repository size), well inside the 15-version keep window, so nothing
needed deleting yet. The 9-version policy was applied to `triageiq-prod-260812` on 2026-12-29 and
read back from the registry.
