"""Model artifacts for CI, served from a PRIVATE Hugging Face dataset repo.

Why private (2026-12-31): the files hold scraped public issue text, and a content scan found
credential-shaped strings and email addresses in the training parquets and meta.pkl files. They
were briefly public as GitHub release assets (release models-484582d02891, now a draft).
Why not GCS: CI egress from the models bucket was the project's main cloud cost (about 650 GiB in
Dec 2026, docs/COST_GUARDRAILS.md). A free Hugging Face account includes 100GB of private storage
(huggingface.co/docs/hub/storage-limits, read 2026-12-31); this set is about 940 MB.

Access needs HF_TOKEN (read access to HF_REPO). There is deliberately no fallback to any public
source or to Cloud Storage: without a token, fetch stops before making any request.

The revision is a tag derived from MANIFEST.sha256, so a manifest change needs a new upload, and
an old commit always fetches the files its own manifest pins. Every file is sha256-checked after
download, so a moved tag cannot change what CI loads.

    publish  verify local copies against the manifest, upload them to HF_REPO (which must be
             private) and tag that commit with the manifest tag
    fetch    make every manifest file present and hash-verified under data/, downloading from
             HF_REPO only what is missing or wrong in the asset dir (the CI cache)
    verify   hash-check the files under data/ against the manifest; never downloads

Asset names flatten the path: data/models/x/index.faiss -> models__x__index.faiss.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "models" / "MANIFEST.sha256"
HF_REPO = "gauravgandhi2411/triageiq-ci-models"  # private dataset repo
HF_BASE = "https://huggingface.co/datasets"
ASSET_DIR = ROOT / ".model-assets"
# Hugging Face's recommended per-file ceiling (hard limit 500GB); far above this set's 321 MiB.
MAX_ASSET_BYTES = 200 * 1000**3
NO_TOKEN = (
    "HF_TOKEN is not set. The model files live in the PRIVATE Hugging Face dataset {repo}. Set a "
    "read-only token as the repository Actions secret HF_TOKEN, and as a Dependabot secret too "
    "(Dependabot runs get no Actions secrets). Fork pull requests get no secrets and cannot "
    "fetch. There is no public or Cloud Storage fallback."
)


def read_manifest(path: Path | None = None) -> list[tuple[str, str]]:
    """(sha256, repo-relative path) pairs. CRLF-tolerant: Windows checkouts convert the file."""
    entries = []
    for raw in (path or MANIFEST).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        if len(digest) != 64 or not rel.startswith("data/") or ".." in Path(rel).parts:
            raise ValueError(f"bad manifest line: {raw!r}")
        entries.append((digest, rel))
    if not entries:
        raise ValueError("manifest is empty")
    return entries


def release_tag(path: Path | None = None) -> str:
    """models-<12 hex>, hashed over LF-normalised text so Windows and Linux agree."""
    text = (path or MANIFEST).read_text(encoding="utf-8").replace("\r\n", "\n")
    return "models-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def asset_name(rel: str) -> str:
    return rel.removeprefix("data/").replace("/", "__")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hf_token() -> str:
    """HF_TOKEN from the environment, or SystemExit with setup instructions. Never printed."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        sys.exit(NO_TOKEN.format(repo=HF_REPO))
    return token


def _download(url: str, dest: Path, token: str, attempts: int = 3) -> None:
    """GET url with the token. The Authorization header is not sent again on redirects: Hugging
    Face redirects file downloads to a signed CDN URL that needs no token. 401/403/404 are not
    retried, because a missing grant or an unpublished tag does not fix itself."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(attempts):
        req = urllib.request.Request(url)  # noqa: S310 -- fixed https base, see fetch()
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:  # noqa: S310
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if e.code in (401, 403, 404):
                sys.exit(
                    f"HTTP {e.code} for {url.rsplit('/', 1)[1]} from {HF_REPO}: check that "
                    "HF_TOKEN can read the repo and that this manifest's tag was published."
                )
            if i == attempts - 1:
                raise
            print(f"  retry {i + 1} after HTTP {e.code}")
        except OSError as e:
            tmp.unlink(missing_ok=True)
            if i == attempts - 1:
                raise
            print(f"  retry {i + 1} after {type(e).__name__}")
        time.sleep(5 * (i + 1))


def fetch(asset_dir: Path, offline: bool, base_url: str | None = None) -> int:
    """Return the number of files downloaded. Raises SystemExit on any unverifiable file, and
    before any request when a download is needed but HF_TOKEN is not set."""
    tag = release_tag()
    base = base_url or f"{HF_BASE}/{HF_REPO}/resolve/{tag}"
    asset_dir.mkdir(parents=True, exist_ok=True)
    entries = read_manifest()
    missing = {
        rel
        for digest, rel in entries
        if not (
            (asset_dir / asset_name(rel)).is_file()
            and sha256(asset_dir / asset_name(rel)) == digest
        )
    }
    if missing and offline:
        sys.exit(f"MISSING in cache (offline, will not download): {sorted(missing)[0]}")
    token = hf_token() if missing else ""
    downloaded = 0
    for digest, rel in entries:
        cached = asset_dir / asset_name(rel)
        if rel in missing:
            print(f"  download {asset_name(rel)}")
            _download(f"{base}/{asset_name(rel)}", cached, token)
            downloaded += 1
            if sha256(cached) != digest:
                cached.unlink()
                sys.exit(f"HASH MISMATCH after download: {rel} ({HF_REPO}@{tag})")
        target = ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
    print(f"fetch: {len(entries)} files in place, {downloaded} downloaded ({tag})")
    return downloaded


def verify() -> None:
    bad = []
    for digest, rel in read_manifest():
        p = ROOT / rel
        if not p.is_file():
            bad.append(f"missing  {rel}")
        elif sha256(p) != digest:
            bad.append(f"mismatch {rel}")
    if bad:
        sys.exit("DRIFT: " + "; ".join(bad))
    print(f"verify: all {len(read_manifest())} files match MANIFEST.sha256")


def publish(sources: list[Path], dry_run: bool) -> None:
    """Find each manifest file among the sources (dirs searched by path under data/, by parent
    dir + name, by name; or a file given directly), accept a candidate only if its sha256 equals
    the manifest's, stage it under its asset name, upload them to HF_REPO in one commit and tag
    that commit with the manifest tag. Refuses if HF_REPO is not private."""
    entries = read_manifest()
    tag = release_tag()
    with tempfile.TemporaryDirectory() as tmp:
        staged = []
        for digest, rel in entries:
            match = None
            for src in sources:
                rp = Path(rel)
                cands = (
                    src / rel,
                    src / rel.removeprefix("data/"),
                    src / rp.parent.name / rp.name,
                    src / rp.name,
                    src,
                )
                for cand in cands:
                    if cand.is_file() and sha256(cand) == digest:
                        match = cand
                        break
                if match:
                    break
            if match is None:
                sys.exit(f"no local copy with the manifest hash for {rel}")
            if match.stat().st_size >= MAX_ASSET_BYTES:
                sys.exit(f"{rel} is over Hugging Face's recommended 200GB per-file limit")
            out = Path(tmp) / asset_name(rel)
            shutil.copyfile(match, out)
            staged.append(str(out))
            print(f"  OK {digest[:12]} {rel} <- {match}")
        if dry_run:
            print(f"dry run: {len(staged)} files verified for {tag}; nothing uploaded")
            return
        from huggingface_hub import HfApi  # local publishing only; not imported by CI

        api = HfApi(token=hf_token())
        if not api.dataset_info(HF_REPO).private:
            sys.exit(f"{HF_REPO} is not private; refusing to upload")
        commit = api.upload_folder(
            repo_id=HF_REPO,
            repo_type="dataset",
            folder_path=tmp,
            commit_message=f"{tag}: {len(staged)} files pinned by triage-iq MANIFEST.sha256",
        )
        api.create_tag(HF_REPO, tag=tag, revision=commit.oid, repo_type="dataset")
    print(f"published {len(staged)} files to {HF_REPO}@{tag}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish")
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--dry-run", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    f.add_argument(
        "--offline",
        action="store_true",
        help="cache only: fail rather than download (jobs that consume the cache)",
    )
    sub.add_parser("verify")
    sub.add_parser("tag")
    args = ap.parse_args(argv)
    if args.cmd == "publish":
        publish(args.sources, args.dry_run)
    elif args.cmd == "fetch":
        fetch(args.asset_dir, args.offline or os.environ.get("MODELS_OFFLINE") == "1")
    elif args.cmd == "verify":
        verify()
    else:
        print(release_tag())


if __name__ == "__main__":
    main()
