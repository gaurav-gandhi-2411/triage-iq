"""Model artifacts for CI, served from a GitHub release instead of GCS.

Why: CI downloaded the model set from the GCS models bucket on every eval-gate job,
twice per job (the download step and then the drift guard, which re-downloaded every file),
and twice per commit (push and pull_request). That egress was about 650 GiB in Dec 2026 and
851 GiB in Oct 2026, billed as internet egress. GitHub release assets on a public repo have no
bandwidth charge ("There is no limit on the total size of a release, nor bandwidth usage.",
docs.github.com, about-releases), and each file must be under 2 GiB (largest here: 321 MiB).

The release tag is derived from MANIFEST.sha256, so a manifest change needs a new release,
and an old commit always fetches the files its own manifest pins.

    publish  verify local copies against the manifest, then create the release and upload them
    fetch    make every manifest file present and hash-verified under data/, downloading from
             the release only what is missing or wrong in the asset dir (the CI cache)
    verify   hash-check the files under data/ against the manifest; never downloads

Asset names flatten the path: data/models/x/index.faiss -> models__x__index.faiss.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "models" / "MANIFEST.sha256"
REPO = "gaurav-gandhi-2411/triage-iq"
ASSET_DIR = ROOT / ".model-assets"
MAX_ASSET_BYTES = 2 * 1024**3  # GitHub per-file limit: "must be under 2 GiB"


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


def _download(url: str, dest: Path, attempts: int = 3) -> None:
    for i in range(attempts):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:  # noqa: S310
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return
        except OSError as e:
            if i == attempts - 1:
                raise
            print(f"  retry {i + 1} after {e}")
            time.sleep(5 * (i + 1))


def fetch(asset_dir: Path, offline: bool, base_url: str | None = None) -> int:
    """Return the number of files downloaded. Raises SystemExit on any unverifiable file."""
    tag = release_tag()
    base = base_url or f"https://github.com/{REPO}/releases/download/{tag}"
    asset_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for digest, rel in read_manifest():
        cached = asset_dir / asset_name(rel)
        if not (cached.is_file() and sha256(cached) == digest):
            if offline:
                sys.exit(f"MISSING in cache (offline, will not download): {rel}")
            print(f"  download {asset_name(rel)}")
            _download(f"{base}/{asset_name(rel)}", cached)
            downloaded += 1
            if sha256(cached) != digest:
                cached.unlink()
                sys.exit(f"HASH MISMATCH after download: {rel} (release {tag})")
        target = ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
    print(f"fetch: {len(read_manifest())} files in place, {downloaded} downloaded ({tag})")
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
    the manifest's, stage it under its asset name, and upload all of them to one new release."""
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
                sys.exit(f"{rel} is over GitHub's 2 GiB per-asset limit")
            out = Path(tmp) / asset_name(rel)
            shutil.copyfile(match, out)
            staged.append(str(out))
            print(f"  OK {digest[:12]} {rel} <- {match}")
        if dry_run:
            print(f"dry run: {len(staged)} files verified for {tag}; nothing uploaded")
            return
        notes = (
            "Model and index files pinned by data/models/MANIFEST.sha256 "
            "(tag = hash of that manifest). Fetched by scripts/release_models.py in CI."
        )
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                "--repo",
                REPO,
                "--title",
                tag,
                "--notes",
                notes,
                "--latest=false",
                *staged,
            ],
            check=True,
        )
    print(f"published {len(staged)} assets to {tag}")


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
