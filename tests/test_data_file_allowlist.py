"""No new data file lands under data/, eval/ or reports/ without an explicit allowlist entry.

The repo is public, and data derived from scraped issues was published by committing it. Git
history is left as it is (GG decision 2027-01-02); this test stops the set from growing. It fails
when a tracked file under data/, eval/ or reports/ is
  - a parquet, pickle (.pkl/.pickle), joblib or faiss file, at any size, or
  - a .jsonl file over 1 MiB,
and its path is not in ALLOWED below, the list of such files that existed on 2027-01-02. A new data
file belongs in a private Hugging Face dataset read with HF_TOKEN, as the model files do (#444).
Adding a path to ALLOWED publishes that file: it needs the same review as a release.

Sizes are git blob sizes (the committed bytes), so a Windows checkout's line endings do not change
the result. An existing small .jsonl that grows past 1 MiB also fails, since it is not listed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WATCHED_DIRS = ("data", "eval", "reports")
BINARY_SUFFIXES = frozenset({".parquet", ".pkl", ".pickle", ".joblib", ".faiss"})
JSONL_LIMIT_BYTES = 1024 * 1024

# Every watched file tracked on main at ceb271f (2027-01-02). Remove an entry when its file goes.
ALLOWED = frozenset(
    {
        "data/d2_hard_negatives_k8s_related.parquet",
        "data/d2_hard_negatives_vscode_duplicate.parquet",
        "data/d3_hard_negatives_k8s_related.parquet",
        "data/d3_hard_negatives_k8s_related_fullcorpus_negs.parquet",
        "data/d3_hard_negatives_k8s_related_valid_subset.parquet",
        "data/d3_hard_negatives_vscode_duplicate.parquet",
        "data/gold_expansion_candidates.parquet",
        "data/gold_related.parquet",
        "data/gold_related_v2.parquet",
        "data/gold_related_v2_candidates.parquet",
        "data/gold_triage_plans.parquet",
        "data/mining_precision_train_pool_k8s_related.parquet",
        "data/mining_precision_train_pool_vscode_duplicate.parquet",
        "data/triage_eval_results.parquet",
        "data/w3_split.parquet",
        "data/w3_split_v2.parquet",
        "reports/served_k8s_rows.parquet",
        "eval/sets/quality_push_2026-10/eval_set.jsonl",
    }
)


def tracked_files(root: Path) -> dict[str, int]:
    """Path -> committed (index) blob size for every tracked file under the watched dirs.

    Fails closed: if git cannot list the index, the test errors instead of passing on nothing."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-s", "-z", "--", *WATCHED_DIRS],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    entries = [e for e in out.split("\0") if e]
    shas, paths = [], []
    for e in entries:
        meta, path = e.split("\t", 1)
        shas.append(meta.split()[1])
        paths.append(path)
    sizes = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch-check=%(objectsize)"],
        input="\n".join(shas).encode(),
        capture_output=True,
        check=True,
    ).stdout.split()
    if len(sizes) != len(paths):
        raise RuntimeError("git cat-file returned a different number of sizes (fail closed)")
    return {p: int(s) for p, s in zip(paths, sizes, strict=True)}


def is_watched(path: str, size: int) -> bool:
    suffix = Path(path).suffix.lower()
    return suffix in BINARY_SUFFIXES or (suffix == ".jsonl" and size > JSONL_LIMIT_BYTES)


def violations(files: dict[str, int], allowed: frozenset[str] = ALLOWED) -> list[str]:
    return sorted(p for p, size in files.items() if is_watched(p, size) and p not in allowed)


def test_detector_catches_the_shapes_it_must():
    big = JSONL_LIMIT_BYTES + 1
    for path, size in (
        ("data/new_scrape.parquet", 10),
        ("data/sub/dir/x.PARQUET", 10),
        ("eval/index.faiss", 10),
        ("reports/meta.pkl", 10),
        ("reports/meta.pickle", 10),
        ("data/model.joblib", 10),
        ("eval/sets/new/eval_set.jsonl", big),
        ("data/judge_scores_checkpoint.jsonl", big),  # an unlisted small file that grew
    ):
        assert violations({path: size}), path
    for path, size in (
        ("eval/sets/new/eval_set.jsonl", JSONL_LIMIT_BYTES),  # at the limit, not over
        ("data/notes.json", 10 * JSONL_LIMIT_BYTES),
        ("reports/summary.md", 10),
        ("data/gold_related_v2.parquet", 10),  # listed
    ):
        assert not violations({path: size}), path


def test_the_repo_lists_its_watched_files():
    files = tracked_files(ROOT)
    assert files, "git ls-files returned nothing under data/, eval/, reports/ (fail closed)"
    bad = violations(files)
    assert not bad, (
        f"new data file(s) under data/, eval/ or reports/ that are not in ALLOWED: {bad}. This repo "
        "is public: put the file in a private Hugging Face dataset read with HF_TOKEN (as #444 "
        "does for the models), or, after a publication review, add it to ALLOWED."
    )


@pytest.mark.parametrize("path", sorted(ALLOWED))
def test_every_allowed_path_is_still_tracked(path: str):
    assert path in tracked_files(ROOT), f"{path} is no longer tracked: remove it from ALLOWED"
