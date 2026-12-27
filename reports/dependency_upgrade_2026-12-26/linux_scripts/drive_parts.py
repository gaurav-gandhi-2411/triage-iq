"""Resumable form of drive.py: same sample, limits, order, warm-ups and workers, saved part by part.

Usage: drive_parts.py cpus|cpuset [SECONDS]   run from the first unsaved position for about SECONDS
       drive_parts.py merge cpus|cpuset       write run_<tag>.json and emb_<image>_<tag>.npy
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import drive
from common import OUT, docker, wait_ram


def part_files(tag: str) -> list[Any]:
    """Saved parts in position order."""
    return sorted(OUT.glob(f"part_{tag}_*.json"))


def run(tag: str, budget_s: float) -> None:
    """Measure one contiguous block of positions and save it."""
    rows = [json.loads(ln) for ln in open(OUT / "sample.jsonl", encoding="utf-8")]
    start = sum(json.loads(p.read_text("utf-8"))["n"] for p in part_files(tag))
    if start >= len(rows):
        print("nothing left")
        return
    ptag = f"{tag}-{start:03d}"
    drive.LIMITS[ptag] = drive.LIMITS[tag]
    out: dict[str, Any] = {"tag": tag, "limit": drive.LIMITS[tag], "start": start,
                           "free_kib_before": wait_ram(f"workers-{ptag}", 60)}
    workers = {}
    for image in ("old", "new"):
        workers[image] = drive.Worker(image, ptag)
        out[f"ready_{image}"] = workers[image].read()
    by_repo: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_repo.setdefault(r["repo"], []).append(i)
    warm = [p for pair in zip(*(v[20:25] for v in by_repo.values())) for p in pair]
    for k, pos in enumerate(warm):
        for image in (("old", "new") if k % 2 == 0 else ("new", "old")):
            workers[image].send({"cmd": "run", "pos": pos, "warmup": True})
    replies: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
    t0 = time.monotonic()
    pos = start
    while pos < len(rows) and time.monotonic() - t0 < budget_s:
        for image in (("old", "new") if pos % 2 == 0 else ("new", "old")):
            replies[image].append(workers[image].send({"cmd": "run", "pos": pos, "warmup": False}))
        pos += 1
    out["measure_seconds"] = round(time.monotonic() - t0, 1)
    for image, w in workers.items():
        out[f"bye_{image}"] = w.send({"cmd": "end"})
        out[f"exit_{image}"] = w.proc.wait(timeout=120)
        w.err.close()
        docker("rm", w.name)  # this script's own container, already exited
    out["n"] = pos - start
    out["replies"] = replies
    (OUT / f"part_{tag}_{start:03d}.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved positions", start, "to", pos - 1, "in", out["measure_seconds"], "s", flush=True)


def merge(tag: str) -> None:
    """Join the parts; refuse unless they cover every position exactly once, in order."""
    import numpy as np

    parts = [json.loads(p.read_text("utf-8")) for p in part_files(tag)]
    n = len(open(OUT / "sample.jsonl", encoding="utf-8").readlines())
    out: dict[str, Any] = {"tag": tag, "limit": drive.LIMITS[tag], "replies": {}}
    for image in ("old", "new"):
        replies = [r for p in parts for r in p["replies"][image]]
        assert [r["pos"] for r in replies] == list(range(n)), f"{image}: positions incomplete"
        out["replies"][image] = replies
        embs, order = [], []
        for p in parts:
            stem = f"emb_{image}_{tag}-{p['start']:03d}"
            embs.append(np.load(OUT / f"{stem}.npy"))
            order += json.loads((OUT / f"{stem}.pos.json").read_text())
        assert order == list(range(n)), f"{image}: embedding positions incomplete"
        np.save(OUT / f"emb_{image}_{tag}.npy", np.concatenate(embs))
        (OUT / f"emb_{image}_{tag}.pos.json").write_text(json.dumps(order))
    out["parts"] = [{k: v for k, v in p.items() if k != "replies"} for p in parts]
    (OUT / f"run_{tag}.json").write_text(json.dumps(out), encoding="utf-8")
    print("merged", len(parts), "parts,", n, "positions")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 420)
