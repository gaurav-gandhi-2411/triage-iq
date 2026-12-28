"""Alternate requests between the old and new workers. Usage: drive.py cpus|cpuset."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

from common import OUT, SCRIPTS, env_args, wait_ram

LIMITS = {"cpus": "--cpus=2", "cpuset": "--cpuset-cpus=0,1"}


class Worker:
    """One worker container spoken to over stdin/stdout."""

    def __init__(self, image: str, tag: str) -> None:
        self.name = f"tiq412-w-{image}-{tag}"
        self.err = open(OUT / f"{self.name}.stderr.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            ["docker", "run", "-i", "--name", self.name, "--memory=4g", LIMITS[tag],
             "--network", "none", *env_args(),
             "-v", f"{SCRIPTS}:/tiq:ro", "-v", f"{OUT}:/out",
             f"triageiq-local:{image}", "python", "-u", "/tiq/worker.py", image, tag],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
            text=True, encoding="utf-8",
        )

    def read(self) -> dict[str, Any]:
        """Next protocol line; other stdout lines are kept in the stderr log."""
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit(f"{self.name} exited, rc={self.proc.wait()}; see stderr log")
            if line.startswith("@@"):
                return json.loads(line[2:])
            self.err.write("[stdout] " + line)

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one command and wait for its reply."""
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        return self.read()


def main() -> None:
    """Start both workers, warm up, run all sample positions, save the replies."""
    tag = sys.argv[1]
    rows = [json.loads(ln) for ln in open(OUT / "sample.jsonl", encoding="utf-8")]
    out: dict[str, Any] = {"tag": tag, "limit": LIMITS[tag]}
    out["free_kib_before"] = wait_ram(f"workers-{tag}")
    workers: dict[str, Worker] = {}
    for image in ("old", "new"):
        workers[image] = Worker(image, tag)
        out[f"ready_{image}"] = workers[image].read()
        print(image, "ready", flush=True)

    by_repo: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_repo.setdefault(r["repo"], []).append(i)
    # Ten warm-ups per image, five per repo, taken from the seeded draw.
    warm = [p for pair in zip(*(v[20:25] for v in by_repo.values())) for p in pair]
    for k, pos in enumerate(warm):
        for image in (("old", "new") if k % 2 == 0 else ("new", "old")):
            workers[image].send({"cmd": "run", "pos": pos, "warmup": True})

    replies: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
    t0 = time.monotonic()
    for pos in range(len(rows)):
        for image in (("old", "new") if pos % 2 == 0 else ("new", "old")):
            replies[image].append(workers[image].send({"cmd": "run", "pos": pos, "warmup": False}))
        if pos % 50 == 49:
            print("done", pos + 1, round(time.monotonic() - t0, 1), "s", flush=True)
    out["measure_seconds"] = round(time.monotonic() - t0, 1)
    for image, w in workers.items():
        out[f"bye_{image}"] = w.send({"cmd": "end"})
        out[f"exit_{image}"] = w.proc.wait(timeout=120)
        w.err.close()
    out["replies"] = replies
    (OUT / f"run_{tag}.json").write_text(json.dumps(out), encoding="utf-8")
    print("written", f"run_{tag}.json", "warmups", len(warm), flush=True)


if __name__ == "__main__":
    main()
