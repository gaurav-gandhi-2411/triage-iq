"""EXTRA, not pre-registered: time to healthy, old and new alternating, after one discarded start of each."""

from __future__ import annotations

import json
import statistics as st
import time

from common import OUT, docker, env_args, wait_ram


def start(image: str, i: int) -> float:
    """Seconds from docker run to the first healthy /health."""
    name = f"tiq412-st-{image}-{i}"
    t0 = time.monotonic()
    res = docker("run", "-d", "--name", name, "--memory=4g", "--cpus=2", "--network", "none", *env_args(),
                 f"triageiq-local:{image}")
    if res.returncode:
        raise SystemExit(res.stderr)
    try:
        while time.monotonic() - t0 < 180:
            if docker("exec", name, "curl", "-sf", "-m", "5", "-o", "/dev/null",
                      "http://localhost:8080/health").returncode == 0:
                return round(time.monotonic() - t0, 1)
            time.sleep(0.5)
        raise SystemExit(f"{name} not healthy in 180 s")
    finally:
        docker("rm", "-f", name)  # this script's own container


wait_ram("startup", 120)
print("discarded:", {im: start(im, 0) for im in ("old", "new")}, flush=True)
res: dict[str, list[float]] = {"old": [], "new": []}
for i in range(1, 7):
    for im in (("old", "new") if i % 2 else ("new", "old")):
        res[im].append(start(im, i))
    print(i, res["old"][-1], res["new"][-1], flush=True)
    (OUT / "startup_extra.json").write_text(json.dumps(res), encoding="utf-8")
print({k: st.median(v) for k, v in res.items()})
