"""Signal-capture worker. Runs inside an image: one JSON command per stdin line, one reply each."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import triage_iq
from triage_iq.api.loader import ModelStore
from triage_iq.config import get_settings
from triage_iq.data.preprocess import clean_text

MARK = "@@"
K8S = "kubernetes/kubernetes"


class Capture(logging.Handler):
    """Collect WARNING and above from triage_iq loggers."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.items: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.items.append(f"{record.levelname} {record.name}: {record.getMessage()}")

    def drain(self) -> list[str]:
        """Return and clear the collected messages."""
        out, self.items = self.items, []
        return out


def reply(payload: dict[str, Any]) -> None:
    """Write one protocol line."""
    sys.stdout.write(MARK + json.dumps(payload) + "\n")
    sys.stdout.flush()


def proc_status() -> dict[str, str]:
    """VmHWM / VmRSS of this process."""
    lines = Path("/proc/self/status").read_text().splitlines()
    return {k: v.strip() for k, v in (ln.split(":", 1) for ln in lines) if k in ("VmHWM", "VmRSS")}


def main() -> None:
    """Load the served models, then answer run requests until told to end."""
    name, tag = sys.argv[1], sys.argv[2]
    capture = Capture()
    logging.getLogger("triage_iq").addHandler(capture)
    cfg = get_settings()
    store = ModelStore.load_all(
        data_dir=cfg.data_dir,
        groq_api_key=cfg.groq_api_key.get_secret_value(),
        cache=None,
        max_tokens=cfg.triage_max_tokens,
    )
    clean = os.environ.get("TRIAGE_CLEAN_REQUEST_BODY") == "1"
    seen: dict[str, Any] = {}

    for repo in store.repos:
        assistant = store.get(repo).assistant
        # Reference assignment only: nothing is copied inside the timed retrieval step.
        original = assistant.detector.retrieve_with_embedding

        def wrapped(*a: Any, _f: Any = original, **k: Any) -> Any:
            out = _f(*a, **k)
            seen["emb"] = out[1]
            return out

        assistant.detector.retrieve_with_embedding = wrapped
        if repo == K8S:
            predict = assistant.predictor.predict

            def wrapped_predict(x: Any, _f: Any = predict) -> Any:
                seen["X"] = x
                return _f(x)

            assistant.predictor.predict = wrapped_predict

    rows = [json.loads(ln) for ln in open("/out/sample.jsonl", encoding="utf-8")]
    reply({
        "ready": True,
        "repos": store.repos,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cpu_count": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "versions": {p: version(p) for p in (
            "torch", "transformers", "sentence-transformers", "numpy", "scikit-learn",
            "faiss-cpu", "lightgbm", "pandas", "tokenizers")},
        "src": triage_iq.__file__,
        "data_dir": str(cfg.data_dir),
        "clean_request_body": clean,
        "proc": proc_status(),
        "load_warnings": capture.drain(),
    })

    embeddings: dict[int, np.ndarray] = {}
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["cmd"] == "end":
            break
        pos = cmd["pos"]
        row = rows[pos]
        created = (
            datetime.fromisoformat(row["created_at"]) if row["created_at"]
            else datetime.now(timezone.utc)
        )
        fields: dict[str, Any] = {
            "number": row["number"], "title": row["title"],
            "body_clean": row["body"], "created_at": created,
        }
        if clean:
            fields["body_clean"], fields["code_blocks"] = clean_text(row["body"])
            fields["body_raw"] = row["body"]
        issue = pd.Series(fields)
        seen.clear()
        capture.drain()
        signals = store.get(row["repo"]).assistant._collect_signals(issue)
        warnings = capture.drain()
        emb = seen.get("emb")
        emb_feats = None
        emb_dtype = None
        if "X" in seen:
            cols = [c for c in seen["X"].columns if c.startswith("emb_")]
            emb_feats = [float(v) for v in seen["X"][cols].to_numpy()[0]]
            emb_dtype = sorted({str(seen["X"][c].dtype) for c in cols})
        if not cmd["warmup"] and emb is not None:
            embeddings[pos] = np.asarray(emb, dtype=np.float32).copy()
        reply({
            "pos": pos, "repo": row["repo"], "number": row["number"], "warmup": cmd["warmup"],
            "top5": [int(s["number"]) for s in signals["similar_raw"]],
            "scores": [float(s["score"]) for s in signals["similar_raw"]],
            "top3": [str(c["label"]) for c in signals["classifier_top3"]],
            "conf": [float(c["confidence"]) for c in signals["classifier_top3"]],
            "emb_dim": None if emb is None else int(np.size(emb)),
            "emb_feats": emb_feats, "emb_dtype": emb_dtype,
            "point": float(signals["pred_days"]),
            "lo": float(signals["lo_days"]), "hi": float(signals["hi_days"]),
            "model_point": float(signals["model_point_days"]),
            "model_lo": float(signals["model_lo_days"]),
            "model_hi": float(signals["model_hi_days"]),
            "bucket": str(signals["resolution_bucket"]),
            "t_retrieve_ms": signals["_t_retrieve"] * 1000.0,
            "warnings": warnings,
        })

    order = sorted(embeddings)
    np.save(f"/out/emb_{name}_{tag}.npy", np.stack([embeddings[p] for p in order]))
    Path(f"/out/emb_{name}_{tag}.pos.json").write_text(json.dumps(order))
    cg = Path("/sys/fs/cgroup")
    reply({
        "bye": True, "saved": len(order), "proc": proc_status(),
        "memory_peak": int((cg / "memory.peak").read_text()),
        "memory_events": (cg / "memory.events").read_text().split("\n"),
        "cpu_stat": (cg / "cpu.stat").read_text().split("\n"),
    })


if __name__ == "__main__":
    main()
