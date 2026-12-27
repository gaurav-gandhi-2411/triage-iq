"""Compute every gate and reported figure. Runs inside an image with /out mounted."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path("/out")
MEM_LIMIT_MIB = 0.85 * 4096
REPOS = ("microsoft/vscode", "kubernetes/kubernetes")


def load_embeddings(image: str, tag: str) -> np.ndarray:
    """Embeddings in sample-position order."""
    pos = json.loads((OUT / f"emb_{image}_{tag}.pos.json").read_text())
    assert pos == list(range(len(pos))), "embedding positions are not 0..n-1"
    return np.load(OUT / f"emb_{image}_{tag}.npy")


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity in float64."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def latency(run: dict[str, Any]) -> dict[str, Any]:
    """p50/p95 of _t_retrieve per image, per repo and combined."""
    out: dict[str, Any] = {}
    for scope in (*REPOS, "combined"):
        vals = {
            im: np.array([r["t_retrieve_ms"] for r in run["replies"][im]
                          if scope in ("combined", r["repo"])])
            for im in ("old", "new")
        }
        d = {f"{im}_{p}": float(np.percentile(v, q)) for im, v in vals.items()
             for p, q in (("p50", 50), ("p95", 95))}
        d["n"] = len(vals["old"])
        d["delta_p50"] = d["new_p50"] - d["old_p50"]
        d["delta_p95"] = d["new_p95"] - d["old_p95"]
        d["median_paired_delta"] = float(np.median(vals["new"] - vals["old"]))
        out[scope] = d
    return out


def parity(old: list[dict], new: list[dict], e_old: np.ndarray, e_new: np.ndarray) -> dict[str, Any]:
    """Output comparison of the two images over every sampled issue."""
    assert len(old) == len(new) == len(e_old) == len(e_new), "length mismatch"
    top5, top3, skipped, conf_d, score_d, emb_rows, res_rows = [], [], [], [], [], [], []
    for a, b in zip(old, new):
        assert (a["pos"], a["number"], a["repo"]) == (b["pos"], b["number"], b["repo"])
        key = {"repo": a["repo"], "number": a["number"]}
        if a["top5"] != b["top5"]:
            top5.append({**key, "old": a["top5"], "new": b["top5"],
                         "old_scores": a["scores"], "new_scores": b["scores"]})
        else:
            score_d += [abs(x - y) for x, y in zip(a["scores"], b["scores"])]
        if a["top3"] != b["top3"]:
            top3.append({**key, "old": a["top3"], "new": b["top3"],
                         "old_conf": a["conf"], "new_conf": b["conf"]})
        else:
            conf_d += [abs(x - y) for x, y in zip(a["conf"], b["conf"])]
        reasons = []
        if len(a["top5"]) != len(b["top5"]) or len(a["top5"]) == 0:
            reasons.append(f"neighbour counts old={len(a['top5'])} new={len(b['top5'])}")
        for im, r in (("old", a), ("new", b)):
            if "unknown" in r["top3"]:
                reasons.append(f"{im}: unknown label")
            reasons += [f"{im}: {w}" for w in r["warnings"] if "failed" in w.lower()]
        if reasons:
            skipped.append({**key, "reasons": reasons})
        if a["repo"] == "kubernetes/kubernetes":
            fa, fb = a["emb_feats"], b["emb_feats"]
            assert fa is not None and fb is not None and len(fa) == len(fb) == 64
            emb_rows.append(float(np.max(np.abs(np.array(fa) - np.array(fb)))))
        diffs = {f: abs(a[f] - b[f]) for f in
                 ("point", "lo", "hi", "model_point", "model_lo", "model_hi")}
        if any(diffs.values()) or a["bucket"] != b["bucket"]:
            res_rows.append({**key, **diffs, "bucket": [a["bucket"], b["bucket"]]})
    cos = cosine(e_old, e_new)
    warn = sorted({w for r in old + new for w in r["warnings"]})
    res_max = {}
    for repo in REPOS:
        rows = [r for r in res_rows if r["repo"] == repo]
        res_max[repo] = {"issues_differing": len(rows), **{
            f: max((r[f] for r in rows), default=0.0)
            for f in ("point", "lo", "hi", "model_point", "model_lo", "model_hi")},
            "bucket_changes": sum(r["bucket"][0] != r["bucket"][1] for r in rows)}
    return {
        "n": len(old),
        "neighbour_count_histogram": {str(k): sum(len(r["top5"]) == k for r in old)
                                      for k in sorted({len(r["top5"]) for r in old})},
        "top5_mismatches": top5,
        "top3_mismatches": top3,
        "silent_skips": skipped,
        "cosine_min": float(cos.min()),
        "cosine_mean": float(cos.mean()),
        "cosine_below_0.9999": int((cos < 0.9999).sum()),
        "embeddings_max_abs_diff": float(np.max(np.abs(e_old - e_new))),
        "embeddings_bitwise_equal_rows": int((e_old == e_new).all(1).sum()),
        "retrieval_score_max_abs_diff": max(score_d, default=None),
        "classifier_conf_max_abs_diff": max(conf_d, default=None),
        "k8s_emb_feature_max_abs_diff": max(emb_rows, default=None),
        "k8s_issues_with_any_emb_diff": sum(v > 0 for v in emb_rows),
        "k8s_n": len(emb_rows),
        "resolution": res_max,
        "resolution_differences": res_rows,
        "distinct_warnings": warn,
    }


def memory_figures() -> list[dict[str, Any]]:
    """VmHWM of the uvicorn process and cgroup counters for every server run."""
    out = []
    for path in sorted(OUT.glob("server_*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {"image": d["image"], "run": d["run"],
                               "time_to_healthy_s": d["time_to_healthy_s"]}
        for phase in ("after_load", "after_requests"):
            m = d[phase]
            servers = [p for p in m["processes"]
                       if "uvicorn" in p["cmdline"] and p.get("Name") != "sh"]
            assert len(servers) == 1, f"expected one uvicorn process, got {servers}"
            row[f"{phase}_vmhwm_mib"] = int(servers[0]["VmHWM"].split()[0]) / 1024
            row[f"{phase}_vmrss_mib"] = int(servers[0]["VmRSS"].split()[0]) / 1024
            row[f"{phase}_cgroup_peak_mib"] = int(m["memory.peak"]) / 1048576
            row[f"{phase}_cgroup_current_mib"] = int(m["memory.current"]) / 1048576
            row[f"{phase}_events"] = m["memory.events"].replace("\n", "; ")
            row[f"{phase}_swap_peak"] = m["memory.swap.peak"]
        row["http_codes"] = sorted({r["http"] for r in d["requests"]})
        row["n_requests"] = len(d["requests"])
        out.append(row)
    return out


def main() -> None:
    """Write results.json, or results_mutated.json with --mutate to prove failures are seen."""
    run = json.loads((OUT / "run_cpus.json").read_text(encoding="utf-8"))
    old, new = run["replies"]["old"], run["replies"]["new"]
    e_old, e_new = load_embeddings("old", "cpus"), load_embeddings("new", "cpus")

    if "--mutate" in sys.argv:
        new, e_new = copy.deepcopy(new), e_new.copy()
        t = new[3]["top5"]
        t[0], t[1] = t[1], t[0]
        new[7]["top3"][2] = "mutated-label"
        e_new[11, :8] += 0.05
        res = parity(old, new, e_old, e_new)
        report = {
            "injected": {"top5_swap_pos": 3, "top3_label_pos": 7, "embedding_pos": 11},
            "gate_top5": not res["top5_mismatches"],
            "gate_top3": not res["top3_mismatches"],
            "gate_cosine": res["cosine_min"] >= 0.9999,
            "top5_mismatches": [(m["repo"], m["number"]) for m in res["top5_mismatches"]],
            "top3_mismatches": [(m["repo"], m["number"]) for m in res["top3_mismatches"]],
            "cosine_min": res["cosine_min"],
            "cosine_below": res["cosine_below_0.9999"],
        }
        (OUT / "results_mutated.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report))
        return

    res = parity(old, new, e_old, e_new)
    lat = {"cpus": latency(run)}
    mem = memory_figures()
    second: dict[str, Any] = {}
    cpath = OUT / "run_cpuset.json"
    if cpath.exists():
        c = json.loads(cpath.read_text(encoding="utf-8"))
        lat["cpuset"] = latency(c)
        r2 = parity(c["replies"]["old"], c["replies"]["new"],
                    load_embeddings("old", "cpuset"), load_embeddings("new", "cpuset"))
        second = {k: r2[k] for k in (
            "cosine_min", "cosine_mean", "k8s_emb_feature_max_abs_diff",
            "k8s_issues_with_any_emb_diff")}
        second.update({k: len(r2[k]) for k in ("top5_mismatches", "top3_mismatches",
                                               "silent_skips")})
        for im in ("old", "new"):
            same = [(a["top5"], a["top3"]) == (b["top5"], b["top3"])
                    for a, b in zip(run["replies"][im], c["replies"][im])]
            second[f"{im}_same_outputs_as_cpus_run"] = f"{sum(same)}/{len(same)}"
    new_mem = [m for m in mem if m["image"] == "new"]
    peak_load = max(m["after_load_vmhwm_mib"] for m in new_mem)
    peak_req = max(m["after_requests_vmhwm_mib"] for m in new_mem)
    clean = not res["silent_skips"]
    gates = {
        "1_top5_identical": {"value": len(res["top5_mismatches"]), "limit": 0,
                             "pass": not res["top5_mismatches"] and clean},
        "2_top3_identical": {"value": len(res["top3_mismatches"]), "limit": 0,
                             "pass": not res["top3_mismatches"] and clean},
        "3_min_cosine": {"value": res["cosine_min"], "limit": ">=0.9999",
                         "pass": res["cosine_min"] >= 0.9999},
        "4_peak_memory_after_load_mib": {"value": peak_load, "limit": f"<{MEM_LIMIT_MIB}",
                                         "pass": peak_load < MEM_LIMIT_MIB},
        "4_peak_memory_after_requests_mib": {"value": peak_req, "limit": f"<{MEM_LIMIT_MIB}",
                                             "pass": peak_req < MEM_LIMIT_MIB},
        "5_p50_delta_ms": {"value": lat["cpus"]["combined"]["delta_p50"], "limit": "<=100",
                           "pass": lat["cpus"]["combined"]["delta_p50"] <= 100},
        "no_silent_skips": {"value": len(res["silent_skips"]), "limit": 0, "pass": clean},
    }
    results = {"gates": gates, "parity": res, "latency_ms": lat, "memory": mem,
               "second_run": second,
               "workers": {k: v for k, v in run.items() if k != "replies"}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({"gates": gates, "latency_ms": lat, "memory": mem, "second_run": second,
                      "parity": {k: v for k, v in res.items()
                                 if k not in ("resolution_differences",)}}, indent=1))


if __name__ == "__main__":
    main()
