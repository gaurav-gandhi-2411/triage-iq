"""Apply the pre-registered parity criterion to a candidate stack.

Criterion (fixed before any result): _build_text strings and token ids identical for 100% of
the sample, max abs embedding difference vs BASE <= 1e-4, and top-10 id lists identical
except swaps between scores within 1e-5.

Needs PARITY_DIR (see SCRATCH below).
Usage: compare_parity.py <stack>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# Working directory holding repo_<stack>/data (a copy of data/) and taskB/ (outputs).
SCRATCH = Path(os.environ["PARITY_DIR"])

EMB_TOL = 1e-4
SCORE_TOL = 1e-5


def topk_equivalent(base: list[list[float]], cand: list[list[float]]) -> bool:
    """Same id list, allowing reorderings only between scores within SCORE_TOL."""
    if [h[0] for h in base] == [h[0] for h in cand]:
        return True
    if len(base) != len(cand) or {h[0] for h in base} != {h[0] for h in cand}:
        return False
    base_score = {h[0]: h[1] for h in base}
    return all(
        b[0] == c[0] or abs(base_score[b[0]] - base_score[c[0]]) <= SCORE_TOL
        for b, c in zip(base, cand, strict=True)
    )


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Max abs element difference and min cosine between matched rows."""
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {"rows": int(a.shape[0]), "max_abs_diff": float(np.abs(a - b).max()),
            "min_cosine": float(cos.min())}


def main() -> None:
    """Compare parity_<stack> with parity_base and print a JSON summary."""
    stack = sys.argv[1]
    d = SCRATCH / "taskB"
    bj = json.loads((d / "parity_base.json").read_text("utf-8"))
    cj = json.loads((d / f"parity_{stack}.json").read_text("utf-8"))
    bn, cn = np.load(d / "parity_base.npz"), np.load(d / f"parity_{stack}.npz")
    res: dict = {"stack": stack, "versions": cj["versions"], "seconds": cj["seconds"],
                 "docs": {}, "indexes": {}, "noise_floor_base_vs_stored": {}}
    passed = True
    for slug in ("microsoft_vscode", "kubernetes_kubernetes"):
        b, c = bj[f"docs_{slug}"], cj[f"docs_{slug}"]
        assert b["numbers"] == c["numbers"], "samples differ"
        n = len(b["numbers"])
        text_diff = [i for i in range(n) if b["texts"][i] != c["texts"][i]]
        id_diff = [i for i in range(n) if b["token_ids"][i] != c["token_ids"][i]]
        emb = diff_stats(bn[f"doc_{slug}"], cn[f"doc_{slug}"])
        base_text = diff_stats(bn[f"doc_{slug}"], cn[f"docbasetext_{slug}"])
        entry = {
            "n": n, "max_body_chars": max(b["body_chars"]),
            "n_at_512_tokens": sum(len(x) >= 512 for x in b["token_ids"]),
            "text_mismatches": len(text_diff), "token_id_mismatches": len(id_diff),
            "token_id_mismatches_on_base_strings": sum(
                x != y for x, y in zip(b["token_ids"], c["token_ids_of_base_text"], strict=True)),
            "embedding": emb, "embedding_of_base_strings": base_text,
        }
        if text_diff:
            i = text_diff[0]
            a_, b_ = b["texts"][i], c["texts"][i]
            at = next((k for k, (x, y) in enumerate(zip(a_, b_, strict=False)) if x != y),
                      min(len(a_), len(b_)))
            entry["example"] = {"number": b["numbers"][i], "offset": at,
                                "base": a_[max(at - 60, 0):at + 60],
                                "cand": b_[max(at - 60, 0):at + 60],
                                "base_len": len(a_), "cand_len": len(b_)}
        passed &= not text_diff and not id_diff and emb["max_abs_diff"] <= EMB_TOL
        res["docs"][slug] = entry
    for key, b in bj["indexes"].items():
        c = cj["indexes"][key]
        exact = sum([h[0] for h in x] == [h[0] for h in y]
                    for x, y in zip(b["top10"], c["top10"], strict=True))
        equivalent = sum(topk_equivalent(x, y) for x, y in zip(b["top10"], c["top10"], strict=True))
        score_diffs = [abs(hx[1] - hy[1]) for x, y in zip(b["top10"], c["top10"], strict=True)
                       for hx, hy in zip(x, y, strict=True)]
        emb = diff_stats(bn[f"query_{key}"], cn[f"query_{key}"])
        qid = sum(x != y for x, y in zip(b["query_token_ids"], c["query_token_ids"], strict=True))
        res["indexes"][key] = {
            "n": len(b["top10"]), "top10_exact": exact, "top10_equivalent": equivalent,
            "max_abs_rank_score_diff": max(score_diffs), "query_token_id_mismatches": qid,
            "query_embedding": emb, "config_identical": b["config"] == c["config"],
        }
        if b["config"] != c["config"]:
            res["indexes"][key]["config_base"] = b["config"]
            res["indexes"][key]["config_cand"] = c["config"]
        passed &= (equivalent == len(b["top10"]) and qid == 0 and emb["max_abs_diff"] <= EMB_TOL)
        rows = bn[f"storedrow_{key}"]
        fresh = bn[f"doc_{b['slug']}"][rows]
        same_text = np.array(b["stored_text_equal"], dtype=bool)
        floor = {"rows_in_index": int(len(rows)), "rows_with_identical_text": int(same_text.sum()),
                 "index_own_texts_base_vs_stored": diff_stats(
                     bn[f"ownfresh_{key}"], bn[f"ownstored_{key}"]),
                 "index_own_texts_cand_vs_stored": diff_stats(
                     cn[f"ownfresh_{key}"], cn[f"ownstored_{key}"]),
                 "index_own_texts_cand_vs_base": diff_stats(
                     cn[f"ownfresh_{key}"], bn[f"ownfresh_{key}"])}
        if len(rows):
            floor["all_rows"] = diff_stats(fresh, bn[f"stored_{key}"])
        if same_text.any():
            floor["identical_text_rows"] = diff_stats(fresh[same_text], bn[f"stored_{key}"][same_text])
            cand_fresh = cn[f"doc_{b['slug']}"][rows]
            floor["cand_identical_text_rows"] = diff_stats(
                cand_fresh[same_text], bn[f"stored_{key}"][same_text])
        res["noise_floor_base_vs_stored"][key] = floor
    res["parity_pass"] = bool(passed)
    (d / f"compare_{stack}.json").write_text(json.dumps(res, indent=1), "utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
