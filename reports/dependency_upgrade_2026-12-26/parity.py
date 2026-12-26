"""Record served-path retrieval behaviour for one stack.

Needs PARITY_DIR (see SCRATCH below).
Usage: parity.py <stack>   (run with that stack's interpreter and environment)
Writes taskB/parity_<stack>.json and .npz. Reads the scratch copy's data/ only.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

# Working directory holding repo_<stack>/data (a copy of data/) and taskB/ (outputs).
SCRATCH = Path(os.environ["PARITY_DIR"])

INDEXES = {
    "vscode_bge": ("microsoft_vscode", "similar_issue_index_microsoft_vscode_bge"),
    "k8s_bge": ("kubernetes_kubernetes", "similar_issue_index_kubernetes_kubernetes_bge"),
    "k8s_bge_v2": ("kubernetes_kubernetes", "similar_issue_index_kubernetes_kubernetes_bge_v2"),
}
SEED = 42
N = 100
N_LONG = 20


def verify_manifest(data_dir: Path) -> dict[str, str]:
    """Check every index file and train parquet against MANIFEST.sha256; raise on mismatch."""
    expected = {}
    for line in (data_dir / "models" / "MANIFEST.sha256").read_text("utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            expected[rel.strip()] = digest.lower()
    wanted = [f"data/models/{d}/{f}" for _, d in INDEXES.values() for f in ("index.faiss", "meta.pkl")]
    wanted += [f"data/processed/{s}_temporal_train.parquet"
               for s in ("microsoft_vscode", "kubernetes_kubernetes")]
    result = {}
    for rel in wanted:
        actual = hashlib.sha256((data_dir.parent / rel).read_bytes()).hexdigest()
        if actual != expected[rel]:
            raise SystemExit(f"sha256 mismatch for {rel}: {actual} != {expected[rel]}")
        result[rel] = actual
    return result


def sample(data_dir: Path, slug: str) -> pd.DataFrame:
    """N issues: the N_LONG longest bodies plus a seeded random draw from the rest."""
    df = pd.read_parquet(data_dir / "processed" / f"{slug}_temporal_train.parquet")
    df = df.drop_duplicates(subset=["number"]).reset_index(drop=True)
    length = df["body_clean"].fillna("").str.len()
    longest = df.loc[length.sort_values(ascending=False, kind="stable").index[:N_LONG]]
    rest = df.drop(longest.index).sample(n=N - N_LONG, random_state=SEED)
    return pd.concat([longest, rest]).sort_values("number").reset_index(drop=True)


def token_ids(model: object, text: str) -> list[int]:
    """Input ids the model itself would be fed for one text."""
    fn = getattr(model, "preprocess", None) or model.tokenize
    return [int(i) for i in fn([text])["input_ids"][0]]


def describe(model: object) -> dict:
    """Sequence length, module chain, pooling and normalisation config."""
    modules = []
    for name, module in model.named_children():
        cfg = module.get_config_dict() if hasattr(module, "get_config_dict") else {}
        modules.append({"name": name, "class": type(module).__name__,
                        "config": {k: str(v) for k, v in cfg.items()}})
    return {
        "max_seq_length": int(model.max_seq_length),
        "modules": modules,
        "tokenizer_class": type(model.tokenizer).__name__,
        "do_lower_case": str(getattr(model.tokenizer, "do_lower_case", None)),
    }


def main() -> None:
    """Load the three served indexes through the real code and record outputs."""
    stack = sys.argv[1]
    start = time.time()
    data_dir = SCRATCH / f"repo_{stack}" / "data"
    hashes = verify_manifest(data_dir)

    import torch

    from triage_iq.models import similar_issues as si

    out: dict = {
        "stack": stack,
        "src": si.__file__,
        "versions": {p: metadata.version(p) for p in (
            "torch", "transformers", "sentence-transformers", "tokenizers",
            "huggingface-hub", "numpy", "faiss-cpu", "safetensors")},
        "torch_threads": torch.get_num_threads(),
        "sha256_verified": hashes,
        "indexes": {},
    }
    arrays: dict[str, np.ndarray] = {}
    base_json = None
    if stack != "base":
        base_json = json.loads((SCRATCH / "taskB" / "parity_base.json").read_text("utf-8"))
    docs_done: set[str] = set()
    for key, (slug, dirname) in INDEXES.items():
        retriever = si.SimilarIssueRetriever.load(str(data_dir / "models" / dirname))
        model = retriever.model
        df = sample(data_dir, slug)
        numbers = [int(n) for n in df["number"]]
        if slug not in docs_done:
            docs_done.add(slug)
            texts = si._build_text(df["title"], df["body_clean"], tokenizer=model.tokenizer,
                                   max_tokens=model.max_seq_length)
            out[f"docs_{slug}"] = {
                "numbers": numbers,
                "body_chars": [int(x) for x in df["body_clean"].fillna("").str.len()],
                "texts": texts,
                "text_sha256": [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts],
                "token_ids": [token_ids(model, t) for t in texts],
            }
            arrays[f"doc_{slug}"] = model.encode(
                texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
            ).astype(np.float32)
            if base_json is not None:
                base_texts = base_json[f"docs_{slug}"]["texts"]
                arrays[f"docbasetext_{slug}"] = model.encode(
                    base_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
                ).astype(np.float32)
                out[f"docs_{slug}"]["token_ids_of_base_text"] = [
                    token_ids(model, t) for t in base_texts]

        queries = [f"{t}. {b}" for t, b in zip(
            df["title"].fillna("").astype(str), df["body_clean"].fillna("").astype(str),
            strict=True)]
        hits, qembs, qids = [], [], []
        for number, query in zip(numbers, queries, strict=True):
            found, emb = retriever.retrieve_with_embedding(query, k=10, exclude_number=number)
            hits.append([[h["number"], h["score"]] for h in found])
            qembs.append(emb)
            qids.append(token_ids(model, retriever._apply_query_instruction(query, None)))
        arrays[f"query_{key}"] = np.stack(qembs)

        position = {int(n): i for i, n in enumerate(retriever.issue_numbers)}
        shared = [(row, position[n]) for row, n in enumerate(numbers) if n in position]
        arrays[f"stored_{key}"] = np.array(
            [retriever.index.reconstruct(i) for _, i in shared], dtype=np.float32
        ).reshape(-1, retriever.index.d)
        arrays[f"storedrow_{key}"] = np.array([row for row, _ in shared], dtype=np.int64)
        # Second noise floor that needs no parquet: re-encode the index's own stored strings.
        picks = np.random.default_rng(SEED).choice(retriever.index.ntotal, size=N, replace=False)
        picks = [int(i) for i in np.sort(picks)]
        arrays[f"ownstored_{key}"] = np.stack([retriever.index.reconstruct(i) for i in picks])
        arrays[f"ownfresh_{key}"] = model.encode(
            [retriever.texts[i] for i in picks], batch_size=64, normalize_embeddings=True,
            convert_to_numpy=True).astype(np.float32)
        out["indexes"][key] = {
            "slug": slug,
            "ntotal": int(retriever.index.ntotal),
            "config": describe(model),
            "query_token_ids": qids,
            "top10": hits,
            "stored_in_sample": len(shared),
            "stored_text_equal": [
                retriever.texts[i] == out[f"docs_{slug}"]["texts"][row] for row, i in shared],
        }
        print(f"{key}: done at {time.time() - start:.0f}s, stored rows {len(shared)}", flush=True)

    out["seconds"] = round(time.time() - start, 1)
    target = SCRATCH / "taskB" / f"parity_{stack}"
    target.with_suffix(".json").write_text(json.dumps(out), "utf-8")
    np.savez(target.with_suffix(".npz"), **arrays)
    print("wrote", target, "seconds", out["seconds"])


if __name__ == "__main__":
    main()
