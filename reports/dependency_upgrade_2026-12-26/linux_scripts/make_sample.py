"""Draw the pre-registered 300-issue sample. Runs inside the old image (pandas + pyarrow)."""

from __future__ import annotations

import json

import pandas as pd

REPOS = {"microsoft/vscode": "microsoft__vscode", "kubernetes/kubernetes": "kubernetes__kubernetes"}
NEEDED = ["number", "title", "body", "created_at"]
N_LONGEST, N_RANDOM, SEED = 20, 130, 42


def main() -> None:
    """Write /out/sample.jsonl (repo order, longest first then the seeded draw)."""
    rows: list[dict[str, object]] = []
    for repo, folder in REPOS.items():
        path = f"/derived/{folder}/issues.parquet"
        df = pd.read_parquet(path)
        print(repo, "rows:", len(df), "columns:", list(df.columns))
        missing = [c for c in NEEDED if c not in df.columns]
        if missing:
            raise SystemExit(f"STOP: {path} lacks columns {missing}")
        df = df[NEEDED].copy()
        n0 = len(df)
        df = df.sort_values("number", kind="mergesort").drop_duplicates("number", keep="first")
        n1 = len(df)
        df = df[df["title"].fillna("").str.strip() != ""]
        n2 = len(df)
        df["body"] = df["body"].fillna("")
        df["_len"] = df["body"].str.len()
        ordered = df.sort_values(["_len", "number"], ascending=[False, True], kind="mergesort")
        longest = ordered.head(N_LONGEST)
        rest = df[~df["number"].isin(longest["number"])].sort_values("number")
        drawn = rest.sample(n=N_RANDOM, random_state=SEED)
        picked = pd.concat([longest, drawn])
        print(
            repo, f"dupes removed: {n0 - n1}, empty titles removed: {n1 - n2}, pool: {n2},",
            f"body dtype: {df['body'].dtype}, created_at dtype: {df['created_at'].dtype},",
            f"picked: {len(picked)}, unique: {picked['number'].nunique()},",
            f"bodies > 32000 chars: {int((picked['_len'] > 32000).sum())},",
            f"titles > 512 chars: {int((picked['title'].str.len() > 512).sum())},",
            f"null created_at: {int(picked['created_at'].isna().sum())},",
            f"max body: {int(picked['_len'].max())}, empty bodies: {int((picked['_len'] == 0).sum())}",
        )
        for r in picked.itertuples(index=False):
            created = None if pd.isna(r.created_at) else pd.Timestamp(r.created_at).isoformat()
            rows.append({
                "repo": repo, "number": int(r.number), "title": str(r.title),
                "body": str(r.body), "created_at": created,
            })
    with open("/out/sample.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("written:", len(rows))


if __name__ == "__main__":
    main()
