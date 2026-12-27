"""Item 2: preflight, leakage check and checkpoint validation under the old and new lock, on a copy."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "advisories"))
from common_env import BASE_PY, SCRATCH, build_env, free_gib  # noqa: E402

ROOT = Path(r"C:\Users\gaura\ml-projects\triage-iq")
ORIG = Path(r"C:\Users\gaura\ml-projects\triage-iq-wt-readme\eval\sets\quality_push_2026-10")
PY = {"old": BASE_PY, "new": str(SCRATCH / "venv_cand" / "Scripts" / "python.exe")}
ENVNAME = {"old": "base", "new": "cand"}


def hashes(d: Path) -> dict[str, str]:
    """sha256 of every file under d."""
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def run(lock: str) -> dict[str, int]:
    """The three checks in sequence for one lock."""
    s = HERE / f"set_{lock}"
    env = build_env(ENVNAME[lock], {"PYTHONPATH": str(ROOT / "src"),
                                    "TRIAGEIQ_RECORDING_SET_DIR": str(s)})
    jobs = {
        "validate": [str(HERE / "validate.py"), str(ROOT), str(s), str(HERE / f"validate_{lock}.json")],
        "preflight": ["scripts/recording_preflight.py", "--set-dir", str(s), "--json-out",
                      str(HERE / f"preflight_{lock}.json")],
        "leakage": ["scripts/check_prompt_neighbour_leakage.py", "--set-dir", str(s), "--derived-dir",
                    r"D:\triageiq-data\derived_v2", "--raw-dir", "data/raw", "--json-out",
                    str(HERE / f"leakage_{lock}.json")],
    }
    codes = {}
    for name, args in jobs.items():
        t = time.monotonic()
        p = subprocess.run([PY[lock], "-B", *args], cwd=ROOT, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", check=False)
        (HERE / f"{name}_{lock}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, "utf-8")
        codes[name] = p.returncode
        print(lock, name, "exit", p.returncode, f"{time.monotonic() - t:.0f}s", flush=True)
    return codes


def main() -> None:
    """Copy, hash, run both locks side by side, hash again, compare."""
    ram = free_gib()
    print("free GiB", round(ram, 2))
    if ram < 8:
        raise SystemExit("STOP: less than 8 GiB free")
    before = hashes(ORIG)
    for lock in PY:
        shutil.copytree(ORIG, HERE / f"set_{lock}")
        assert hashes(HERE / f"set_{lock}") == before, "copy differs"
    with ThreadPoolExecutor(2) as pool:
        codes = dict(zip(PY, pool.map(run, PY)))
    out = {"exit_codes": codes, "free_gib_before": ram,
           "originals_unchanged": hashes(ORIG) == before,
           "copies_unchanged": {k: hashes(HERE / f"set_{k}") == before for k in PY},
           "original_hashes": before}
    v = {k: json.loads((HERE / f"validate_{k}.json").read_text("utf-8")) for k in PY}
    ids = list(v["old"]["issues"])
    assert ids == list(v["new"]["issues"])
    out["requests_differing"] = [i for i in ids
                                 if v["old"]["issues"][i]["requests"] != v["new"]["issues"][i]["requests"]]
    out["issues_with_a_request"] = {k: sum(bool(x["requests"]) for x in v[k]["issues"].values()) for k in PY}
    for name in ("preflight", "leakage"):
        d = {k: json.loads((HERE / f"{name}_{k}.json").read_text("utf-8")) for k in PY}
        for x in d.values():
            x.pop("set_dir", None)
        out[f"{name}_reports_equal"] = d["old"] == d["new"]
    (HERE / "item2_summary.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps({k: x for k, x in out.items() if k != "original_hashes"}, indent=1))


if __name__ == "__main__":
    main()
