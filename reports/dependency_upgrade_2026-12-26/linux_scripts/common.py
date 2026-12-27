"""Host-side helpers (stdlib only): docker flags and the free-RAM gate."""

from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path

SCRATCH = Path(r"C:\Users\gaura\AppData\Local\Temp\claude\triage-iq\20261226\linuximg")
OUT = SCRATCH / "out"
SCRIPTS = SCRATCH / "scripts"
MIN_FREE_KIB = 8 * 1024 * 1024
ENV_FLAGS = [
    "ENVIRONMENT=prod",
    "TRIAGE_CLEAN_REQUEST_BODY=1",
    "TRIAGE_VSCODE_CLASSIFIER=family_v2",
    "TRIAGE_K8S_INDEX=v2",
    "TRIAGE_RESOLUTION_EVIDENCE=1",
    "GROQ_API_KEY=dummy-not-a-real-key",
]


def env_args() -> list[str]:
    """-e arguments for the five production flags and the dummy key."""
    return [a for flag in ENV_FLAGS for a in ("-e", flag)]


def docker(*args: str, stdin: str | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    """Run a docker CLI command and capture its output as text."""
    return subprocess.run(
        ["docker", *args], input=stdin, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def wait_ram(label: str, budget_s: float = 3600) -> int:
    """Block until free physical RAM >= 8 GiB; record every reading; raise after budget_s."""
    start = time.monotonic()
    while True:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
            capture_output=True, text=True, timeout=60,
        )
        free = int(res.stdout.strip())
        ok = free >= MIN_FREE_KIB
        line = (f"{datetime.now().astimezone().isoformat(timespec='seconds')} label={label} "
                f"free_kib={free} ok={'yes' if ok else 'no'}")
        with open(SCRATCH / "ram_readings.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)
        if ok:
            return free
        if time.monotonic() - start > budget_s:
            raise SystemExit(f"STOP: free RAM stayed below 8 GiB for {budget_s:.0f}s ({label})")
        time.sleep(30)
