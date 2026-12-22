"""Fetch A-Mem's memory layer, the exact file its paper evaluated (AMEM.json), once. Refuses any other bytes."""

import hashlib
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = json.loads((HERE / "AMEM.json").read_text())
TARGET = Path.home() / ".cache" / "lsrep" / "amem" / PIN["file"]


def fetch():
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == PIN["sha256"]:
        return TARGET
    repo = PIN["repository"].removeprefix("https://github.com/")
    url = f"https://raw.githubusercontent.com/{repo}/{PIN['commit']}/{PIN['file']}"
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != PIN["sha256"]:
        raise ValueError(f"{url}: not the pinned bytes (sha256 {PIN['sha256'][:12]}...)")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(raw)
    return TARGET

