"""Download NASA C-MAPSS and extract FD001 into data/raw.

Source: NASA Prognostics Center of Excellence data repository (legacy open-data mirror).
The data is NOT redistributed in this repository (no explicit open licence); run this script instead.
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
WANTED = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main(url: str = URL) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if all((OUT / w).exists() for w in WANTED):
        print("FD001 already present in", OUT)
        return 0
    local = OUT / "CMAPSSData.zip"
    if local.exists():
        blob = local.read_bytes()
    else:
        print("Downloading", url)
        blob = urllib.request.urlopen(url, timeout=120).read()
    print("zip sha256:", hashlib.sha256(blob).hexdigest(), f"({len(blob)/1e6:.1f} MB)")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for w in WANTED:
            (OUT / w).write_bytes(z.read(w))
            print("extracted", w)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
