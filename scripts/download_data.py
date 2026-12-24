"""Download NASA C-MAPSS and extract FD001-FD004 into data/raw.

Source: NASA Prognostics Center of Excellence data repository (legacy open-data mirror).
Nothing is done if the 12 files are there. A local data/raw/CMAPSSData.zip is used instead of downloading again.
Usage: python -m scripts.download_data [url] [output folder]
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"     # as given in README.md
WANTED = [f"{kind}_FD00{i}.txt" for i in range(1, 5) for kind in ("train", "test", "RUL")]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main(url: str = URL, out: str | Path = OUT) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if all((out / w).exists() for w in WANTED):
        print("FD001-FD004 already present in", out)
        return 0
    local = out / "CMAPSSData.zip"
    if local.exists():
        print("Using", local)
        blob = local.read_bytes()
    else:
        print("Downloading", url)
        blob = urllib.request.urlopen(url, timeout=120).read()
    digest = hashlib.sha256(blob).hexdigest()
    print("zip sha256:", digest, f"({len(blob)/1e6:.1f} MB)")
    if digest == SHA256:
        print("sha256 matches the value in README.md")
    else:
        print("WARNING: sha256 does NOT match the value in README.md, expected", SHA256)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for w in WANTED:
            (out / w).write_bytes(z.read(w))
            print("extracted", w)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
