"""Small files to try the dashboard's "Upload engine data" page with, in samples/:  python -m scripts.make_samples

Only training files are read. The engines are hold-out engines of the seed-0 split, which no served model was fitted or
calibrated on, each cut part-way through its life so that there is a remaining life to estimate.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.data import COLS, raw_dir, read_upload, split_engines      # noqa: E402
from pdm.features import SENSORS                                    # noqa: E402

OUT = ROOT / "samples"
CUTS = (0.4, 0.75, 0.93)        # share of each engine's life that is kept: early, late, close to failure
SAMPLES = {                     # file -> (set, what it shows)
    "fd001_one_condition.csv": ("FD001", "CSV with a header, one operating condition"),
    "fd003_one_condition.txt": ("FD003", "NASA text format, one operating condition, two fault types"),
    "fd004_several_conditions.txt": ("FD004", "NASA text format, six operating conditions, two fault types"),
}


def cut_engines(name: str):
    """The lines of three hold-out engines of one training file up to their cuts, and (engine, kept, life) of each."""
    lines = (raw_dir() / f"train_{name}.txt").read_text(encoding="utf-8").splitlines()
    keys = [tuple(int(v) for v in line.split()[:2]) for line in lines]        # (engine, cycle) of each line
    life = Counter(engine for engine, _ in keys)                              # run to failure: life = last cycle
    held = split_engines(life, seed=0)[2]
    chosen = sorted((int(e) for e in held), key=lambda e: (life[e], e))[:len(CUTS)]    # the shortest: small files
    keep = {e: round(life[e] * share) for e, share in zip(chosen, CUTS)}
    return ([line for line, (e, c) in zip(lines, keys) if c <= keep.get(e, 0)],
            [(e, keep[e], life[e]) for e in chosen])


def main():
    OUT.mkdir(exist_ok=True)
    notes = ["# Files to try the upload page with", "",
             "Made by `python -m scripts.make_samples` from training engines only (seed-0 hold-out engines), cut part-way "
             "through life. The true remaining life at the last record is given to compare with the estimate.", ""]
    for file, (name, shows) in SAMPLES.items():
        lines, engines = cut_engines(name)
        if file.endswith(".csv"):
            df = read_upload("\n".join(lines).encode())
            text = df[COLS[:5] + SENSORS].to_csv(index=False, lineterminator="\n")
        else:
            text = "".join(line.rstrip() + "\n" for line in lines)
        (OUT / file).write_text(text, encoding="utf-8", newline="\n")
        each = "; ".join(f"engine {e}: cycles 1-{kept}, {life - kept} left" for e, kept, life in engines)
        notes.append(f"- `{file}` ({shows}): {each}.")
        print(f"{file}: {len(lines)} records; {each}")
    (OUT / "README.md").write_text("\n".join(notes) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
