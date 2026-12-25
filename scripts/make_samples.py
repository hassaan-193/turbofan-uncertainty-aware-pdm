"""Small files to try the dashboard's "Upload engine data" page with, in samples/:  python -m scripts.make_samples

Only training files are read. In each set the engines are the three of median life among the hold-out engines of the
seed-0 split (Bundle.split["holdout"]), which the seed-0 model was not fitted or calibrated on: typical engines, chosen
by their life alone and never by what a model says about them. Each is cut part-way through its life, so that there is a
remaining life to estimate.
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
    """The lines of three typical hold-out engines of one training file up to their cuts, and (engine, kept, life)."""
    lines = (raw_dir() / f"train_{name}.txt").read_text(encoding="utf-8").splitlines()
    keys = [tuple(int(v) for v in line.split()[:2]) for line in lines]        # (engine, cycle) of each line
    life = Counter(engine for engine, _ in keys)                              # run to failure: life = last cycle
    held = sorted((int(e) for e in split_engines(life, seed=0)[2]), key=lambda e: (life[e], e))
    first = (len(held) - len(CUTS)) // 2                                      # the middle of the order by life
    chosen = held[first:first + len(CUTS)]
    keep = {e: round(life[e] * share) for e, share in zip(chosen, CUTS)}
    return ([line for line, (e, c) in zip(lines, keys) if c <= keep.get(e, 0)],
            [(e, keep[e], life[e]) for e in chosen])


def main():
    OUT.mkdir(exist_ok=True)
    notes = ["# Files to try the upload page with", "",
             "Made by `python -m scripts.make_samples` from training engines only. In each set these are the three "
             "engines of median life among the hold-out engines of the seed-0 split, which the seed-0 model was not "
             "fitted or calibrated on. They are chosen by their life alone, never by what a model says about them, and "
             "each is cut part-way through its life. The true remaining life at the last record is given to compare "
             "with the estimate; estimates stop at 125 cycles, shown as \"125 or more\".", "",
             "No fault was added to these files. The sensor checks can still raise a false alarm (a healthy sensor "
             "reported as biased, stuck or spiking, which can even withhold the RUL), and a 90 % interval can miss the "
             "true value.", "",
             "The upload page is shown to the data engineer. With the model set to Automatic, a file with one "
             "operating condition is scored by the FD003 model when it is installed (FD001 and FD003 share that "
             "condition); choose FD001 in the list to use the FD001 model.", ""]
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
