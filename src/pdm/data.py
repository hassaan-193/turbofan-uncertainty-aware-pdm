"""C-MAPSS FD001-FD004 loading, user uploads, RUL labelling and engine-level splitting."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, ROOT

COLS = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
MAX_ROWS, MAX_ENGINES = 200_000, 1_000      # limits of one upload
MAX_MB, MAX_LINE = 50, 64 * 1024            # its size, and the characters of one line (of one record in a CSV)


def raw_dir() -> Path:
    return ROOT / CFG.data.raw_dir


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m scripts.download_data` (see README, section Data)."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    df[COLS[2:]] = df[COLS[2:]].astype(float)      # integer-valued sensors must accept NaN / fault injection
    return df


def load_set(name: str, directory: Path | None = None):
    """(train, test, rul_final) of one C-MAPSS set, "FD001" .. "FD004"."""
    d = Path(directory) if directory else raw_dir()
    train = _read(d / f"train_{name}.txt")
    test = _read(d / f"test_{name}.txt")
    rul_final = pd.read_csv(d / f"RUL_{name}.txt", header=None, names=["rul"])["rul"]
    rul_final.index = np.arange(1, len(rul_final) + 1)  # engine ids are 1-based
    return train, test, rul_final


def load_fd001(directory: Path | None = None):
    return load_set(CFG.data.dataset, directory)


def _text(source) -> str:
    limit = MAX_MB * 1024 * 1024
    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            blob = f.read(limit + 1)                    # enough to see that it is too large, and no more
    elif isinstance(source, (bytes, bytearray, memoryview)):
        blob = bytes(source)
    else:       # file object; getvalue() still holds everything if it has been read before (Streamlit reruns)
        blob = source.getvalue() if hasattr(source, "getvalue") else source.read(limit + 1)
    if len(blob) > limit:
        raise ValueError(f"the file is larger than {MAX_MB} MB: split it")
    if isinstance(blob, str):
        return blob.removeprefix("\ufeff")
    try:
        return blob.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the file is not plain UTF-8 text: upload a CSV (UTF-8) or C-MAPSS text file") from None


def _lines(stream):
    """The lines of the upload. One over MAX_LINE characters is refused before it is read out whole or split up."""
    for n, line in enumerate(iter(lambda: stream.readline(MAX_LINE + 1), ""), 1):
        if len(line) > MAX_LINE:
            raise ValueError(f"line {n} is longer than {MAX_LINE:,} characters: this is not a file of engine records")
        yield line


def _csv_rows(lines):
    """(first line number, fields) of every non-blank CSV record. A quoted value can carry a record over many lines,
    so MAX_LINE holds for the record as a whole."""
    start, size = 1, 0

    def counted():
        nonlocal size
        for line in lines:
            size += len(line)
            if size > MAX_LINE:
                raise ValueError(f"line {start} starts a record of more than {MAX_LINE:,} characters: "
                                 "check for an unmatched quote")
            yield line

    reader = csv.reader(counted())
    try:
        for row in reader:
            size = 0
            if any(c.strip() for c in row):
                yield start, row
            start = reader.line_num + 1
    except csv.Error as e:
        raise ValueError(f"line {start} is not valid CSV, check for an unmatched quote: {e}") from None


def _reject(bad, lines: list[int], col: str, rule: str) -> None:
    if bad.any():
        raise ValueError(f"line {lines[int(np.argmax(bad))]}, column {col}: {rule}")


def read_upload(source, sensors=None) -> pd.DataFrame:
    """A user's engine records as a DataFrame with columns COLS, sorted by engine_id and cycle.

    source: a path, bytes or a file object holding C-MAPSS text (26 whitespace-separated columns, no header) or a
    CSV whose header names engine_id, cycle, op1, op2, op3 and `sensors` (default: the configured ones; the other
    sensor columns are optional and are NaN when absent). Raises ValueError naming the column or line to fix.
    """
    sensors = list(sensors or CFG.data.sensors)
    stream = io.StringIO(_text(source), newline="")
    first = next((line for line in _lines(stream) if line.strip()), None)
    if first is None:
        raise ValueError("the file is empty")
    stream.seek(0)
    if "," in first:                                    # CSV with a header
        rows = _csv_rows(_lines(stream))
        names = next(rows, None)
        if names is None:                               # nothing but commas, spaces and quotes
            raise ValueError("the file is empty")
        header = [c.strip().lower() for c in names[1]]
        missing = [c for c in COLS[:5] + sensors if c not in header]
        if missing:
            raise ValueError(f"missing column(s) in the CSV header: {', '.join(missing)}")
        cols = [c for c in COLS if c in header]
        twice = [c for c in cols if header.count(c) > 1]
        if twice:
            raise ValueError(f"column(s) named twice in the CSV header: {', '.join(twice)}")
        index, width = [header.index(c) for c in cols], len(header)
        expected = f"the header has {width}"
    else:                                               # C-MAPSS text
        rows = ((n, f) for n, line in enumerate(_lines(stream), 1) if (f := line.split()))
        cols, index, width = COLS, range(len(COLS)), len(COLS)
        expected = f"C-MAPSS text has {width} (a CSV file needs commas and a header line)"

    lines, table = [], []
    for n, fields in rows:
        if len(table) == MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS:,} data rows: split the file")
        if len(fields) < width or any(c.strip() for c in fields[width:]):
            raise ValueError(f"line {n} has {len(fields)} value(s), but {expected}")
        values = []
        for col, i in zip(cols, index):
            try:
                values.append(float(fields[i]))
            except ValueError:
                if cell := fields[i].strip():
                    raise ValueError(f"line {n}, column {col}: {cell[:40]!r} is not a number") from None
                values.append(np.nan)
        lines.append(n)
        table.append(values)
    if not table:
        raise ValueError("the file has a header but no data rows")
    df = pd.DataFrame(table, columns=cols).reindex(columns=COLS)

    for c in COLS[:2]:
        whole = (df[c] >= 1) & (df[c] < 2**31) & (df[c] == df[c].round())      # blank (NaN) fails too
        _reject(~whole, lines, c, "must be a whole number, 1 or more")
    for c in COLS[2:5]:
        _reject(~np.isfinite(df[c]), lines, c, "a setting must be a finite number, not blank")
    for c in COLS[5:]:
        _reject(np.isinf(df[c]), lines, c, "a sensor value must be finite or blank")
    df = df.astype({"engine_id": "int64", "cycle": "int64"})
    repeated = df.duplicated(COLS[:2])
    if repeated.any():
        i = int(np.argmax(repeated))
        raise ValueError(f"line {lines[i]} repeats engine_id {df.engine_id[i]}, cycle {df.cycle[i]}: "
                         "each pair may appear only once")
    engines = df["engine_id"].nunique()
    if engines > MAX_ENGINES:
        raise ValueError(f"{engines:,} engines in the file, the limit is {MAX_ENGINES:,}: split the file")
    return df.sort_values(COLS[:2], ignore_index=True)


def label_train(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Run-to-failure labelling: rul = last_cycle - cycle ; rul_cap = min(rul, cap)."""
    cap = cap or CFG.data.rul_cap
    out = df.copy()
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    out["rul_cap"] = out["rul"].clip(upper=cap)
    out["life"] = last
    return out


def label_test(df: pd.DataFrame, rul_final: pd.Series, cap: int | None = None) -> pd.DataFrame:
    """Every test cycle gets a ground-truth RUL: rul_final(engine) + (last_cycle - cycle)."""
    cap = cap or CFG.data.rul_cap
    out = df.copy()
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = out["engine_id"].map(rul_final) + (last - out["cycle"])
    out["rul_cap"] = out["rul"].clip(upper=cap)
    out["life"] = last + out["engine_id"].map(rul_final)
    return out


def split_sizes(n: int) -> tuple[int, int, int]:
    """(fit, calib, holdout) engine counts for n engines: 60 / 20 / 20 % (docs/protocol.md)."""
    held = round(0.2 * n)
    return n - 2 * held, held, held


def split_engines(ids, seed: int, n_train: int | None = None, n_calib: int | None = None,
                  n_holdout: int | None = None):
    """Engine-level split: windows of one engine can never straddle two partitions."""
    ids = np.array(sorted(ids))
    fit, calib, holdout = split_sizes(len(ids))
    n_train = n_train or fit
    n_calib = n_calib or calib
    n_holdout = n_holdout or holdout
    assert n_train + n_calib + n_holdout <= len(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    tr = np.sort(perm[:n_train])
    ca = np.sort(perm[n_train:n_train + n_calib])
    ho = np.sort(perm[n_train + n_calib:n_train + n_calib + n_holdout])
    assert not (set(tr) & set(ca)) and not (set(tr) & set(ho)) and not (set(ca) & set(ho))
    return tr, ca, ho


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Official C-MAPSS evaluation points: the final observed cycle of each test engine."""
    return df.loc[df.groupby("engine_id")["cycle"].idxmax()]
