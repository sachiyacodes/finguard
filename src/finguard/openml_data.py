"""Find, download and read OpenML 1597 (ULB Credit Card Fraud) with its `Time` column kept."""

from __future__ import annotations

import gzip
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

import pandas as pd

from finguard.fraud import generate_transactions

DATA_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
# scikit-learn's own cache location for that URL, so an existing scikit-learn download is reused.
CACHE_PATH = Path("scikit_learn_data/openml/openml.org/data/v1/download/1673544/creditcard.arff.gz")
EXPECTED_ROWS = 284_807

HELP = f"""Other ways to run:
  1. Download the file in a browser from {DATA_URL}
     and pass it with --data PATH (.arff, .arff.gz or .csv).
  2. Run "python scripts/run_openml_1597_v2.py --demo" to try the code on synthetic data, no download."""


class DataError(RuntimeError):
    """The dataset could not be downloaded or read. The message says what to do next."""


def default_cache_path() -> Path:
    return Path.home() / CACHE_PATH


def _is_gzip(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if _is_gzip(path) else path.open("r", encoding="utf-8")


def _arff_header(path: Path) -> tuple[list[str], int]:
    """Return the column names and the number of lines before the data rows."""
    cols: list[str] = []
    with _open_text(path) as fh:
        for i, line in enumerate(fh):
            s = line.strip()
            if s.lower().startswith("@attribute"):
                cols.append(s.split()[1].strip("'\""))
            elif s.lower().startswith("@data"):
                return cols, i + 1
    raise DataError(f"{path} is not a complete ARFF file (no @DATA line).")


def download(dest: Path, url: str = DATA_URL, timeout: float = 60.0) -> Path:
    """Download the ARFF file to `dest`, gzip-compressed. `dest` only appears once the file is complete."""
    print(f"Downloading OpenML 1597 (a large file)\n  from {url}\n  to   {dest}", file=sys.stderr)
    raw = packed = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        raw = Path(raw_name)
        request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=timeout) as response:
            shutil.copyfileobj(response, out)
            expected = response.headers.get("Content-Length")
            if expected is not None and out.tell() != int(expected):
                raise DataError(f"the connection closed early ({out.tell()} of {expected} bytes)")

        ready = raw
        if not _is_gzip(raw):
            packed = raw.with_suffix(".gz.part")
            with raw.open("rb") as src, gzip.open(packed, "wb") as dst:
                shutil.copyfileobj(src, dst)
            ready = packed
        cols, _ = _arff_header(ready)
        if not {"Time", "Class"} <= set(cols):
            raise DataError("the file has no Time and Class columns")
        os.replace(ready, dest)
    except (OSError, EOFError, HTTPException, UnicodeDecodeError, DataError) as exc:
        raise DataError(f"Could not download OpenML 1597 from {url}\nReason: {exc}\n\n{HELP}") from exc
    finally:
        for leftover in (raw, packed):
            if leftover is not None:
                leftover.unlink(missing_ok=True)
    return dest


def read_transactions(path: Path) -> pd.DataFrame:
    """Read an ARFF (.arff or .arff.gz) or headed CSV copy of the dataset and add `is_fraud`."""
    try:
        if path.name.lower().endswith((".csv", ".csv.gz")):
            df = pd.read_csv(path)
        else:
            cols, data_start = _arff_header(path)
            df = pd.read_csv(path, skiprows=data_start, header=None, names=cols,
                             compression="gzip" if _is_gzip(path) else None)
        missing = {"Time", "Class"} - set(df.columns)
        if missing:
            raise DataError(f"missing column(s): {', '.join(sorted(missing))}")
        df["Class"] = df["Class"].astype(str).str.strip("'\"")
        df["is_fraud"] = pd.to_numeric(df["Class"], errors="coerce").astype(int)
    except (OSError, EOFError, ValueError, DataError) as exc:
        raise DataError(
            f"Could not read {path}\nReason: {exc}\n"
            f"If this is an earlier download, delete it and run again.\n\n{HELP}"
        ) from exc
    if len(df) != EXPECTED_ROWS:
        print(f"Warning: {path} has {len(df):,} rows, not {EXPECTED_ROWS:,}. "
              "Results will not match the published ones.", file=sys.stderr)
    return df


def load_openml_1597(data: Path | None = None) -> pd.DataFrame:
    """Use `data` if given, else the scikit-learn cache, else download into that cache."""
    if data is not None:
        if not data.is_file():
            raise DataError(f"No file at {data}\n\n{HELP}")
        return read_transactions(data)
    cache = default_cache_path()
    return read_transactions(cache if cache.is_file() else download(cache))


def synthetic_transactions(n: int = 30_000, seed: int = 42) -> pd.DataFrame:
    """Made-up transactions with the column names the scripts expect. Not real, and not OpenML 1597."""
    df = generate_transactions(n=n, fraud_rate=0.005, seed=seed)
    df = df.drop(columns=["log_amount", "hour_of_day"]).rename(columns={"time_sec": "Time", "amount": "Amount"})
    df = df.rename(columns={f"v{i}": f"V{i}" for i in range(1, 9)})
    df["Class"] = df["is_fraud"].astype(str)
    return df
