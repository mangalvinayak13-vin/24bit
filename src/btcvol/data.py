"""Download and clean 5-minute BTCUSDT candles. This is the only place that loads prices."""

import hashlib
import http.client
import io
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

# The data location is set here and nowhere else.
# It is worked out from this file's position, so it works on any computer.
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_FILE = DATA_DIR / "candles.csv.gz"
SECONDS_DIR = DATA_DIR / "raw_1s"  # 1-second candles, about 90 MB a month

BASE_URL = "https://data.binance.vision/data/spot"
FIRST_DAY = "2019-01-01"
LOCK_DATE = "2026-01-01"  # data from this day on is kept for the final test
FIVE_MINUTES = pd.Timedelta(minutes=5)

# Binance files have 12 columns. We only need these.
COLUMNS = {0: "time", 4: "close", 5: "volume"}


# ---------- download ----------

def fetch(url, tries=4):
    """Return the bytes at a web address, or None if the file does not exist."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == tries - 1:
                raise
        except (OSError, http.client.HTTPException):  # connection dropped, maybe halfway
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)  # wait 1, 2, 4 seconds before trying again


def download_zip(kind, period, interval="5m", folder=None):
    """Download one zip. kind is 'monthly' or 'daily'. Returns False if not published."""
    name = f"BTCUSDT-{interval}-{period}.zip"
    path = (folder or RAW_DIR) / name
    if path.exists():
        return True  # already have it, so running the script again is quick
    url = f"{BASE_URL}/{kind}/klines/BTCUSDT/{interval}/{name}"
    content = fetch(url)
    if content is None:
        return False
    # Binance publishes a fingerprint (SHA-256) of each file.
    # If ours differs, the download was damaged.
    checksum = fetch(url + ".CHECKSUM")
    if checksum is None:
        raise ValueError(f"No checksum published for {name}")
    if hashlib.sha256(content).hexdigest() != checksum.decode().split()[0]:
        raise ValueError(f"{name} is damaged, please run the download again")
    # Write under a temporary name first, so an interrupted download never looks complete.
    partial = path.with_suffix(".part")
    partial.write_bytes(content)
    partial.rename(path)
    return True


def download_all(last_day):
    """Get every file from FIRST_DAY to last_day. Returns the days that were not available."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last_day = pd.Timestamp(last_day)
    missing = []
    for month in pd.period_range(FIRST_DAY, last_day, freq="M"):
        month_is_over = month.end_time.normalize() <= last_day
        if month_is_over and download_zip("monthly", str(month)):
            continue
        # Current month, or a month that Binance has not bundled yet: use daily files.
        for day in pd.date_range(month.start_time, min(month.end_time, last_day), freq="D"):
            if not download_zip("daily", f"{day:%Y-%m-%d}"):
                missing.append(f"{day:%Y-%m-%d}")
    return missing


def download_seconds(first_month, last_month):
    """Get the monthly 1-second files, four at a time. Returns the months not available."""
    SECONDS_DIR.mkdir(parents=True, exist_ok=True)
    months = [str(month) for month in pd.period_range(first_month, last_month, freq="M")]
    with ThreadPoolExecutor(4) as pool:
        found = pool.map(lambda month: download_zip("monthly", month, "1s", SECONDS_DIR), months)
        return [month for month, ok in zip(months, found) if not ok]


# ---------- clean ----------

def parse_time(numbers):
    """Turn Binance timestamps into UTC times.

    Binance used milliseconds until the end of 2024 and microseconds from 2025.
    Millisecond values have 13 digits and microsecond values have 16, so the size
    of the number tells us which one it is.
    """
    numbers = numbers.astype("int64")
    is_micro = numbers > 10**14
    micros = numbers.where(is_micro, numbers * 1000)
    return pd.to_datetime(micros, unit="us", utc=True)


def read_zip(path):
    """Read one Binance zip into a table with time, close and volume."""
    with zipfile.ZipFile(path) as archive:
        content = archive.read(archive.namelist()[0])
    table = pd.read_csv(io.BytesIO(content), header=None, usecols=list(COLUMNS))
    table = table.rename(columns=COLUMNS)
    table["time"] = parse_time(table["time"])
    return table


def clean_candles(candles):
    """Sort, then remove duplicates and candles in which nothing was traded.

    Missing prices are NOT filled in. Returns the clean table and what was removed.
    """
    candles = candles.sort_values("time", kind="stable")
    duplicate = candles.duplicated("time")
    unique = candles[~duplicate]
    traded = unique["volume"] > 0
    removed = {"duplicates": int(duplicate.sum()), "zero_volume": int((~traded).sum())}
    return unique[traded].reset_index(drop=True), removed


def find_gaps(candles):
    """List every place where the step between two candles is not 5 minutes."""
    step = candles["time"].diff()
    after = step[step != FIVE_MINUTES].index[1:]  # the first row never has a step
    return pd.DataFrame({
        "last_candle_before": candles["time"].loc[after - 1].to_numpy(),
        "first_candle_after": candles["time"].loc[after].to_numpy(),
        "missing_candles": (step.loc[after] / FIVE_MINUTES - 1).to_numpy(),
    })


def build_clean_file():
    """Join all raw files, clean them and save one file. Returns what was removed."""
    # A day can be in both a monthly and a daily file. The duplicate check handles that.
    raw = pd.concat([read_zip(path) for path in sorted(RAW_DIR.glob("*.zip"))])
    candles, removed = clean_candles(raw)
    candles.to_csv(CLEAN_FILE, index=False)
    return removed


# ---------- load ----------

def load_candles(include_locked=False):
    """Load the clean candles. 2026 onwards is left out unless you ask for it by name."""
    candles = pd.read_csv(CLEAN_FILE)
    candles["time"] = pd.to_datetime(candles["time"], utc=True)
    if not include_locked:
        candles = candles[candles["time"] < pd.Timestamp(LOCK_DATE, tz="UTC")]
    return candles
