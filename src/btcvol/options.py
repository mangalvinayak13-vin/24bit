"""What Bitcoin option prices say about the days ahead. The rules are in docs/rules.md, round 4.

Every trade on Deribit comes with its implied volatility: how much movement its price expects.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from btcvol.data import DATA_DIR, fetch

RAW_DIR = DATA_DIR / "raw_options"
DAILY_FILE = DATA_DIR / "options_daily.csv"
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
FIRST_DAY = "2024-11-21"  # the free history starts here
WINDOW = (pd.Timedelta(hours=20, minutes=40), pd.Timedelta(hours=23, minutes=40))  # time of day, UTC
COLUMNS = ["timestamp", "instrument_name", "iv", "index_price"]
MIN_TRADES = 5


def download_day(day):
    """The option trades of one day's last hours. Kept on disk, so each day is downloaded once."""
    path = RAW_DIR / f"options-{day:%Y-%m-%d}.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    start, end = [int((day + part).timestamp() * 1000) for part in WINDOW]
    if pd.Timestamp.now(tz="UTC").timestamp() * 1000 < end:
        raise ValueError(f"The last hours of {day:%Y-%m-%d} are not over.")
    trades = []
    while True:
        reply = json.loads(fetch(f"{URL}?currency=BTC&kind=option&start_timestamp={start}"
                                 f"&end_timestamp={end - 1}&count=1000&sorting=asc"))["result"]
        page = reply["trades"]
        trades += page
        if not reply["has_more"] or not page:
            break
        # Trades of the same millisecond can be split over two pages, so ask for it again.
        # If a whole page is one millisecond, move on.
        last = page[-1]["timestamp"]
        start = last if last > page[0]["timestamp"] else last + 1
    table = pd.DataFrame(trades, columns=["trade_id", *COLUMNS]).drop_duplicates("trade_id")[COLUMNS]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    table.to_csv(partial, index=False, compression="gzip")
    partial.rename(path)
    return table


def describe(trades):
    """Split names such as BTC-31JAN25-135000-C and measure how far away each option is."""
    parts = trades["instrument_name"].str.extract(r"^BTC-(\d+[A-Z]{3}\d\d)-(\d+)-([CP])$")
    # Options end at 08:00 UTC.
    ends = pd.to_datetime(parts[0], format="%d%b%y") + pd.Timedelta(hours=8)
    days_left = (ends - pd.to_datetime(trades["timestamp"], unit="ms")) / pd.Timedelta(days=1)
    iv = trades["iv"].where(trades["iv"].between(5, 300))  # outside this it is a broken value
    # 1 means: the price must move by one standard deviation, up, to reach this option.
    distance = np.log(parts[1].astype(float) / trades["index_price"]) / (iv / 100 * np.sqrt(days_left / 365))
    table = pd.DataFrame({"iv": iv, "days_left": days_left, "distance": distance, "kind": parts[2]})
    return table.dropna()


def day_clues(trades):
    """Four numbers for one day. Empty where fewer than 5 trades exist."""
    table = describe(trades)

    def middle(first, last, low, high, kind=None):
        chosen = table[table["days_left"].between(first, last) & table["distance"].between(low, high)]
        if kind:
            chosen = chosen[chosen["kind"] == kind]
        return chosen["iv"].median() if len(chosen) >= MIN_TRADES else np.nan

    fall, rise = middle(4, 45, -1.5, -0.5, "P"), middle(4, 45, 0.5, 1.5, "C")
    return {"iv_near": middle(0.5, 3.5, -0.5, 0.5),
            "iv_weeks": middle(4, 14, -0.5, 0.5),
            "iv_months": middle(45, 200, -0.5, 0.5),
            "crash_price": (fall - rise) / middle(4, 45, -0.5, 0.5)}


def update(last_day):
    """Download what is missing and rebuild the daily table. last_day is included."""
    days = pd.date_range(FIRST_DAY, last_day, freq="D")
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda day: day_clues(download_day(day)), days))
    table = pd.DataFrame(rows, index=days.rename("day"))
    table.to_csv(DAILY_FILE)
    return table


def clue_columns(days):
    """The three clues of the challenger. The row for day s is known when day s ends."""
    return pd.DataFrame({
        "near": np.log(days["iv_near"] / days["dvol"]),
        "term": np.log(days["iv_weeks"] / days["iv_months"]),
        "crash": days["crash_price"],
    }).ffill(limit=3)
