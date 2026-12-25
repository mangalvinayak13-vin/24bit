"""Each day's volatility measured with steps from 1 second to 30 minutes. Used only as inputs.

What is forecast never changes: it is always the 5-minute volatility from target.py.
"""

import io
import zipfile

import numpy as np
import pandas as pd

from btcvol.data import DATA_DIR, SECONDS_DIR, parse_time

FINE_DIR = DATA_DIR / "fine"
SECONDS_PER_DAY = 86_400
STEPS = {"1s": 1, "5s": 5, "15s": 15, "30s": 30, "1m": 60, "5m": 300, "15m": 900, "30m": 1800}


def day_variance(prices, step, offset=0):
    """Variance of one day from prices `step` seconds apart. Scaled up if some are missing."""
    squared = np.diff(prices[offset::step]) ** 2
    known = np.isfinite(squared)
    if known.mean() < 0.9:
        return np.nan
    return squared[known].mean() * SECONDS_PER_DAY / step


def day_measures(prices):
    """All measures of one day. prices: 86,401 log prices, one a second, both midnights included."""
    row = {f"var_{name}": day_variance(prices, step) for name, step in STEPS.items()}
    # 5-minute steps can start at :00, :01, :02, :03 or :04. Averaging the five uses more data.
    row["var_5m_averaged"] = np.mean([day_variance(prices, 300, minute * 60) for minute in range(5)])
    # Prices bounce between the buying and the selling price, which looks like extra movement.
    # The 1-second variance is mostly that bounce, so it tells us how much of it to take away.
    row["var_corrected"] = max(row["var_5m_averaged"] - row["var_1s"] / 300, 0.1 * row["var_5m_averaged"])
    # The end of the day, measured with 1-minute steps (60 returns in the last hour, not 12).
    row["late_1h_1m"] = day_variance(prices[-3601:], 60)
    row["late_6h_1m"] = day_variance(prices[-21601:], 60)
    return row


def month_table(path):
    """Read one month of 1-second candles and measure every day in it."""
    with zipfile.ZipFile(path) as archive:
        content = archive.read(archive.namelist()[0])
    candles = pd.read_csv(io.BytesIO(content), header=None, usecols=[0, 4], names=["time", "close"],
                          dtype={"close": "float64"})
    # A candle's closing price is the price one second after its start.
    times = parse_time(candles["time"]).dt.tz_localize(None) + pd.Timedelta(seconds=1)
    first = times.iloc[0].normalize()
    n_days = first.days_in_month
    seconds = ((times - first) // pd.Timedelta(seconds=1)).to_numpy()
    log_price = np.full(n_days * SECONDS_PER_DAY + 1, np.nan)  # missing seconds stay empty
    inside = (seconds >= 0) & (seconds < len(log_price))
    log_price[seconds[inside]] = np.log(candles["close"].to_numpy()[inside])
    rows = [day_measures(log_price[d * SECONDS_PER_DAY:(d + 1) * SECONDS_PER_DAY + 1]) for d in range(n_days)]
    return pd.DataFrame(rows, index=pd.date_range(first, periods=n_days, name="day"))


def build_month(path):
    """Measure one month once and keep the small result."""
    out = FINE_DIR / f"{path.stem}.csv"
    if not out.exists():
        FINE_DIR.mkdir(parents=True, exist_ok=True)
        month_table(path).to_csv(out)
    return path.stem


def add_fine(days):
    """Add the fine measures to the daily table."""
    parts = [pd.read_csv(path, index_col="day", parse_dates=["day"]) for path in sorted(FINE_DIR.glob("*.csv"))]
    return days.join(pd.concat(parts))
