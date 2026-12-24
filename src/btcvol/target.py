"""Turn 5-minute prices into one volatility number per UTC day."""

import numpy as np
import pandas as pd

from btcvol.data import FIVE_MINUTES

RETURNS_PER_DAY = 288   # 24 hours x 12 five-minute steps
MIN_SHARE = 0.90        # a day needs at least 90% of its returns


def five_minute_returns(candles):
    """Log return of each candle compared with the candle exactly 5 minutes earlier.

    After a gap the return is left empty. Otherwise all the movement during an
    outage would look like one huge 5-minute jump.
    """
    returns = np.log(candles["close"]).diff()
    follows_on = candles["time"].diff() == FIVE_MINUTES
    return returns.where(follows_on)


def daily_table(candles):
    """One row per UTC day.

    vol           realised volatility (0.02 means 2%), empty if the day was dropped
    daily_return  log change from the previous close to this day's close
    volume        bitcoin traded, scaled up for missing candles like the variance
    n_returns     how many 5-minute returns the day had (288 is a full day)
    """
    day = candles["time"].dt.tz_localize(None).dt.normalize()
    returns = five_minute_returns(candles)

    squared = (returns ** 2).groupby(day)
    n_returns = squared.count()
    # If 5% of the returns are missing, the sum is about 5% too small.
    # Scaling by 288/n fixes that. Variance adds up over time, volatility does not,
    # so the scaling is done before the square root.
    variance = squared.sum() * RETURNS_PER_DAY / n_returns.where(n_returns > 0)

    n_candles = candles["volume"].groupby(day).count()
    close = candles["close"].groupby(day).last()
    table = pd.DataFrame({
        "vol": np.sqrt(variance),
        "daily_return": np.log(close).diff(),
        "volume": candles["volume"].groupby(day).sum() * RETURNS_PER_DAY / n_candles,
        "n_returns": n_returns,
    })

    enough = table["n_returns"] >= MIN_SHARE * RETURNS_PER_DAY
    table.loc[~enough, ["vol", "volume"]] = np.nan

    # Put every calendar day in the table, so that "the next row" always means
    # "the next day", even if a day had no candles at all.
    all_days = pd.date_range(table.index[0], table.index[-1], freq="D", name="day")
    table = table.reindex(all_days)
    table["n_returns"] = table["n_returns"].fillna(0).astype(int)
    return table
