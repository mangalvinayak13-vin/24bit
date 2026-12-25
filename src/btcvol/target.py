"""Turn 5-minute prices into one volatility number per UTC day."""

import numpy as np
import pandas as pd

from btcvol.data import FIVE_MINUTES

RETURNS_PER_DAY = 288   # 24 hours x 12 five-minute steps
JUMP_SIZE = 5           # a jump is this many times the usual 5-minute move
MIN_SHARE = 0.90        # a day needs at least 90% of its returns


def five_minute_returns(candles):
    """Log return of each candle compared with the candle exactly 5 minutes earlier.

    After a gap the return is left empty. Otherwise all the movement during an
    outage would look like one huge 5-minute jump.
    """
    returns = np.log(candles["close"]).diff()
    follows_on = candles["time"].diff() == FIVE_MINUTES
    return returns.where(follows_on)


def find_jumps(returns):
    """Keep the returns that are jumps and set all others to 0.

    A jump is more than 5 times the usual size of the 24 hours before it. Multiplying neighbouring
    returns measures the usual size without letting one huge return raise it much.
    """
    neighbours = returns.abs() * returns.abs().shift(1)
    usual = np.sqrt(np.pi / 2 * neighbours.rolling(RETURNS_PER_DAY, min_periods=RETURNS_PER_DAY // 2).mean())
    return returns.where(returns.abs() > JUMP_SIZE * usual.shift(1), 0.0).where(returns.notna())


def daily_table(candles, start_hour=0):
    """One row per UTC day.

    start_hour moves the start of every day. With 6, the row for 3 May covers 3 May 06:00 to
    4 May 06:00. This gives extra training examples without any new code.

    vol           realised volatility (0.02 means 2%), empty if the day was dropped
    daily_return  log change from the previous close to this day's close
    volume        bitcoin traded, scaled up for missing candles like the variance
    n_returns     how many 5-minute returns the day had (288 is a full day)

    The rest are extra descriptions of the day, used only as inputs:
    up_var, down_var       the variance made by up-moves and by down-moves
    smooth_var             the variance without sudden jumps (bipower variation)
    quarticity             how uncertain the day's variance itself is
    last_hour_var, last_6h_var   variance of the end of the day, scaled to a full day
    fading_2h_var, ...     variance at midnight with a fading memory, scaled to a full day
    n_jumps, jump_sum, jump_squares    how many jumps, their sum, and the sum of their squares
    up_jump_fading, down_jump_fading   variance made by recent jumps, half forgotten every 24 hours
    trades                 number of trades, scaled up for missing candles
    buy_share              share of the volume where the buyer was the impatient side
    """
    clock = candles["time"].dt.tz_localize(None) - pd.Timedelta(hours=start_hour)
    day = clock.dt.normalize()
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

    scale = RETURNS_PER_DAY / n_returns.where(n_returns > 0)
    table["up_var"] = (returns.clip(lower=0) ** 2).groupby(day).sum() * scale
    table["down_var"] = (returns.clip(upper=0) ** 2).groupby(day).sum() * scale
    # A jump is one huge return between two ordinary ones. Multiplying neighbours makes a
    # single huge return count far less than squaring it does.
    neighbours = (returns.abs() * returns.abs().shift(1)).groupby(day)
    table["smooth_var"] = np.pi / 2 * neighbours.mean() * RETURNS_PER_DAY
    table["quarticity"] = (returns ** 4).groupby(day).mean() * RETURNS_PER_DAY ** 2 / 3
    hour = clock.dt.hour  # hours since the day (as defined here) began
    for name, first_hour, full in [("last_hour_var", 23, 12), ("last_6h_var", 18, 72)]:
        late = (returns ** 2).where(hour >= first_hour).groupby(day)
        # Half of the returns must be there, otherwise we say we do not know.
        table[name] = (late.mean() * RETURNS_PER_DAY).where(late.count() >= full / 2)
    # A fading memory: each step back counts a little less, and half is forgotten every so many hours.
    for hours in (2, 8, 24):
        fading = (returns ** 2).ewm(halflife=hours * 12, ignore_na=True).mean()
        table[f"fading_{hours}h_var"] = fading.groupby(day).last() * RETURNS_PER_DAY
    jumps = find_jumps(returns)
    table["n_jumps"] = (jumps != 0).where(jumps.notna()).groupby(day).sum()
    table["jump_sum"] = jumps.groupby(day).sum()
    table["jump_squares"] = (jumps ** 2).groupby(day).sum()
    for name, side in [("up", jumps.clip(lower=0)), ("down", jumps.clip(upper=0))]:
        fading = (side ** 2).ewm(halflife=RETURNS_PER_DAY, ignore_na=True).mean()
        table[f"{name}_jump_fading"] = fading.groupby(day).last() * RETURNS_PER_DAY
    table["trades"] = candles["trades"].groupby(day).sum() * RETURNS_PER_DAY / n_candles
    table["buy_share"] = candles["bought"].groupby(day).sum() / candles["volume"].groupby(day).sum()

    enough = table["n_returns"] >= MIN_SHARE * RETURNS_PER_DAY
    table.loc[~enough, table.columns.difference(["daily_return", "n_returns"])] = np.nan

    # Put every calendar day in the table, so that "the next row" always means
    # "the next day", even if a day had no candles at all.
    all_days = pd.date_range(table.index[0], table.index[-1], freq="D", name="day")
    table = table.reindex(all_days)
    table["n_returns"] = table["n_returns"].fillna(0).astype(int)
    return table
