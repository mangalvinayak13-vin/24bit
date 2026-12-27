"""Leak test of the hourly net on real data (docs/rules.md, round 5).

Changes every price, volume, DVOL and open interest value of all coins from a day on, trains everything
again, and checks that no forecast up to and including that day moves.

Run:  python scripts/hourly_leak_test.py     uses the design in configs/hourly_net.yaml
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from btcvol import data, hourly
from hourly_tries import read_names

# One day in the middle of a month, and one 1 January, when the many-coin training is repeated.
DAYS = ["2024-08-05", "2024-01-01"]


def spoiled_coin(task):
    """Load a coin. If a day is given, everything from the start of that day on is changed."""
    name, day = task
    candles = data.load_candles(coin=name)
    if day is None:
        midnight, noon, hours = hourly.coin_tables(candles)
    else:
        day, random = pd.Timestamp(day), np.random.default_rng(0)
        late = candles["time"] >= day.tz_localize("UTC")
        for column in ["close", "volume", "trades", "bought"]:
            candles[column] = candles[column].astype(float)
            candles.loc[late, column] *= random.uniform(0.5, 2, late.sum())
        midnight, noon, hours = hourly.coin_tables(candles)
        # A row is known when its 24 hours are over. The noon row of the day before ends after `day` begins.
        for table, first in [(midnight, day), (noon, day - pd.Timedelta(days=1))]:
            for column in ["dvol", "open_interest"]:
                rows = table.index >= first
                table.loc[rows, column] *= random.uniform(0.5, 2, rows.sum())
    return {"midnight": midnight, "noon": noon, "hours": hours, "examples": hourly.make_examples(midnight, noon)}


def forecasts(day, months, design, names, wanted):
    with ProcessPoolExecutor(8) as pool:
        coins = dict(zip(names + wanted, pool.map(spoiled_coin, [(name, day) for name in names + wanted])))
    with ProcessPoolExecutor(8, initializer=hourly.share, initargs=(coins,)) as pool:
        return {"net": hourly.net_forecasts(pool, design, names, wanted, months),
                "HAR": hourly.har_forecasts(pool, wanted, months),
                "HAR on all coins": hourly.together_forecasts(pool, names, wanted, months)}


def main():
    with open(data.PROJECT_DIR / "configs" / "hourly_net.yaml") as file:
        design = yaml.safe_load(file)["design"]
    # Bitcoin and two coins are enough: every coin goes through the same code.
    names, wanted = read_names("design"), [data.COIN, "LTCUSDT", "ZECUSDT"]
    for day in DAYS:
        months = pd.period_range(pd.Timestamp(day).to_period("M") - 1, periods=3, freq="M")
        before, after = [forecasts(d, months, design, names, wanted) for d in (None, day)]
        for model in before:
            old, new = [t[model].set_index("coin", append=True)["variance"].apply(np.log) for t in (before, after)]
            change = (old - new).abs()
            early = change.index.get_level_values("day") <= day
            print(f"{day} {model:<17} up to that day: at most {change[early].max()} on {early.sum()} forecasts, "
                  f"later: up to {change[~early].max():.2f}", flush=True)
            assert change[early].max() == 0 and change[~early].max() > 0


if __name__ == "__main__":
    main()
