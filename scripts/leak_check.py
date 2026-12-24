"""Why did the LSTM beat HAR on volatility alone? A leak, or something real?

Run:  python scripts/leak_check.py     (about 5 minutes, uses 2022-2025 only)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from btcvol import data, evaluate, models, target

LSTM = {"hidden": 32, "lr": 0.003, "epochs": 40}  # best settings from configs/lstm.yaml
HAR = {"window": None, "average": "vol"}          # best settings from configs/baselines.yaml
COLUMNS = ["vol", "daily_return", "volume"]


def score(job):
    label, name, days, setting, seed = job
    result = evaluate.walk_forward(models.MODELS[name], days, setting, seed, "2022-01", "2025-12")
    return {"data": label, "model": name, "qlike": result["qlike"].mean()}


def reorder(days, order):
    """Move whole days around but keep the calendar labels in place."""
    copy = days.copy()
    copy[COLUMNS] = days[COLUMNS].to_numpy()[order]
    return copy


def main():
    days = target.daily_table(data.load_candles())

    # Test 1: spoil one day and everything after it. Its forecast must not move.
    day = pd.Timestamp("2024-03-05")
    usable = evaluate.usable_days(days)
    train_days = usable[usable < "2024-03-01"]
    forecast_days = usable[(usable >= "2024-03-01") & (usable <= day)]
    spoiled = days.copy()
    spoiled.loc[day:, COLUMNS] *= 7
    before = models.lstm(days, train_days, forecast_days, LSTM, 0)
    after = models.lstm(spoiled, train_days, forecast_days, LSTM, 0)
    print(f"Spoiling the future changes the forecast by at most {(before - after).abs().max()}")

    # Test 2: mix up the days. If the LSTM still wins, it is cheating.
    # Test 3: mix up days only inside each week. This removes the weekday pattern
    #         but keeps the calm and wild spells.
    random = np.random.default_rng(0)
    n = len(days)
    all_mixed = reorder(days, random.permutation(n))
    weeks_mixed = reorder(days, np.concatenate(
        [start + random.permutation(min(7, n - start)) for start in range(0, n, 7)]))

    jobs = []
    for label, table in [("real", days), ("all days mixed", all_mixed), ("mixed inside weeks", weeks_mixed)]:
        jobs.append((label, "har", table, HAR, 0))
        jobs += [(label, "lstm", table, LSTM, seed) for seed in range(5)]
    with ProcessPoolExecutor() as pool:
        scores = pd.DataFrame(pool.map(score, jobs))
    print("\nQLIKE (LSTM is the average of 5 seeds)")
    print(scores.groupby(["data", "model"], sort=False)["qlike"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
