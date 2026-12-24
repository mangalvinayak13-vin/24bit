"""Are the 80% ranges and the chances of a WILD day honest? Uses saved forecasts, trains nothing.

Run:  python scripts/chances.py [run name]
"""

import sys

import numpy as np
import pandas as pd

from btcvol import evaluate, experiments


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "har_information"
    _, forecasts = experiments.load_result(name)
    if forecasts["seed"].nunique() > 1:
        forecasts = evaluate.average_forecasts([part for _, part in forecasts.groupby("seed")])
    days = experiments.load_days()
    wild_from = pd.Series([cut[1] for cut in evaluate.past_cutoffs(days, forecasts.index)], index=forecasts.index)
    result = evaluate.ranges_and_chances(forecasts, wild_from)
    actual = np.exp(forecasts["actual_log_vol"].loc[result.index])

    inside = (actual > result["low"]) & (actual < result["high"])
    print(f"{name}, {len(result)} days from {result.index[0]:%Y-%m-%d}")
    print(f"80% range held {inside.mean():.1%} of days. "
          f"Below it {(actual <= result['low']).mean():.1%}, above it {(actual >= result['high']).mean():.1%}")
    print("By year:", inside.groupby(inside.index.year).mean().round(3).to_dict())

    wild = actual > wild_from.loc[result.index]
    bins = pd.cut(result["wild_chance"], [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1], include_lowest=True)
    table = pd.DataFrame({"said": result["wild_chance"], "happened": wild}).groupby(bins, observed=True)
    print("\nChance of a WILD day")
    print(table.agg(said=("said", "mean"), happened=("happened", "mean"), days=("said", "size")).round(3).to_string())
    # Brier score: average squared error of the chance. Compare with always saying the average.
    print(f"\nBrier score {np.mean((result['wild_chance'] - wild) ** 2):.3f}, "
          f"always saying {wild.mean():.0%} would give {wild.mean() * (1 - wild.mean()):.3f}")


if __name__ == "__main__":
    main()
