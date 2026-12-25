"""Round 3, test 5: do the ranges hold in every year? Uses saved forecasts, trains nothing.

Run:  python scripts/better_ranges.py
"""

import numpy as np
import pandas as pd

from btcvol import evaluate, experiments


def check(name, forecasts, days):
    print(name)
    wild_from = pd.Series([cut[1] for cut in evaluate.past_cutoffs(days, forecasts.index)], index=forecasts.index)
    worst, score = {}, {}
    for method in ["monthly", "daily", "recent", "widen"]:
        result = evaluate.ranges_and_chances(forecasts, wild_from, method)
        actual = np.exp(forecasts["actual_log_vol"].loc[result.index])
        inside = (actual > result["low"]) & (actual < result["high"])
        by_year = inside.groupby(inside.index.year).mean()
        worst[method] = (by_year - 0.8).abs().max()
        score[method] = evaluate.interval_score(actual, result["low"], result["high"]).mean()
        brier = np.mean((result["wild_chance"] - (actual > wild_from.loc[result.index])) ** 2)
        # The rule from docs/rules.md: a third closer in the worst year, and not over 1% worse.
        keep = worst[method] <= worst["monthly"] * 2 / 3 and score[method] <= score["monthly"] * 1.01
        print(f"{method:<8} held {inside.mean():.1%} of {len(inside)} days, by year {by_year.round(3).to_dict()}, "
              f"score {score[method]:.4f}, WILD chance error {brier:.4f}  {'PASS' if keep else ''}")


def main():
    check("Bitcoin, used to choose", experiments.load_run("frozen_12h"), experiments.load_days())
    ether = experiments.load_run("ethereum").query("model == 'har' and setting == 0")
    check("\nEthereum, not used to choose", ether, experiments.load_days(coin="ETHUSDT"))


if __name__ == "__main__":
    main()
