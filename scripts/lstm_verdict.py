"""Round 3: does any use of the LSTM beat the final HAR? The rule is in docs/rules.md, tests 3 and 4.

Run:  python scripts/lstm_verdict.py     (after lstm_fairer, lstm_corrects_har and lstm_30_coins)
"""

import pandas as pd

from btcvol import evaluate, experiments


def show(name, rival, har):
    """rival: forecasts with the columns seed and qlike. HAR has no seeds, so it is the same for all."""
    seeds = rival["seed"].unique()
    copies = pd.concat([har.assign(seed=seed) for seed in seeds])
    by_seed, reason = evaluate.keep_idea(copies, rival)
    difference = rival.groupby(level="day")["qlike"].mean() - har["qlike"]
    years = int((difference.groupby(difference.index.year).mean() < 0).sum())
    low, high = evaluate.difference_range(difference)
    wins = by_seed and years >= 3
    print(f"{'WINS' if wins else 'no  '}  {name:<34} {reason}, {years} of 4 years, 95% range {low:+.4f} to {high:+.4f}")


def main():
    har = experiments.load_run("frozen_12h")
    runs = {"LSTM of test 3": experiments.load_result("lstm_fairer")[1],
            "LSTM that corrects HAR": experiments.load_run("lstm_corrects_har")}
    coins = experiments.load_run("lstm_30_coins")
    runs["30 coins, then Bitcoin alone"] = coins[coins["setting"] == 1]
    runs["30 coins, never Bitcoin alone"] = coins[coins["setting"] == 2]
    for name, run in runs.items():
        show(name, run, har)
    alone = {name: run for name, run in runs.items() if "corrects" not in name}
    best = min(alone, key=lambda name: alone[name]["qlike"].mean())
    mixed = pd.concat([evaluate.average_forecasts([har, part]).assign(seed=seed)
                       for seed, part in alone[best].groupby("seed")])
    show(f"Average of HAR and {best}", mixed, har)


if __name__ == "__main__":
    main()
