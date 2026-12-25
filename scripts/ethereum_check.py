"""Did the round 2 recipe pass on Ethereum? The rule is in docs/rules.md, round 3, test 1.

Run:  python scripts/ethereum_check.py     (after scripts/backtest.py configs/ethereum.yaml)
"""

import numpy as np
import pandas as pd
import yaml

from btcvol import data, evaluate, experiments, models

RIVALS = {"Round 1 HAR": ("har", 2), "Round 1 LSTM": ("lstm", 0), "DVOL alone": ("har", 3),
          "Last value": ("last_value", 0), "Round 2, once a day": ("har", 1)}


def compare(run):
    """Our QLIKE minus each rival's, as a whole and by year."""
    def daily(model, setting):
        rows = run[(run["model"] == model) & (run["setting"] == setting)]
        return rows.groupby(level="day")["qlike"].mean()  # the average of the seeds

    ours = daily("har", 0)
    print(f"Ours: {ours.mean():.4f} on {len(ours)} days")
    for name, key in RIVALS.items():
        rival = daily(*key)
        assert rival.index.equals(ours.index)
        difference = ours - rival
        low, high = evaluate.difference_range(difference)
        years = difference.groupby(difference.index.year).mean().map("{:+.3f}".format).to_dict()
        print(f"  {name:<20} {rival.mean():.4f}  ours minus it {difference.mean():+.4f}"
              f"  95% range {low:+.4f} to {high:+.4f}  {years}")


def leak_test(setting, day="2024-08-05"):
    """Spoil every Ethereum price, DVOL and open interest value from a day onwards."""
    day = pd.Timestamp(day)
    days = experiments.load_days(coin="ETHUSDT")
    extra = experiments.load_all_extra([setting], coin="ETHUSDT")

    def spoil(table, first):
        random = np.random.default_rng(0)
        copy = table.astype(float)
        late = copy.index >= first
        copy.loc[late] *= random.uniform(0.3, 3, (late.sum(), copy.shape[1]))
        return copy

    # The row of the day before still ends at 12:00 of this day in the 12-hour table, so spoil that too.
    spoiled = [(kind, hour, spoil(table, day - pd.Timedelta(days=1 if hour else 0))) for kind, hour, table in extra]
    month = day.to_period("M")
    before = evaluate.walk_forward(models.har, days, setting, 0, month, month, extra)["log_vol"]
    after = evaluate.walk_forward(models.har, spoil(days, day), setting, 0, month, month, spoiled)["log_vol"]
    change = (before - after).abs()
    print(f"Leak test: forecasts up to {day:%d %B %Y} change by at most {change.loc[:day].max()}, "
          f"later ones by up to {change.loc[day + pd.Timedelta(days=1):].max():.2f}")


if __name__ == "__main__":
    compare(experiments.load_run("ethereum"))
    with open(data.PROJECT_DIR / "configs" / "ethereum.yaml") as file:
        leak_test(yaml.safe_load(file)["models"]["har"]["settings"][0])
