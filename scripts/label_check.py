"""How often is the CALM / NORMAL / WILD label right? Uses saved forecasts, trains nothing.

Run:  python scripts/label_check.py
"""

import numpy as np
import pandas as pd

from btcvol import data, evaluate, target

LABELS = ["CALM", "NORMAL", "WILD"]


def load_forecasts(run, model, setting):
    """Forecast volatility per day from the newest run of an experiment, averaged over seeds."""
    folder = sorted((data.PROJECT_DIR / "runs").glob(f"*_{run}"))[-1]
    table = pd.read_csv(folder / "forecasts.csv", index_col="day", parse_dates=["day"])
    table = table[(table["model"] == model) & (table["setting"] == setting)]
    return np.exp(table.groupby(level="day")["log_vol"].mean())


def to_labels(vol, cutoffs):
    return pd.Series([evaluate.label(v, c) for v, c in zip(vol, cutoffs)], index=vol.index)


def report(days, title, runs):
    print(f"\n{title}")
    for name, where in runs.items():
        forecast = load_forecasts(*where)
        cutoffs = evaluate.past_cutoffs(days, forecast.index)
        said = to_labels(forecast, cutoffs)
        happened = to_labels(days.loc[forecast.index, "vol"], cutoffs)
        opposite = ((said == "CALM") & (happened == "WILD")) | ((said == "WILD") & (happened == "CALM"))
        print(f"  {name:<11} right {(said == happened).mean():.1%}   "
              f"calm/wild mixed up {opposite.mean():.1%}")
    # A lazy forecaster that always says the most common label. Any model must beat this.
    print(f"  Always {happened.mode()[0]:<4} right {happened.value_counts(normalize=True).iloc[0]:.1%}")
    # The last model in the list is the LSTM.
    table = pd.crosstab(said, happened).reindex(index=LABELS, columns=LABELS, fill_value=0)
    print("\n  LSTM: rows are what it said, columns are what happened (days)")
    print(table.rename_axis(index=None, columns=None).to_string())
    print("  When it said it, right:  " + "  ".join(f"{l} {table.loc[l, l] / table.loc[l].sum():.0%}" for l in LABELS))
    print("  When it happened, caught: " + "  ".join(f"{l} {table.loc[l, l] / table[l].sum():.0%}" for l in LABELS))


def main():
    days = target.daily_table(data.load_candles(include_locked=True))
    report(days, "2022-2025", {
        "Last value": ("baselines", "last_value", 0),
        "HAR": ("feature_4_volume", "har", 0),
        "LSTM": ("feature_3_negative_return", "lstm", 1)})
    report(days, "2026 (locked)", {
        "Last value": ("final", "last_value", 0),
        "HAR": ("final", "har", 0),
        "LSTM": ("final", "lstm", 0)})


if __name__ == "__main__":
    main()
