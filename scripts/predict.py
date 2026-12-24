"""Forecast the next day's volatility.

Run:  python scripts/download.py     (first, to get the newest candles)
      python scripts/predict.py
"""

import pandas as pd
import yaml

from btcvol import data, evaluate, models, target

config = yaml.safe_load((data.PROJECT_DIR / "configs" / "predict.yaml").read_text())

# The final test is over, so the forecaster may now learn from every day we have.
days = target.daily_table(data.load_candles(include_locked=True))
day, vol, _, cutoffs = evaluate.forecast_tomorrow(
    models.MODELS[config["model"]], days, config["setting"], config["seeds"])

print(f"24bit | Tomorrow: {vol:.1%} volatility, {evaluate.label(vol, cutoffs)}")
print(f"Forecast for {day:%A %d %B %Y} (UTC). "
      f"CALM is below {cutoffs[0]:.1%}, WILD is above {cutoffs[1]:.1%}.")

today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
if day < today:
    print("The candles are out of date. Run python scripts/download.py first.")
