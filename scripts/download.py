"""Download the candles, clean them, and report what is missing.

Run:  python scripts/download.py
"""

import pandas as pd

from btcvol import data, target

yesterday = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
print(f"Downloading {data.COIN} 5-minute candles, {data.OLDEST_DAY} to {yesterday:%Y-%m-%d} ...")
not_available = data.download_all(yesterday)
removed = data.build_clean_file()

# The locked period is included here only to count candles, never to look at volatility.
candles = data.load_candles(include_locked=True, first_day=data.OLDEST_DAY)
gaps = data.find_gaps(candles)
days = target.daily_table(candles)
dropped = days.index[days["vol"].isna()]

gaps.to_csv(data.DATA_DIR / "gaps.csv", index=False)
print(f"Files not available     {not_available or 'none'}")
print(f"Clean candles           {len(candles):,}")
print(f"First / last candle     {candles['time'].iloc[0]} / {candles['time'].iloc[-1]}")
print(f"Duplicates removed      {removed['duplicates']}")
print(f"Zero-volume removed     {removed['zero_volume']}")
print(f"Gaps                    {len(gaps)} (full list in data/gaps.csv)")
print(f"Candles missing in gaps {int(gaps['missing_candles'].sum())}")
print(f"Days                    {len(days)}")
print(f"Days dropped (<90%)     {len(dropped)}")
for day in dropped:
    print(f"    {day:%Y-%m-%d}  {days.loc[day, 'n_returns']} of {target.RETURNS_PER_DAY} returns")

print("\nVolatility before the locked period, per year (daily, in %):")
open_days = days.loc[days.index < data.LOCK_DATE, "vol"].dropna() * 100
print(open_days.groupby(open_days.index.year).describe().round(2).to_string())
