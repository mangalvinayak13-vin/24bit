"""Download the outside information: DVOL, funding, open interest, VIX, dollar, US news dates.

Run:  python scripts/download_other.py
"""

import pandas as pd

from btcvol import sources

today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
starts = sources.download_other(today)
print("Source starts on")
print(starts.to_string())
for name, dates in sources.load_events().items():
    print(f"{name}: {len(dates)} dates, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")
