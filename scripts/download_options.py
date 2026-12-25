"""Download the option trades of each day's last hours and turn them into clues.

Run:  python scripts/download_options.py     (the first time about 5 minutes, then seconds)
"""

import pandas as pd

from btcvol import options

now = pd.Timestamp.now(tz="UTC").tz_localize(None)
last_day = now.normalize()
if now < last_day + options.WINDOW[1]:  # today's trades are not complete yet
    last_day -= pd.Timedelta(days=1)
table = options.update(last_day)
print(f"Options clues for {len(table)} days, until {last_day:%Y-%m-%d}. Days without a value:")
print(table.isna().sum().to_string())
