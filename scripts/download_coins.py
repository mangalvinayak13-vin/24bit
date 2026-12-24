"""Download 5-minute candles of five other large coins, used only as extra training examples.

Run:  python scripts/download_coins.py
"""

import pandas as pd

from btcvol import data

yesterday = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
for coin in data.OTHER_COINS:
    missing = data.download_all(yesterday, first_day=data.FIRST_DAY, coin=coin)
    removed = data.build_clean_file(coin)
    print(f"{coin}: removed {removed}, days not available: {missing or 'none'}", flush=True)
