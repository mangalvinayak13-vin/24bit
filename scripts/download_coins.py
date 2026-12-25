"""Download 5-minute candles of other coins, used only as extra training examples.

Run:  python scripts/download_coins.py          five large coins
      python scripts/download_coins.py --many   the 30 coins in configs/coins.txt
"""

import argparse

import pandas as pd

from btcvol import data

parser = argparse.ArgumentParser()
parser.add_argument("--many", action="store_true")
coins = data.many_coins() if parser.parse_args().many else data.OTHER_COINS
yesterday = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
for coin in coins:
    missing = data.download_all(yesterday, first_day=data.FIRST_DAY, coin=coin)
    removed = data.build_clean_file(coin)
    print(f"{coin}: removed {removed}, {len(missing)} days not available", flush=True)
