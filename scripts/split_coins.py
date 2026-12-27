"""Split the 30 coins into 20 to design with and 10 that stay unseen (docs/rules.md, round 5).

Run:  python scripts/split_coins.py     writes configs/coins_design.txt and configs/coins_unseen.txt
"""

import pandas as pd

from btcvol import data, hourly

last_days = {coin: pd.Timestamp(pd.read_csv(data.clean_file(coin), usecols=["time"])["time"].iloc[-1][:10])
             for coin in data.many_coins()}
for name, coins in zip(["design", "unseen"], hourly.split_coins(last_days)):
    (data.PROJECT_DIR / "configs" / f"coins_{name}.txt").write_text("\n".join(coins) + "\n")
    print(f"{name}: {' '.join(coins)}")
