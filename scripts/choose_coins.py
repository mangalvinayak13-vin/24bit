"""Choose 30 coins to learn from, using only what was known at the end of 2021 (docs/rules.md, round 3).

Run:  python scripts/choose_coins.py     writes configs/coins.txt
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from btcvol import data

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOLLARS = ["USDC", "TUSD", "PAX", "BUSD", "USDS", "USDSB", "DAI", "UST", "SUSD", "EUR", "GBP", "AUD", "USDP", "FDUSD"]


def all_pairs():
    """Every pair with USDT that Binance has files for."""
    pairs, marker = [], ""
    while True:
        page = data.fetch(f"{LIST_URL}?delimiter=/&prefix=data/spot/monthly/klines/&marker={marker}").decode()
        pairs += re.findall(r"<Prefix>data/spot/monthly/klines/([A-Z0-9]+)/</Prefix>", page)
        if "<IsTruncated>true" not in page:
            return [pair for pair in pairs if pair.endswith("USDT")]
        marker = f"data/spot/monthly/klines/{pairs[-1]}/"


def money_traded(pair, month):
    """Dollars traded in a month, or 0 if the pair did not trade."""
    content = data.fetch(f"{data.BASE_URL}/monthly/klines/{pair}/1d/{pair}-1d-{month}.zip")
    if content is None:
        return 0.0
    return pd.read_csv(io.BytesIO(content), compression="zip", header=None)[7].sum()


def main():
    names = [pair for pair in all_pairs() if pair != data.COIN and pair[:-4] not in DOLLARS
             and not re.search(r"(UP|DOWN|BULL|BEAR)USDT$", pair)]
    with ThreadPoolExecutor(32) as pool:
        old = [pair for pair, money in zip(names, pool.map(lambda p: money_traded(p, "2020-01"), names)) if money > 0]
        money = pd.Series(list(pool.map(lambda p: money_traded(p, "2021-12"), old)), index=old)
    top = money.nlargest(30)
    print(f"{len(names)} pairs, {len(old)} already traded in January 2020")
    print((top / 1e9).round(2).to_string())
    (data.PROJECT_DIR / "configs" / "coins.txt").write_text("\n".join(sorted(top.index)) + "\n")


if __name__ == "__main__":
    main()
