"""Turn the 1-second candles into a few volatility measures per day.

Run:  python scripts/download_seconds.py     (first)
      python scripts/measure_seconds.py
"""

from concurrent.futures import ProcessPoolExecutor

from btcvol import data, fine

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:  # each month needs about 1 GB of memory
        months = list(pool.map(fine.build_month, sorted(data.SECONDS_DIR.glob("*.zip"))))
    print(f"{len(months)} months measured")
