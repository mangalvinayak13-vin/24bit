"""Download 1-second candles for 2019-2025 (about 8 GB). Only needed for the interval study.

Run:  python scripts/download_seconds.py
"""

from btcvol import data

missing = data.download_seconds("2019-01", "2025-12")
print(f"Months not available: {missing or 'none'}")
