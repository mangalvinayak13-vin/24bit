"""Download Ethereum's own DVOL and open interest, for the Ethereum test and one round 3 idea.

Run:  python scripts/download_eth.py     (scripts/download_coins.py gets its prices)
"""

import pandas as pd

from btcvol import sources

today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
interest = sources.download_eth(today)
print(f"Open interest: {interest.count()} days of {len(interest)}, from {interest.first_valid_index():%Y-%m-%d}")
