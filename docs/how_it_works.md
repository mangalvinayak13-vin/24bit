# How 24bit works

## Stage 1: from prices to volatility

**Data.** Binance publishes BTCUSDT prices as 5-minute candles. `data.py` downloads them and
checks each file against Binance's published fingerprint, so a damaged download is caught.

**Two kinds of timestamp.** Before 2025 the times are in milliseconds, afterwards in
microseconds. The code looks at the size of the number to tell which is which.

**Cleaning.** Repeated candles and candles with no trading are removed. Missing prices are
left missing. An invented price would create a fake return.

**Realised volatility.** For each UTC day:

1. Take the log return of every 5-minute step.
2. Square them, so that ups and downs both count as movement.
3. Add them up. This is the day's variance.
4. Take the square root. This is the day's volatility.

A volatility of 0.025 means a typical daily move of about 2.5%.

**Missing candles.** If a day has 280 of its 288 returns, the variance is multiplied by
288/280. Days with under 90% of their returns are dropped.

**Gaps.** No return is computed across a gap, because hours of movement would look like one
giant 5-minute jump.
