# Decision log

## Stage 1: data

- **No returns across gaps.** Only candles exactly 5 minutes apart make a return.
- **A return belongs to the day of its later candle.** The first return of a day starts from
  the last price of the day before, so a full day has 288 returns.
- **Scale the variance, not the volatility,** because variance adds up over time.
- **Dropped days stay in the table as empty rows,** so the next row is always the next
  calendar day.
- **2026 is hidden by default.** `load_candles()` leaves it out unless told otherwise. The
  download script counts 2026 candles and days but shows no 2026 volatility.

Result: 838,362 candles from 2019-01-01 to 2026-12-23, 0 duplicates, 56 zero-volume candles
removed, 22 gaps, 13 of 2,914 days dropped. Only one dropped day (2023-03-24) is in 2022-2025.
