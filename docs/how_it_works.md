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

## Stage 2: the simple rivals and the test

- **Last value:** tomorrow will be like today.
- **EWMA:** an average of all past days, where each day back counts for less.
- **GARCH(1,1):** tomorrow's variance = a constant + a part of today's squared return + a part
  of today's variance. It uses one return per day, so it sees less than the others.
- **HAR:** a straight-line fit on the average volatility of the last 1, 7 and 30 days.

**Walk-forward test.** Train on everything before January 2022 and forecast January. Then train
on everything before February and forecast February, and so on. The model never sees the
month it is forecasting while it trains.

**QLIKE.** Let r = actual variance / forecast variance. The score is r - log(r) - 1. A perfect
forecast scores 0. Saying "calm" before a storm costs more than saying "storm" before a calm.

**Bias correction.** Models forecast the log of volatility. The average of a log, turned back,
is smaller than the true average, so forecasts would be too low. We measure how much too low
on training days and multiply by that amount.

## Stage 3: the LSTM

An LSTM is a small neural net that reads days one at a time and keeps a memory. Ours reads 30
days, has a memory of 32 numbers, and outputs one number: tomorrow's log volatility. It starts
from random numbers, so we train it with 5 different seeds.

**Leak tests.** A leak is when a model accidentally sees the future. We change every candle
from some day onwards and check that forecasts up to that day stay exactly the same.

**What it learned.** With only volatility as input, the LSTM worked out that weekends are
calmer. HAR looks at averages, so it could not see this until we told it.

## Stage 4: the final answer

2026 was used once, after every choice was made and committed.

**The 95% range.** We redraw the test days at random, in blocks of 20, 5,000 times, and see how
much the LSTM's lead moves. If the range includes zero, the lead could be luck.

**The daily forecast.** `predict.py` trains the winner on all data, averages the 5 seeds and
prints a label. The cut-offs split the training days into three equal groups. It prints the
typical volatility (from the log forecast), not the higher bias-corrected one used for QLIKE.
