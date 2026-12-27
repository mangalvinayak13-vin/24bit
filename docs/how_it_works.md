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

# Round 2: a better-informed HAR

Round 1 asked which method is best. Round 2 asked what the best method was missing. The winner is
still a straight-line fit. It can be written out by hand:

    log(tomorrow's volatility) = a constant
        + b1 x yesterday's level + b2 x last week's level + b3 x last month's level
        + a small amount for each of the inputs below

## The inputs that stayed

- **Only the last 3 years.** Bitcoin in 2019 behaved differently from today, so old days mislead.
- **Saturday and Sunday apart.** Sunday evening is livelier than Saturday, so one shared weekend
  switch was too crude.
- **The last hours.** Was the last hour, or the last 6 hours, wilder than the day as a whole? If
  so, tomorrow probably starts wild.
- **HARQ.** A day with a few giant moves is a poor measurement of its own volatility. HARQ tells
  the model to trust such days less.
- **Aggressive buying.** The share of trading started by buyers, and how one-sided it was.
- **DVOL.** The volatility that options traders are paying for. It is a market's own forecast.
- **Open interest.** How much money sits in open futures bets, and whether it is growing.

## An example every 12 hours

The model can only learn from past examples, and there is one a day. We also let it learn from
windows that begin at noon. Every example still covers 24 hours, and the forecast is still for a
full UTC day. This gives twice the examples, but they overlap, so not twice the information.

## Why the straight line beats the neural net

The net has about 6,300 numbers to learn and only 250 to 1,700 days to learn from (DVOL starts in
2021), so it memorises. HAR has 17. Volatility also comes in calm and wild spells, which HAR's three averages describe
well. Learning from 30 other coins first (pretraining), then from Bitcoin (fine-tuning), gave the net its
best score, 0.247 against HAR's 0.227.

## How we avoid fooling ourselves

- **The keep rule.** An idea stays only if it lowers the error by 1% and helps in 3 of 4 years.
- **Placebo test.** We fed in columns of random numbers. About 1 in 70 passed the rule by luck.
- **Luck check.** If you try 100 useless ideas, the best will look good. We shuffle blocks of days
  to see how large a "best gain" luck alone would give, and compare ours with that.
- **Choosing with earlier years only.** We repeat the choosing as if it were 2022, 2023 and 2024,
  and test each choice on the year after. This shows how much of the gain is hindsight.
- **Published in time.** A number counts only from the moment it was public. Open interest comes out
  7 hours after the day ends, so we use the day before's.
- **Another coin.** The finished recipe was run on Ethereum without tuning. If round 2 had only
  found lucky patterns in Bitcoin's past, they should fail there. It still beat round 1's HAR.
- **2026 is used up.** Round 1 looked at it, and the Saturday/Sunday idea came from it. Round 2's
  2026 score is reported, but is not a clean test. The live log is.

## The range and the chance of a WILD day

We look at how wrong past forecasts were and add those errors to tomorrow's forecast. This gives
many possible outcomes. The middle 80% is the range. The share above the WILD line is the chance.

## The options challenger

Option prices show what traders expect. Three clues are read just before the day begins: is the market more
nervous about the next days than about the next month, about the next weeks than the next months, and how
much dearer is insurance against a fall than against a rise? A small straight line turns them into a
correction of HAR's forecast. It runs next to the main model, and the live log will decide between them.

## The hourly net (round 5)

The LSTM had too few days to learn from. So we built a new net and changed three things:

- **It reads hours, not days:** the last 168 hours, one by one, plus all of HAR's inputs. The part that reads
  the hours is a GRU, a simpler cousin of the LSTM.
- **It learns from 20 coins first.** Every coin is put on the same scale, so a calm day looks the same for all.
- **HAR is its teacher.** It first copies HAR's forecasts, then learns from what really happened, then gets a
  short last lesson on the coin it must forecast. The forecast is the average of 5 such nets.

To test it fairly we locked away 10 coins until the design was finished. On those coins it tied with HAR, and on
Bitcoin it lost. It ended up giving almost the same forecasts as HAR, and the hours added nothing. The short list
of clues HAR uses seems to hold most of what the recent past can say about tomorrow.

## The live log

`live.py` runs in the last 20 minutes of the UTC day and adds a line to `docs/live_log.csv`. It
never changes a line, and it refuses to save once the day has begun. This test cannot be cheated.
