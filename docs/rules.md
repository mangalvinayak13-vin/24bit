# Rules, written before any model was run

## The question
Can a small neural net (an LSTM) forecast tomorrow's Bitcoin volatility better than simple methods?

## What is forecast
The log of the next UTC day's realised volatility, using only what is known when today ends.

## The methods
1. Last value: tomorrow = today
2. EWMA: an average that gives recent days more weight
3. GARCH(1,1): the classic volatility model, using daily returns
4. HAR: a linear fit on 1-day, 7-day and 30-day average volatility
5. LSTM: a small neural net reading the past 30 days

## How they are scored
- **Main score: QLIKE on variance, lower is better.** With r = actual variance / forecast
  variance, the day's score is r - log(r) - 1. It is 0 for a perfect forecast and punishes
  forecasts that are too low more than ones that are too high.
- **Second score: RMSE** of the log-volatility forecast.
- **Bias correction, the same for all methods.** Turning a log forecast into a variance gives
  numbers that are too low on average. We shift the log forecast by its average training
  error, then multiply the variance by the average of exp(2 x remaining error). Both numbers
  come from training days only.

## How the test works
- Train on the past, forecast one month, move forward a month, repeat.
- 2022-2025 forecasts are used to choose settings and features.
- **2026 onwards is locked.** It is run once, after every choice is made.
- All methods are scored on exactly the same days. A day is used if it and the day before
  have a volatility, and at least 5 of the past 7 and 24 of the past 30 days do.
- Averages skip missing days. The LSTM needs 30 inputs, so a missing input day repeats the
  last known value. This is never done for a day being scored.

## Fair tuning
- Every method sees the same data and may try at most 10 settings.
- The LSTM uses seeds 0 to 4. Its score is the average of the 5 seeds' scores.
- The setting with the lowest 2022-2025 QLIKE wins.

## Extra features
- Tried one at a time, in this order: target day is a weekend, daily return, negative return,
  volume (compared with its own past 30-day average).
- A kept feature stays in while the next one is tried.
- LSTM: keep it if QLIKE falls for at least 4 of 5 seeds, each compared with itself.
- HAR gets the same features. It has no seeds, so keep a feature if QLIKE falls over
  2022-2025 as a whole and in at least 3 of the 4 years.

## The verdict
- The LSTM beats HAR only if its QLIKE on 2026 is lower. Otherwise HAR is what 24bit uses.
- We also report a 95% range for the difference, by resampling 20-day blocks. If the range
  includes zero, we say the difference could be luck.
- If any model beats HAR by more than 15% in QLIKE, look for a leak before believing it.
- Every result is reported, including the bad ones.
