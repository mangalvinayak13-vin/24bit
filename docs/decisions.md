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

## Stage 2: simple rivals (2022-2025, 1,459 days)

| Method | Best setting | QLIKE | RMSE |
|---|---|---|---|
| Last value | none | 0.4268 | 0.4371 |
| GARCH(1,1) | all past data, Student-t | 0.4060 | 0.4348 |
| EWMA | decay 0.5 | 0.3978 | 0.4088 |
| HAR | all past data, average the volatility, then log | 0.3420 | 0.3761 |

- **GARCH is written by hand** in about 30 lines. A test makes fake data with known numbers and
  checks that our code finds them again.

## Stage 3: LSTM

- **Settings chosen:** hidden 32, learning speed 0.003, 40 epochs. QLIKE 0.3019. This was the
  largest and longest-trained of the 10 settings, so an even bigger one might do better. We
  stopped at 10 because that is the limit for every method.
- **It beat HAR by 12% on volatility alone, so we looked for a leak** (`scripts/leak_check.py`).
  Spoiling the future did not change any forecast. When days were mixed up inside each week,
  the lead almost vanished (0.3727 against 0.3754). The LSTM had learned that weekends are
  calmer, which plain HAR cannot see.

| Feature added | HAR QLIKE | HAR decision | LSTM QLIKE | LSTM decision |
|---|---|---|---|---|
| none | 0.3420 | | 0.3019 | |
| weekend | 0.3004 | keep, 4 of 4 years | 0.2845 | keep, 5 of 5 seeds |
| daily return | 0.3001 | keep, 3 of 4 years | 0.2914 | drop, 1 of 5 seeds |
| negative return | 0.2909 | keep, 4 of 4 years | 0.2780 | keep, 4 of 5 seeds |
| volume | 0.2899 | keep, 4 of 4 years | 0.2944 | drop, 0 of 5 seeds |

- Daily return only just passed for HAR, with a tiny gain. The rule says keep, so it was kept.
- **Going into the final run:** HAR with all four features (0.2899) against the LSTM with
  weekend and negative return (0.2780).
