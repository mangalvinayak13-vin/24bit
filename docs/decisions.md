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

## Stage 4: the locked data (2026-01-01 to 2026-12-23, 357 days, run once)

| Method | QLIKE | RMSE |
|---|---|---|
| Last value | 0.3507 | 0.4316 |
| GARCH(1,1) | 0.3488 | 0.4146 |
| EWMA | 0.2951 | 0.4061 |
| HAR, volatility only | 0.2534 | 0.3707 |
| HAR + 4 features | 0.2057 | 0.3116 |
| LSTM + 2 features (average of 5 seeds) | 0.1800 | 0.2733 |

- **Verdict:** the LSTM beat HAR, by 0.0257 QLIKE (12%). All 5 seeds beat it.
- **But it could be luck.** The 95% range is -0.0524 to +0.0058, which includes zero. In
  2022-2025 the lead was 0.0119 with a range of -0.0263 to +0.0055.
- The leak test was repeated on the exact final models with real 2026 data. It passed.
- **Where the lead comes from:** mostly Saturdays. Saturday is calmer than Sunday, but HAR has
  one weekend switch for both. The LSTM was better on 55% of days, so it is not ahead every day.
- **Not done, on purpose:** giving HAR separate Saturday and Sunday switches. That might close
  the gap, but the idea came from looking at 2026, so 2026 can no longer test it fairly. It
  needs new data from 2027.
- The LSTM drives `predict.py`, as the rules say.

## After the final run: is the label right? (`scripts/label_check.py`)

Measured on the saved forecasts. No model or choice was changed. Cut-offs use only days
before each month.

| Label is right | 2022-2025 | 2026 |
|---|---|---|
| Always say CALM | 52.6% | 47.1% |
| Last value | 61.8% | 66.7% |
| HAR + 4 features | 68.3% | 70.6% |
| LSTM + 2 features | 69.7% | 74.8% |

- CALM and WILD were mixed up on under 1% of days in 2026.
- **Weak spot:** the LSTM caught 64% of WILD days in 2026, but only 38% in 2022-2025.

---

# Round 2

All scores are QLIKE on the same 1,459 days of 2022-2025. Lower is better. An idea is kept only if
it improves QLIKE by at least 1% and helps in 3 of 4 years, or for 4 of 5 seeds (`docs/rules.md`).

## Step 1: a stronger HAR

**Settings (24 tried):** learning from only the last 3 years is best, 0.2899 to 0.2818. Old
Bitcoin behaves differently from today's.

| Idea | HAR before -> after | Years better | Decision |
|---|---|---|---|
| Saturday and Sunday apart | 0.2818 -> 0.2671 | 4 of 4 | **keep** |
| weekday-adjusted volatility | 0.2671 -> 0.2649 | 3 | drop, under 1% |
| US holidays | 0.2671 -> 0.2662 | 3 | drop, under 1% |
| up and down moves apart | 0.2671 -> 0.2695 | 0 | drop |
| jumps | 0.2671 -> 0.2652 | 2 | drop |
| last hours of the day | 0.2671 -> 0.2458 | 4 | **keep** |
| HARQ | 0.2458 -> 0.2429 | 3 | **keep** |
| number of trades | 0.2429 -> 0.2434 | 1 | drop |
| share of aggressive buying | 0.2429 -> 0.2398 | 3 | **keep** |
| 90-day memory | 0.2398 -> 0.2396 | 2 | drop |
| fit on QLIKE directly | 0.2398 -> 0.2411 | 1 | drop |
| fading memory, next to the last hours | 0.2398 -> 0.2401 | 1 | drop |
| fading memory, in place of them | 0.2398 -> 0.2431 | 1 | drop |

**Placebo:** 400 columns of random numbers went through the same rule. 4 of 200 unrelated and 2 of
200 slow-moving ones passed, and the luckiest "gained" 2.7%. So gains of 5% and 8% are not luck of
this kind, but a gain of 1-2% on its own could be.

## Step 2: information from outside

| Idea | HAR before -> after | Years better | Decision |
|---|---|---|---|
| DVOL (options market) | 0.2398 -> 0.2317 | 3 of 4 | **keep** |
| funding rate | 0.2317 -> 0.2315 | 2 | drop |
| open interest | 0.2317 -> 0.2290 | 4 | **keep** |
| US inflation and rate dates | 0.2290 -> 0.2283 | 2 | drop |
| VIX | 0.2290 -> 0.2298 | 2 | drop |
| US dollar | 0.2290 -> 0.2286 | 2 | drop |

- **Open interest was tested three times, and only the last counts.** First we used the same day's
  value, but its file is published 7 hours after the day ends, so a real forecast could not have
  had it (0.2257). Then we used it one day late (0.2282). Then the code review found that many of
  Binance's files are not in time order, so we often picked the wrong reading. Fixed: 0.2290.
- The US statistics office blocks automated downloads, so inflation dates come from the St. Louis
  Fed's archive. The Fed's own site blocks Python, so its planned meeting dates are kept in
  `configs/us_rate_dates.txt`.

## Step 3: more to learn from

| Idea | HAR | Decision |
|---|---|---|
| history from August 2017 | 0.2395 -> 0.2529 | drop |
| the same, fading over 2 years | 0.2395 -> 0.2454 | drop |
| five other coins as well | 0.2290 -> 0.2437 | drop, worse in all 4 years |

**Shorter training intervals.** Every example still forecasts the next 24 hours. Only its starting
time changes. "Same steps" is the once-a-day LSTM with the same amount of training.

| Example every | Examples a year | HAR | LSTM | LSTM once a day, same steps |
|---|---|---|---|---|
| 24 hours | 365 | 0.2290 | 0.2783 | |
| 12 hours | 730 | **0.2259, keep** | 0.3125 | 0.3677 |
| 6 hours | 1,460 | 0.2247, drop | 0.4114 | 0.5868 |
| 3 hours | 2,920 | 0.2261, drop | 0.5687 | 0.6556 |
| 1 hour | 8,760 | 0.2262, drop | 0.6058 | 0.5721 |

- 6, 3 and 1 hours are compared with 12 hours, because that was kept.
- The examples overlap. Two that start 1 hour apart share 23 of their 24 hours, so 24 times the
  examples is not 24 times the information. HAR gains almost nothing after 12 hours.
- For the LSTM every shorter interval is much worse. From 12 to 3 hours, new examples hurt less
  than the same amount of extra training on the old ones. At 1 hour even that is gone. Both ways
  the net trains too long and memorises.

## Step 4: other models

- **Boosted trees (30 settings):** 0.2556 on their own. When they start from HAR's forecast, the
  more they learn the worse it gets. The best (0.2311) is worse than HAR alone (0.2290). Drop.
- **Bias from earlier unseen months:** HAR 0.2282 -> 0.2315, trees and the round 1 LSTM also worse.
  Drop. (Measured before the open interest fix.)
- **The LSTM:** see below.

### The LSTM

**New inputs, one at a time** (start 0.2780). All dropped, and most made it clearly worse:

| Input | Change | | Input | Change |
|---|---|---|---|---|
| Saturday/Sunday | +3.3% | | aggressive buying | +9.2% |
| holidays | +4.8% | | DVOL | +15.0% |
| up/down moves | +2.7% | | funding rate | -0.9% |
| jumps | +4.1% | | open interest | +13.5% |
| last hours | +10.9% | | inflation/rate dates | +9.8% |
| HARQ | +6.8% | | VIX | +7.1% |
| trades | +4.1% | | US dollar | +6.1% |

With 40 rounds of training, each extra input gives the net more to memorise.

**Other changes:**

| Idea | QLIKE | Decision |
|---|---|---|
| only the last 3 years | 0.2780 -> 0.2751 | keep |
| five other coins | 0.2751 -> 0.3376 | drop |
| history from 2017 | 0.2751 -> 0.2717 | passed the rule, but see below |
| trained on QLIKE | 0.2751 -> 0.2932 | drop |
| trained on QLIKE for half as long | 0.2751 -> 0.2764 | drop |

- The 2017 history is not a real gain. The net still learns from 3 years. The old days only
  change the average used to scale the inputs, and almost all of the gain comes from one
  quarter, with the crash of August 2023.

**Tuning (30 settings):** best alone 0.2523, with all the inputs and only 5 rounds of training.
More than 40 rounds always hurt (80 rounds: 0.3651). A small net that starts from HAR's forecast
and learns only its mistakes reached 0.2276, against 0.2290 for the HAR it started from. That is
under 1%, and no better than the final HAR (0.2271). Drop.

The first tuning run had loaded its data before the open interest fix, so the 18 settings that
use it were run again. The numbers above are from the second run.

**Weights tweaked by an agent** (28 tries, branch `round2-9-weight-agent`): 0.2751 -> 0.2608, and
0.2358 -> 0.2230 on 2025, which it had not seen. Better, but still behind HAR.

**Averages of the final HAR and another model** (0.2271 alone):

| Averaged with | QLIKE | Decision |
|---|---|---|
| LSTM, last 3 years | 0.2394 | drop |
| LSTM, history from 2017 | 0.2384 | drop |
| LSTM that corrects HAR | 0.2255 (-0.7%) | drop, under 1% |
| boosted trees | 0.2276 | drop |

## Step 5: the interval study

HAR's 1, 7 and 30-day averages measured with other step sizes. What is forecast stays the same.

| Step | QLIKE | | Step | QLIKE |
|---|---|---|---|---|
| 1 second | 0.2380 | | **5 minutes** | **0.2290** |
| 5 seconds | 0.2331 | | 15 minutes | 0.2274 |
| 15 seconds | 0.2322 | | 30 minutes | 0.2288 |
| 30 seconds | 0.2336 | | five sets of 5 minutes | 0.2294 |
| 1 minute | 0.2323 | | corrected for price bounce | 0.2294 |

Nothing passed. Very short steps are worse, because prices bounce between the buying and selling
price and that looks like movement. Measuring the last hours with 1-minute steps gave 0.2275, under
the 1% limit. 8 GB of data confirmed that the plain 5-minute choice was fine.

## Step 6: final checks

- **Removing parts:** volume, daily return and negative return, all from round 1, are no longer
  needed. Six inputs are left next to the three averages: Saturday/Sunday, last hours, HARQ, share
  of aggressive buying, DVOL and open interest.
- **Which version:** once a day 0.2296, every 12 hours 0.2271 (-1.1%, 4 of 4 years). By the rule the
  12-hour version wins. But the 95% range of the difference is -0.0064 to +0.0008, so it could be
  luck. Both are in the live log.
- **Against rivals:**

| Rival | Its QLIKE | Ours minus it | 95% range |
|---|---|---|---|
| Round 1 HAR + 4 features | 0.2899 | -0.0628 | -0.1002 to -0.0392 |
| Round 1 LSTM + 2 features | 0.2780 | -0.0509 | -0.0998 to -0.0218 |
| DVOL alone | 0.4006 | -0.1734 | -0.2257 to -0.1320 |
| DVOL + weekend switches | 0.3246 | -0.0974 | -0.1367 to -0.0638 |

- **Choosing with earlier years only:** on 2023-2025 this gives 0.2485. With hindsight it is 0.2346,
  and round 1's HAR gets 0.3029. So about 80% of the gain is real and 20% was hindsight.
- **Correction for the number of ideas:** 179 forecasts were tried in round 2. How often would luck
  alone make the best of so many look this good?

| Test | Against round 1 HAR | Against round 1 LSTM |
|---|---|---|
| Planned test, 170 forecasts | 1.8% | 4.8% |
| Planned test, with the 9 short-interval LSTMs added | 28% | 36% |
| Each gain divided by its own uncertainty, all 179 | under 0.1% | 4.1% |

  The planned test compares raw gains. The nine short-interval LSTMs are so bad and so jumpy that
  they alone decide what "luck" can reach. The last row is the known repair for this (Hansen, 2005),
  and it hardly changes when the bad models are added. We added it only after seeing the planned test
  go wrong, so all three rows are shown. The lead over HAR is solid. The lead over the LSTM only
  just passes the usual 5% limit.
- **The last steps are the least certain.** Taken alone, the 95% ranges for HARQ, aggressive buying,
  open interest and the 12-hour examples all include zero. Weekends, last hours and DVOL do not.
- **Ranges and chances:** the 80% range held on 79.0% of unseen days (70% in 2022, a wild year, and
  79-84% after). When the model said 82% chance of a WILD day, it happened 89% of the time.
- **Code review:** a separate reviewer rebuilt the model from the rules without our code and got the
  same score. No leak was found. Changing prices, DVOL and open interest after midnight changes
  no forecast for that day. It found the open interest mistake above, and that the live script
  could use old data without a warning. Both are fixed and tested.
- **What cannot be forecast:** about 1% of the days, such as 17 August 2023 and 10 October 2025,
  make up about a third of the total error. They were sudden shocks.
- **Leak test on the final model:** we changed every price, DVOL and open interest value from a day
  onwards. Forecasts up to and including that day did not change at all.

## The final model

HAR on the last 3 years, with an example every 12 hours and six inputs: Saturday/Sunday, last
hours, HARQ, aggressive buying, DVOL and open interest. **QLIKE 0.2271 on 2022-2025.**

**2026, marked "seen before".** Run once, after the model was frozen. Round 1 was tested on 2026 and
the Saturday/Sunday idea came from looking at it, so this is not a clean test.

| 2026, 357 days | QLIKE | Ours minus it | 95% range |
|---|---|---|---|
| **Round 2 HAR** | **0.174** | | |
| Round 1 LSTM | 0.180 | -0.006 | -0.025 to +0.015 |
| Round 1 HAR + 4 features | 0.206 | -0.032 | -0.067 to +0.011 |
| Last value | 0.351 | -0.177 | -0.224 to -0.116 |

It came first again, but the lead over round 1's LSTM is small here and could be luck.

**Live log.** The first forecast was planned for 25 December 2026. The laptop ran out of battery at
01:52 and slept through the 20 minutes in which it must be saved, so that day has no forecast. It
was not filled in afterwards, because that would not be a forecast.

---

# Round 3

Rules written first (`docs/rules.md`). Bitcoin's 2026 was not used.

## Test 1: the same recipe on Ethereum (`configs/ethereum.yaml`)

Ethereum was never scored before, and nothing was tuned on it. 2023-2025, 1,094 days.

| Method | QLIKE | Round 2 minus it | 95% range |
|---|---|---|---|
| **Round 2 HAR** | **0.2436** | | |
| Round 2 HAR, once a day | 0.2463 | -0.0027 | -0.0053 to -0.0005 |
| Round 1 HAR + 4 features | 0.2703 | -0.0267 | -0.0418 to -0.0078 |
| Round 1 LSTM + 2 features | 0.2938 | -0.0502 | -0.1381 to +0.0029 |
| DVOL alone | 0.3482 | -0.1046 | -0.1437 to -0.0663 |
| Last value | 0.3766 | -0.1330 | -0.1639 to -0.0955 |

- **Half a pass.** It has the lowest error, and its lead over round 1's HAR is outside luck, in all
  three years. Its lead over the LSTM just touches zero, so by our rule that part could be luck.
- **One day matters a lot.** On 17 August 2023 the LSTM scored 98 and ours 56. This day alone makes
  about a fifth of our whole error. Without it (looked at afterwards) the lead over the LSTM is
  -0.011, range -0.025 to +0.006. Ours was closer on 60% of the days.
- **The gain is smaller than on Bitcoin:** 10% below round 1's HAR here, 22% there. Bitcoin's
  2022-2025 was used for choosing, so that is what we should expect.
- The 12-hour version beats the once-a-day version here too, but only by about 1%.
- Ethereum and Bitcoin move together, so this is a second look, not a fully independent one.
- **Leak test:** changing every Ethereum input from 5 August 2024 on changed no forecast up to that day.

## Test 2: a few ideas on Bitcoin (6 of at most 20 used)

| Idea | QLIKE, from 0.2271 | Better in | Verdict |
|---|---|---|---|
| Smaller weights, 10 made-up days | 0.2275 (+0.1%) | 1 of 4 years | drop |
| Smaller weights, 100 made-up days | 0.2317 (+2.0%) | 0 of 4 | drop |
| Smaller weights, 1000 made-up days | 0.2615 (+15.1%) | 0 of 4 | drop |
| Average of 2, 3 and 4 years | 0.2284 (+0.5%) | 0 of 4 | drop |
| Change in DVOL | 0.2254 (-0.8%) | 2 of 4 | drop |
| Ethereum's DVOL compared with Bitcoin's | 0.2290 (+0.8%) | 0 of 4 | drop |

- HAR's weights are already well measured: it has about 15 numbers and 2,000 examples. Holding them
  back only throws information away. That cure is for models that memorise, which HAR does not.
- **Not tested:** short-term against long-term expected volatility, and the price of protection against a
  crash. Free option trades start on 21 November 2024, too late for a four-year test.
- **The final model does not change.**

## Test 3: a fairer chance for the LSTM (`configs/lstm_fairer.yaml`)

Start: the best LSTM of round 2, 0.2523. Average of 5 seeds.

| Idea | QLIKE | Better for | Verdict |
|---|---|---|---|
| Stop in time | 0.2546 (+0.9%) | 3 of 5 seeds | drop |
| Dropout | 0.2662 (+5.5%) | 0 of 5 | drop |
| Weight decay | 0.2581 (+2.3%) | 0 of 5 | drop |
| HAR's averages as inputs | 0.2557 (+1.3%) | 2 of 5 | drop |
| The weight agent's tweak | 0.2505 (-0.7%) | 4 of 5 | drop, under 1% |
| Average of 5 nets | 0.2504 (-0.8%) | 3 of 5 | drop |

- The start already trains for only 5 rounds, which is itself a strong brake on memorising. More
  brakes on top make the net too stiff.
- The weight agent's tweak gained 5% on the net that trains for 40 rounds, but under 1% here. It
  repaired the damage of training too long, and this net has less of it.
- Averaging 5 nets makes the score far steadier (spread between seeds 0.002, was 0.009) but hardly lower.

## Test 4: learning from 30 coins (`configs/lstm_30_coins.yaml`)

| Idea | QLIKE, from 0.2523 | Better for | Verdict |
|---|---|---|---|
| 30 coins, then Bitcoin alone | **0.2466 (-2.3%)** | 4 of 5 seeds | **keep, for the LSTM** |
| 30 coins, never Bitcoin alone | 0.2645 (+4.8%) | 0 of 5 | drop |

- This is the best LSTM so far. Other coins teach it how volatility behaves in general, and the last
  rounds on Bitcoin teach it what is special about Bitcoin. Both halves are needed.
- **Leak test:** changing every price and DVOL value of all 31 coins from 5 August 2024 on changed no
  forecast up to that day.
- In round 2, mixing five coins in without that second step made it much worse (0.3376).

## Does any LSTM beat HAR? (`scripts/lstm_verdict.py`)

| Against the final HAR, 0.2271 | QLIKE | Seeds better | Years better | 95% range of the difference |
|---|---|---|---|---|
| Best LSTM of round 2 | 0.2523 (+11.1%) | 0 of 5 | 1 of 4 | +0.006 to +0.048 |
| 30 coins, then Bitcoin alone | 0.2466 (+8.6%) | 0 of 5 | 1 of 4 | -0.007 to +0.058 |
| LSTM that corrects HAR | 0.2282 (+0.5%) | 1 of 5 | 2 of 4 | -0.007 to +0.011 |
| Average of HAR and the 30-coin LSTM | 0.2291 (+0.9%) | 1 of 5 | 3 of 4 | -0.010 to +0.019 |

**No. The final model stays HAR.** No LSTM passed, so none was tried on Ethereum.

## Test 5: better ranges (`scripts/better_ranges.py`)

| Errors used | Held (goal 80%) | 2022 | 2023 | 2024 | 2025 | Score | Verdict |
|---|---|---|---|---|---|---|---|
| Up to last month (round 2) | 79.0% | 70% | 79% | 84% | 79% | 1.043 | |
| Up to yesterday | 79.4% | 71% | 80% | 83% | 79% | 1.039 | drop |
| **Up to yesterday, recent ones count more** | 79.6% | 75% | 80% | 82% | 80% | **1.036** | **keep** |
| Wider after misses | 80.0% | 76% | 83% | 80% | 80% | 1.043 | passes, but a worse score |

- 2022 is July to December only, because 180 earlier days are needed first.
- **Checked on Ethereum afterwards** (not in the rules): no gain there. The old method already held 78-81%
  every year, and the kept one scores 0.7% worse. Its use is in wild times such as 2022, so the
  gain is real but small.
- The live log keeps the old ranges, because the live model is frozen. `ranges_and_chances(...,
  method="recent")` gives the new ones.

## Round 3 in one line (before test 6)
19 of at most 20 ideas used. Two were kept, one for the LSTM and one for the ranges. The final forecast is still
round 2's HAR.

## Test 6: jumps, done properly (`configs/har_jumps.yaml`, `configs/lstm_jumps.yaml`)

The idea comes from option models with Merton jumps. Three more ideas, so round 3 tried 22 in all.

| Idea | HAR, from 0.2271 | LSTM with 30 coins, from 0.2466 |
|---|---|---|
| Smooth part and jump part apart | 0.2279 (+0.3%), 3 of 4 years: drop | **0.2406 (-2.4%), 4 of 5 seeds: passes** |
| Merton's three numbers | 0.2288 (+0.7%), 1 of 4 years: drop | 0.2475 (+0.3%), 3 of 5 seeds: drop |
| Jumps breed jumps | 0.2285 (+0.6%), 1 of 4 years: drop | 0.2513 (+1.9%), 1 of 5 seeds: drop |

- Bitcoin has about one jump a day by our definition (5 times the usual 5-minute move).
- **HAR already knew.** HARQ, kept in round 2, trusts a day less when a few huge returns made its volatility.
  Its measure moves closely with the jump part (correlation 0.67). None of the jump numbers says much
  about HAR's remaining errors (all correlations within 0.08 of zero).
- **The LSTM's gain is one day.** On 17 August 2023 its score fell from 51 to 35. Without that day, jumps
  make it worse: 0.2115 -> 0.2169. The 95% range of the change is -0.032 to +0.011. It passed the
  rule, but we do not count it as a real gain.
- Even with that day it loses to HAR: 0.2406 against 0.2271, better for 0 of 5 seeds.
- **Why jumps help option models and not this one:** an option price depends on how likely a huge move is,
  so a model without jumps gets the prices of far-away options wrong. We forecast the size of a whole
  day's movement, and today's jumps say little about when tomorrow's will come.
- HAR did not pass, so nothing was tried on Ethereum. **The final model does not change.**

---

# Round 4

## A forecast every day by itself
`scripts/install_daily.py` makes the Mac run `scripts/daily.py` at 05:12 in India. It saves three forecasts:
`main`, `once_a_day` and `options`. It runs in its own checkout of the project, on the branch `live`, and
commits only the log. So the date of each forecast can be checked in the git history.

## The options challenger (`src/btcvol/options.py`)
The rules were written before any options data was looked at. The history is free from 21 November 2024.

| First look, June to December 2025, 214 days | QLIKE | RMSE |
|---|---|---|
| Final HAR | 0.2102 | 0.2586 |
| With option prices | 0.2115 | 0.2565 |

- A tie: the difference is +0.001, 95% range -0.005 to +0.010, better on 53% of the days and in 3 of 7 months.
- This look decides nothing, as written in the rules. The challenger was not redesigned after it.
- Seven months cannot settle a difference this small. The verdict comes after 180 live days.
- **Leak test:** changing every price, DVOL, open interest and option clue from 10 September 2025 on changed no
  forecast up to that day.

---

# Round 5

Rules written first (`docs/rules.md`). 2026 was not loaded.

## The coins (`scripts/split_coins.py`)
- **Unseen:** ADA, ATOM, BNB, ENJ, ETC, LTC, NULS, VET, XLM, ZEC.
- **Design:** the other 20. BTT stopped trading in January 2022, so by the rule it could not be a test coin.

## The free try, written before it was run
- **What we saw after 7 tries, on the design coins:** the best net and HAR have the same typical error (RMSE 0.301),
  but the net has a higher QLIKE. It loses on a few sudden crash days, on which it had forecast a little too low.
- **Try 8, stay close to HAR:** in steps 2 and 3 the net aims halfway between what really happened and HAR's fit of
  the same example. It should then follow HAR unless the examples clearly say otherwise.

## Choosing the design (`configs/hourly_tries.yaml`, `hourly_tries_2.yaml`)
QLIKE averaged over the 20 design coins, 2022-2025. HAR scores 0.3609 there.

| Try | QLIKE | Against HAR | Coins better than HAR | Verdict |
|---|---|---|---|---|
| 1. The start: a convolution reads the hours | 0.3799 | +5.3% | 1 of 20 | start |
| 2. A straight line next to the net | 0.3797 | +5.2% | 0 | keep |
| 3. Train on QLIKE | 0.4023 | +11.5% | 0 | drop |
| 4. A GRU reads the hours | 0.3696 | +2.4% | 2 | keep |
| 5. The last step changes only the output layers | 0.3698 | +2.5% | 1 | drop |
| 6. A gentler last step | 0.3717 | +3.0% | 1 | drop |
| 7. 32 cells | 0.3705 | +2.7% | 1 | drop |
| 8. Stay close to HAR (the free try) | **0.3640** | +0.9% | 5 | **keep, frozen** |
| 9. As 8, without the hours | 0.3632 | +0.6% | 3 | only to look |
| 10. As 8, without HAR as a teacher | 0.3700 | +2.5% | 3 | only to look |

- **The hours did not help.** Without them the net is even slightly better. HAR's inputs already say how wild the
  last hour and the last 6 hours were, and little else in the 168 hours seems to matter.
- **HAR as a teacher did help.** The closer the net stays to HAR, the better it scores. That is not a good sign
  for a net that should beat HAR.
- Try 9 could not be chosen, by the rule. So the frozen design is try 8.

## Leak test (`scripts/hourly_leak_test.py`)
Every price, volume, DVOL and open interest value of all coins was changed from 5 August 2024 on, and in a second
test from 1 January 2024 on. No forecast up to that day moved, for the net or either HAR. Later ones did.
Bitcoin, LTC and ZEC were checked, because every coin goes through the same code. This was run before the final
test. HAR's code also gives its known Bitcoin score, 0.2271.

## The test (`scripts/hourly_test.py`, run once)

| 2022-2025 | Net | HAR on each coin | Change | 95% range |
|---|---|---|---|---|
| 10 unseen coins, 13,619 coin-days | 0.4059 | **0.4026** | +0.8% | -1.5% to +2.2% |
| Bitcoin, 1,459 days | 0.2371 | **0.2271** | +4.4% | +1.5% to +6.8% |

| Rule | Needed | Got |
|---|---|---|
| Unseen coins | at least 1% lower | 0.8% higher |
| Unseen coins that are better | 7 of 10 | 4 of 10 (ADA, LTC, NULS, XLM) |
| Years that are better | 3 of 4 | 2 of 4 (2022 by almost nothing, and 2024) |
| Bitcoin | at least 1% lower | 4.4% higher |

**The net does not win. It failed all four parts of the rule. The final model stays HAR.**

- **Could it be luck?** On the unseen coins, yes: the range includes zero, so this is a tie. On Bitcoin, no: the
  range stays above zero. But HAR's inputs were chosen on these Bitcoin years, which helps HAR there.
- **By year:** unseen coins -0.0%, +2.2%, -1.5%, +1.1%. Bitcoin +9.6%, +3.1%, +1.6%, +3.6%.
- **Without 17 August 2023:** unseen coins +0.6% (-1.8% to +2.0%), 5 of 10 coins. Bitcoin +3.4% (+0.8% to +6.0%).
  The same verdict.

| HAR trained on all design coins together | QLIKE | Against HAR on each coin | 95% range |
|---|---|---|---|
| 10 unseen coins | 0.4053 | +0.7% | -1.5% to +1.8% |
| Bitcoin | 0.2630 | +15.8% | +10.7% to +20.4% |

- One recipe for all coins works about as well as a recipe of its own for the unseen coins, but not for Bitcoin.
  The net, which also gets a last step on Bitcoin itself, does better there (0.2371), but not as well as HAR.

**Why it did not win (our reading)**
- **It almost became HAR.** On average its forecasts are 3% away from HAR's (correlation 0.996).
- **Crash days.** On the unseen coins the net was closer on 55% of the days, and its typical error is slightly
  smaller (RMSE 0.290 against 0.292). But it was much worse on two crash days, 10 June 2023 and 10 October 2025.
  QLIKE punishes too low much more than too high. Looked at afterwards: without those two days the net is 1.0%
  better (-2.2% to +0.1%), on 8 of 10 coins. This does not count. We picked those days *because* the net was bad
  on them, and being too low before a crash is a real weakness. On Bitcoin it still loses without them (+3.5%).
- **More data did not uncover much more to learn.** What tomorrow's volatility owes to these inputs seems to be
  mostly the straight line HAR already has.

**Limits of this test**
- DVOL and open interest are Bitcoin's for every coin, for both models.
- Coins move together, so 10 coins are far less than 10 separate tests.
- The unseen coins have now been seen. They cannot be used as a clean test again.

## Round 5 in one line
10 of 10 tries used. A net with 20 coins to learn from ties with HAR on new coins and loses on Bitcoin.
