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

---

# Round 2 rules, written before any round 2 test

Round 1 (above) is finished and lives in `main`. Round 2 tries to improve it in new branches.

## What stays the same
- The target and the scores: next day's 5-minute realised volatility, QLIKE first, RMSE second.
  Finer data may be used as an input, never to change what is scored.
- Walk-forward by month, 2022-2025 for every choice, the same days for every method, at most 30
  settings per method per search (the same limit for all, HAR included), 5 seeds for anything
  random. Round 1 allowed 10.

## What data may be used for
- **2022-2025:** choosing.
- **2026:** already used once. It may be reported again for a finished model, always marked
  "seen before", and never used to choose.
- **The live log:** forecasts saved before the outcome is known. This is the only clean test left.

## When to keep an idea (stricter than round 1)
Many ideas will be tried, and some will look good by luck. So an idea stays only if:
1. QLIKE falls by at least 1% of its current value, and
2. it falls in at least 3 of the 4 years (HAR and other models without randomness), or for at
   least 4 of 5 seeds (models with randomness).

Each idea is tested on both HAR and the LSTM when it can be used by both. The 1% must hold for
the average of the 5 seeds.

To see how often luck passes this rule, we also feed HAR columns of pure random numbers.
Every idea tried is recorded in `docs/decisions.md`, including failures.

## What each forecast may use
- Only facts published before the forecast day begins at 00:00 UTC.
- US markets close at 20:00 or 21:00 UTC, so that day's close is known. At weekends and holidays
  the last published value is the newest fact there is, so it is used. This is not filling in.
- Figures published with a delay are used only from their publication day.
- The calendar and announced dates are known in advance. Emergency meetings are not, so they are
  left out.
- A value counts as published when the free source we use publishes it, not when it could be seen
  somewhere else. (Added after the first test of open interest: its daily file appears around 07:00
  UTC the next day, so it may only be used one day late. The test is repeated that way.)
- If a source starts late, the model using it trains only on days where it exists. History is
  never invented. Both versions are scored on the same days.

## The ideas, in the order they will be tried
Two versions are carried through to the end, in separate branches: one training example a day (the
main line), and shorter training intervals (`round2-4b-shorter-intervals`).

This order was updated before any round 2 test was run. It replaces the first version, which
began with the interval study.

1. **Stronger HAR**
   1. settings: training window, how to average, more weight on recent years
   2. separate Saturday and Sunday switches in place of the weekend switch
   3. weekday-adjusted volatility: remove the usual weekday pattern before averaging
   4. US holidays (the day being forecast is one)
   5. up-moves and down-moves apart
   6. jumps
   7. the last hours of the day
   8. HARQ: less trust in days that were measured badly
   9. number of trades
   10. share of aggressive buying
   11. a longer memory (90 days)
   12. fitting HAR on QLIKE directly
   13. fading memory (added after idea 7 worked, before it was tested): volatility in which each
       hour back counts for less, forgetting half every 2, 8 and 24 hours. Tried next to the
       last-hours inputs and in place of them
   14. placebo: columns of random numbers, both unrelated from day to day and slow-moving
2. **New information:** DVOL; funding rate; open interest; US inflation and interest-rate dates;
   VIX; the US dollar.
3. **More to learn from:** training from August 2017; training on several coins together; and
   shorter training intervals (added before step 3 was tested):
   - Today there is one training example a day: the past up to midnight, then the next 24 hours.
     Instead, make one every **12, 6, 3 and 1 hours**. These four are fixed; no others are added.
     Every example still forecasts the next 24 hours. Only its starting time changes.
   - Inputs are rebuilt at each starting time from earlier data only. The model is told the time of
     day and how much of the next 24 hours is a Saturday, a Sunday or a US holiday.
   - An example whose 24 hours run into the month being forecast is left out.
   - Bias is measured on midnight examples only. Only the usual UTC days are scored.
   - The once-a-day LSTM is also run with the same number of training steps, to separate more
     examples from more training. Each interval counts as one idea.
   - If two intervals are about equal, the longer one is kept, because it is simpler.
4. **Models:** boosted trees; LSTM trained on QLIKE; larger and longer-trained LSTMs; the
   average of the best models; a range and the chance of a WILD day. Also (added before step 4
   was tested) bias measured on earlier unseen months instead of training days, for every method:
   up to 365 past days of the model's own unseen forecasts, once there are at least 180. And an
   LSTM that starts from HAR's forecast and only corrects it, an option the trees also got.
5. **Interval study:** inputs measured from 1 second to 30 minutes.
6. **Final checks:** DVOL as a rival; a correction for the number of ideas tried; repeating the
   choice with earlier years only; removing each part in turn; a separate code review. Then
   freeze the model and start the live log.

An idea that is kept stays in while the next is tried.

## Choosing the final model
- The lowest 2022-2025 QLIKE wins, but a simpler model within 1% of it is preferred.
- "Simpler" means, in order: HAR, boosted trees, one LSTM, an average of several models.
- A chance is honest if things said to happen 30% of the time happen about 30% of the time. The
  ranges are built only from errors on earlier unseen months.

## How the final checks work (written before they were run)
- **Removing parts:** take out the part that is missed least, again and again, as long as the model
  stays within 1% of the best score. What is left is the final list of parts.
- **Earlier years only:** repeat every HAR choice three times, once for each of 2023, 2024 and 2025,
  using only the years before it. "3 of 4 years" becomes "at least three quarters of the years".
  The gap to the real choice shows how much of the gain was hindsight.
- **Number of ideas:** compare the best result with the best that luck would give when this many
  ideas are tried (White's reality check, with 20-day blocks). Every saved round 2 idea counts.
- **DVOL as a rival:** a forecast from DVOL alone, and one from DVOL with the weekend switches.
- **Ranges and chances:** the errors of the past 365 unseen days (at least 180) are added to the
  forecast. The range holds the middle 80% of the results. The chance of a WILD day is the share of
  results above the WILD cut-off.

## Changes after the code review
A separate reviewer rebuilt the model from the rules and got the same score, and found no leak. It
did find that the open interest used was often not the day's last reading, because Binance's files
are not in time order. That is fixed, and every run that used it is repeated. Only the repeated
runs count.

## Added on 25 December, after the results
- **Number of ideas:** the planned test breaks when some ideas are terrible, so we also divide each
  gain by its own uncertainty. This was added after seeing the problem. Both results are reported.

---

# Round 3 rules, written before any round 3 test

Round 2 tried about 180 forecasts on 2022-2025. One more small win there would prove little. So
round 3 first looks for new evidence, and then tries only a few ideas.

## What stays the same
The target, the scores, walk-forward by month, the keep rule (at least 1% lower QLIKE, and better in
at least 3 of 4 years), and what each forecast may know. Bitcoin's 2026 is not used at all. The live
model in `configs/live.yaml` does not change, whatever is found here.

## Test 1: the same recipe on Ethereum
- Ethereum was used in round 2 as extra training examples, but no Ethereum forecast was ever scored.
- The round 2 recipe is copied without any change. Its numbers are fitted again on Ethereum's own
  prices, DVOL and open interest. Nothing may be tuned on Ethereum, before or after seeing the result.
- Free open interest for Ethereum starts in December 2021, and the model needs some of it to learn
  from. So the score covers **2023-2025**, on the same days for every method.
- Rivals: last value, DVOL alone, round 1's HAR and round 1's LSTM (5 seeds), all with their old settings.
- **It passes if** its QLIKE is lower than round 1's HAR and round 1's LSTM, and the 95% range of
  both differences stays below zero. If only the averages are lower, we say it could be luck.
- Ethereum and Bitcoin often move together, so this is a second look, not a fully independent one.

## Test 2: a few ideas on Bitcoin, 2022-2025
They start from the final round 2 model (0.2271). No more than 20 ideas may be tried in round 3.
1. **Smaller weights** (ridge). Each weight pays a price for being large. The price is worth 10, 100
   or 1000 made-up training days. The three compete.
2. **Three memories.** The average of the same model trained on the last 2, 3 and 4 years.
3. **Change in DVOL** over 1 day and over 7 days.
4. **Ethereum's DVOL compared with Bitcoin's.**

An idea that is kept stays in while the next is tried.

## What could not be tested
Short-term against long-term expected volatility, and the price of protection against a crash, need
old option prices. Deribit gives its trades away free, but only from 21 November 2024. One year is
too short for our rule, so these two ideas are not tested.

## Test 3: a fairer chance for the LSTM (written before it was run)
The LSTM memorises, so these ideas make memorising harder. They start from the best LSTM of round 2
(32 cells, all inputs, 5 rounds, 0.2523). Keep rule: 1% lower, and better for at least 4 of 5 seeds.
1. **Stop in time.** Hide the last 180 training days, count how many rounds (at most 40) forecast
   them best, then train again on all days for that many rounds.
2. **Dropout.** During training, switch off a random fifth of the inputs and cells.
3. **Weight decay** (1.0, which shrinks the weights by about a quarter over 5 rounds): the net's
   version of smaller weights. (First written as 0.01, corrected before any run: too weak to matter.)
4. **Give it HAR's averages** of 7 and 30 days, so it need not discover them.
5. **The weight agent's tweak**, exactly as it was found in round 2.
6. **Average of 5 nets** that differ only in their random start.
7. **Correct HAR:** the resulting LSTM starts from the final HAR and learns only its errors. It is
   compared with that HAR, not with the LSTM.

## Test 4: learning from 30 coins
8. Train on 30 coins together with Bitcoin, then a second time on Bitcoin alone (fine-tuning).
9. The same without the second time.
10. The average of the best LSTM of tests 3 and 4 and the final HAR.
- Ideas 8 and 9 start from where ideas 1-6 ended, and are compared with it. Both see the other coins
  for 2 rounds.
- **Which coins:** pairs with USDT that traded in January 2020, ranked by money traded in December 2021.
  The top 30 are used, without Bitcoin, dollar-like coins and leveraged tokens. Coins that later
  failed stay in, because nobody knew that in 2021.

**The LSTM wins only if** ideas 1-10 give a score at least 1% below the final HAR (0.2271), better for
at least 4 of 5 seeds and in at least 3 of 4 years. It must then also beat the same HAR on Ethereum.

## Test 5: better ranges
The 80% range held on only 70% of the days in 2022. Three ideas compete, each compared with today's method:
11. **Update daily:** use errors up to yesterday, not up to the end of last month.
12. **Recent errors count more:** as 11, and an error 60 days old counts half.
13. **Widen after misses:** as 11, and each miss makes the next range a little wider, each hit a little
    narrower (adaptive conformal inference, step 0.02).
- **Score:** the range's width, plus a fine of 10 times the distance by which it was missed (the
  interval score, in logs). Lower is better.
- **Keep** an idea if the worst year gets at least a third closer to 80% and the score does not get
  more than 1% worse. If several pass, the lowest score wins.

This brings round 3 to 19 ideas, of at most 20.

## Test 6: jumps, done properly (written before it was run)
Added after round 3 had used 19 of its 20 ideas, so the limit is raised by two, for these three ideas only.
The idea comes from option models with Merton jumps, which describe jumps by three numbers: how often,
the average size, and the spread of the sizes. Round 2 tried one number, today's share of variance made by
jumps. It gave -0.7%, and helped in 2 of 4 years: dropped.

- **What counts as a jump:** a 5-minute return more than 5 times the usual size of the 24 hours before it.
  The usual size is measured so that jumps hardly change it (bipower variation). The number 5 is fixed now
  and will not be tuned.
1. **Smooth part and jump part apart** (HAR-CJ). HAR's three averages use the volatility without jumps. The
   jump part gets its own 1-day, 7-day and 30-day columns.
2. **Merton's three numbers** over the past 30 days: jumps per day, average size with its sign, spread.
3. **Jumps breed jumps.** The variance made by recent jumps, with half forgotten every day, up-jumps and
   down-jumps apart.

- The three compete. Each is added to the final HAR (0.2271), and also to the best LSTM (30 coins, then
  Bitcoin, 0.2466). The usual keep rule applies.
- Because so many ideas were already tried on these years, a HAR idea that passes must **also** improve
  the same HAR on Ethereum, 2023-2025. Otherwise it is recorded as luck.

---

# Round 4 rules, written before any options data was looked at

## The live log
`scripts/daily.py` saves a forecast every day at 05:12 in India. The two frozen versions in
`configs/live.yaml` do not change. A missed day stays empty.

## A challenger that also reads option prices
Deribit gives away every Bitcoin option trade since 21 November 2024. Two years are too few to choose
a model with our 4-year rule, and 2026 may not be used for choosing. So there is **one** challenger, designed
here, before looking at any result, and judged only on new live days.

- **Which trades:** those in the 3 hours that end at 23:40 UTC, 20 minutes before the day begins.
- **Three clues,** each a middle value (median) of at least 5 trades:
  1. *near:* expected volatility from options that end in 12 hours to 3.5 days, compared with DVOL (30 days)
  2. *term:* options that end in 4 to 14 days compared with those that end in 45 to 200 days. Both use prices close
     to today's (within half a standard deviation)
  3. *crash:* how much dearer insurance against a fall is than against a rise: puts minus calls, 0.5 to 1.5
     standard deviations away, ending in 4 to 45 days, divided by the expected volatility of the options
     close to today's price
- **The model:** first the final HAR, unchanged. Then a straight line from the three clues to HAR's errors,
  fitted on the days that have clues, with 100 made-up days that say "no correction" (ridge). A missing
  clue repeats its last value for up to 3 days. After that, or with fewer than 180 days of clues, there is
  no correction.
- **A first look** at June to December 2025 is reported, but decides nothing. If it looks bad the
  challenger still runs live, and it will not be redesigned.
- **The verdict** comes once, after 180 live days that both have saved. The challenger replaces the
  main version only if its QLIKE is at least 1% lower and it is better in at least 4 of the 6 blocks of 30 days.
  The 95% range is reported too.

---

# Round 5 rules, written before any round 5 test

One new neural net against HAR. The LSTM memorised because one coin has too few days. This net learns
from many coins, reads the hours inside each day, and starts by copying HAR.

## The coins
- `configs/coins.txt` holds 30 coins. Ethereum was already scored, so it goes to the design group.
- A coin can only be a test coin if it still traded at the end of 2022. Otherwise there is too little to score.
- The rest is decided by a fixed scramble: write each name as its SHA-256 code and sort by that code. The
  first 10 are the **unseen coins**. The other 20 are the **design coins**.
- No model is trained on an unseen coin or scored on one until the design is frozen. Bitcoin is not used
  in the many-coin training either.
- 2026 is not loaded at all.

## The net
1. **Inputs.** The last 7 days hour by hour (168 steps): the volatility of each hour and the share of buyers.
   Also every input of the final HAR. HAR is built from the same candles, so both get the same information.
   Volume and the direction of the price are left out, because HAR does not get them.
2. **Training in three steps.** Copy HAR's forecasts on the design coins. Then learn what really happened on the
   design coins. Then a last step on the coin being forecast. Like HAR, it learns from the last 1,095 days, with
   examples that start at 00:00 and at 12:00.
3. **The forecast** is the average of 5 nets with different random starts, with the usual bias correction.
- The many-coin steps are repeated every 1 January, the last step every month. Both use only days that were over.

## The rivals, on exactly the same days
- **HAR:** the recipe of `configs/live.yaml` (main), fitted every month on each coin's own days.
- **HAR on all design coins:** one set of weights for all design coins. Each coin keeps its own averages.
- For every coin, DVOL and open interest are Bitcoin's. The other coins do not have their own for 2022-2025.

## Choosing the design
On the design coins, 2022-2025, at most 10 tries. The score is the QLIKE of each coin, averaged over the coins.
A change is added to the best design so far and stays if the score is lower. Every try is logged.
1. The start: a convolution reads the hours, squared error, 16 cells
2. A straight line from HAR's inputs to the answer, next to the net
3. Train on QLIKE instead of the squared error (steps 2 and 3)
4. A GRU reads the hours instead of a convolution
5. The last step changes only the output layers, not the part that reads the hours
6. A gentler last step (a third of the learning speed)
7. 32 cells instead of 16
8. One free try. It is written in the decision log before it is run
9. Without the hours, and 10. without copying HAR. These two only show whether the ideas matter. They
   cannot be chosen

Not tried again: dropout, weight decay, early stopping, longer training, more daily inputs.

## The test
The best design is frozen in `configs/hourly_net.yaml` and committed. It is then scored **once** on the 10 unseen
coins and **once** on Bitcoin, 2022-2025.

**The net wins only if** all of this is true, against HAR fitted on each coin:
- at least 1% lower QLIKE on the unseen coins (the average of the 10 coins)
- lower on at least 7 of the 10, and in at least 3 of 4 years
- at least 1% lower QLIKE on Bitcoin

**Also reported:** 95% ranges that redraw blocks of 20 days, the same days for all coins, because coins move
together. And everything again without 17 August 2023, one day that decided results before. These do not
change the verdict.

Bitcoin's 2022-2025 was used to choose HAR's inputs, so there HAR has an advantage. The unseen coins are the
fairer half of the test.

## Leak test
On the real data, change every price, volume, DVOL and open interest value of all coins from one day on, train
again, and compare. No forecast up to and including that day may move. If a result looks too good, look for a leak first.
