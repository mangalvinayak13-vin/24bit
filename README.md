# 24bit

24bit forecasts how much Bitcoin will move tomorrow (its volatility), not which direction.

```
24bit | Tomorrow: 3.2% volatility, WILD
```

## Result

QLIKE error on 2022-2025, 1,459 days. Lower is better.

| Method | QLIKE |
|---|---|
| Last value (tomorrow = today) | 0.427 |
| Options market (DVOL) + weekend | 0.325 |
| Round 1: HAR + 4 features | 0.290 |
| Round 1: LSTM + 2 features | 0.278 |
| **Round 2: HAR + 6 inputs** | **0.227** |

The winner is a straight-line fit with better information, not a bigger model. The 95% range for
its lead excludes zero against every method above. These years were also used to choose the model,
so part of the gain is hindsight. Choosing with earlier years only keeps about 80% of it.

![Scores on 2022-2025](docs/charts/7_scores_round_2.png)

**On 2026** the scores are 0.174 (round 2), 0.180 (round 1 LSTM), 0.206 (round 1 HAR) and 0.351
(last value). 2026 was a clean, locked test for round 1 only. Round 2 had already seen it.

**On Ethereum**, which was never used for a choice, the same recipe also has the lowest error
(2023-2025): 0.244, against 0.270 for round 1's HAR and 0.294 for its LSTM. The lead over HAR is
outside luck. The lead over the LSTM could be luck.

**A fairer chance for the LSTM.** Learning from 30 other coins first gave its best score so far, 0.247. HAR,
with 0.227, still wins.

**A new net that learns from 20 coins and reads every hour** (round 5) did not beat HAR either. On 10 coins
kept aside until the end it is a tie: 0.406 against HAR's 0.403, and the difference could be luck. On Bitcoin it
loses, 0.237 against 0.227.

New forecasts are saved before each day begins, in `docs/live_log.csv`. That is the clean test.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Which command gives which result

Run them in this order. Times are from a 10-core laptop without using a GPU.

| Command | Result | Time |
|---|---|---|
| `python scripts/download.py` | Candles in `data/`, plus gaps and dropped days | 4 min |
| `python -m pytest` | Checks the functions in `src/` | seconds |
| `python scripts/backtest.py configs/baselines.yaml` | Best settings for the four simple methods | seconds |
| `python scripts/backtest.py configs/lstm.yaml` | Best settings for the LSTM | 12 min |
| `python scripts/leak_check.py` | Shows the LSTM's early lead was weekends, not a leak | 5-10 min |
| `python scripts/backtest.py configs/feature_1_weekend.yaml` | Keep or drop the feature. Then run `feature_2`, `3` and `4` | 3-6 min each |
| `python scripts/backtest.py configs/final.yaml` | The final 2026 scores. Refuses to run twice | 1 min |
| `python scripts/label_check.py` | How often CALM/NORMAL/WILD is right | seconds |
| `python scripts/charts.py` | The charts in `docs/charts/` | seconds |
| `python scripts/predict.py` | Tomorrow's forecast. Run `download.py` first | seconds |

`backtest.py` needs all changes to be committed, because it saves the commit with each run.

### Round 2

| Command | Result | Time |
|---|---|---|
| `python scripts/download_other.py` | DVOL, open interest and other outside data | minutes |
| `python scripts/backtest.py configs/har_settings.yaml` | Best HAR settings | 1 min |
| `python scripts/try_ideas.py configs/har_ideas.yaml` | Keep or drop each idea. Then `har_fading`, `har_information`, `har_more_data` | 1-2 min each |
| `python scripts/placebo.py` | How often random numbers pass the rule | minutes |
| `python scripts/backtest.py configs/trees.yaml` | Boosted trees | minutes |
| `python scripts/try_ideas.py configs/lstm_ideas.yaml` | The same for the LSTM. Then `lstm_information`, `lstm_more_data`, `lstm_2017`, `lstm_loss` | 5-60 min each |
| `python scripts/backtest.py configs/lstm_settings_fixed.yaml` | LSTM tuning | 30-60 min |
| `python scripts/try_ideas.py configs/har_interval.yaml` | Step sizes from 1 second to 30 minutes. Needs `download_seconds.py` (8 GB) and `measure_seconds.py` first | hours |
| `python scripts/backtest.py configs/frozen_12h.yaml` | The final model | seconds |
| `python scripts/final_checks.py rivals` | Final checks. Also `remove`, `earlier`, `averages`, `luck` | 1-3 min each |
| `python scripts/chances.py` | Are the ranges and WILD chances honest? | seconds |
| `python scripts/live.py` | Saves tomorrow's forecast. Only between 05:10 and 05:30 in India (23:40-00:00 UTC), after `download_other.py` | seconds |
| `python scripts/live.py --score` | Scores the saved forecasts | seconds |

`har_2017`, `lstm_2017` and `lstm_more_data` need `download_coins.py` first.

Two side studies have their own branches: `round2-4b-shorter-intervals` (training examples every
12, 6, 3 and 1 hours) and `round2-9-weight-agent` (an agent that tweaks the LSTM's weights). The
agent cut the LSTM's error from 0.275 to 0.261, also in a year it had not seen, but HAR is still ahead.

### Round 3

| Command | Result | Time |
|---|---|---|
| `python scripts/download_eth.py` | Ethereum's DVOL and open interest. Its prices come from `download_coins.py` | 1-2 min |
| `python scripts/backtest.py configs/ethereum.yaml` | The round 2 recipe on Ethereum | 2 min |
| `python scripts/ethereum_check.py` | Is the lead outside luck? Is there a leak? | seconds |
| `python scripts/try_ideas.py configs/har_shrink.yaml` | Smaller weights. Then `har_round_3` for the other ideas | under 1 min each |
| `python scripts/try_ideas.py configs/lstm_fairer.yaml` | Six ways to stop the LSTM memorising | 3 min |
| `python scripts/backtest.py configs/lstm_corrects_har.yaml` | An LSTM that corrects HAR | under 1 min |
| `python scripts/download_coins.py --many` | Prices of 30 coins. They were picked by `choose_coins.py` | about 1 hour |
| `python scripts/try_ideas.py configs/lstm_30_coins.yaml` | Learn from 30 coins first, then Bitcoin | 3 min |
| `python scripts/lstm_verdict.py` | Does any LSTM beat HAR? No | seconds |
| `python scripts/try_ideas.py configs/har_jumps.yaml` | Three ways to describe jumps. Then `lstm_jumps` | 1 min, 4 min |
| `python scripts/better_ranges.py` | Ranges that hold in wild years too | seconds |

### Round 4

| Command | Result | Time |
|---|---|---|
| `python scripts/install_daily.py` | Saves a forecast every day at 05:12 in India (macOS). `--remove` stops it | seconds |
| `python scripts/download_options.py` | Clues from option prices | 3 min, then seconds |
| `python scripts/backtest.py configs/options_first_look.yaml` | A first look at the options challenger: a tie | seconds |
| `python scripts/live.py --score` | The live scores, per version | seconds |

### Round 5

| Command | Result | Time |
|---|---|---|
| `python scripts/split_coins.py` | 20 coins to design with, 10 that stay unseen. Needs `download_coins.py --many` | seconds |
| `python scripts/hourly_tries.py configs/hourly_tries.yaml` | Seven designs of the hourly net. Then `hourly_tries_2` for the last three | 67 min, 28 min |
| `python scripts/hourly_leak_test.py` | Does the future leak into the net? No | 5 min |
| `python scripts/hourly_test.py` | The one test on the unseen coins and Bitcoin. Refuses to run twice. `--show` prints it again | 10 min |

## Notes

- `docs/how_it_works.md` explains each part in plain English
- `docs/rules.md` holds the rules, written before any model was run
- `docs/decisions.md` is the decision log, with every result
- `docs/slides.md` is the slide outline

This is a student project, not trading advice.
