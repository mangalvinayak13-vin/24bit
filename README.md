# 24bit

24bit forecasts how much Bitcoin will move tomorrow (its volatility), not which direction.

```
24bit | Tomorrow: 3.2% volatility, WILD
```

## Result

Tested once on 2026 data that was locked away until every choice was made. Lower is better.

| Method | QLIKE |
|---|---|
| Last value (tomorrow = today) | 0.351 |
| GARCH(1,1) | 0.349 |
| EWMA | 0.295 |
| HAR, volatility only | 0.253 |
| HAR + 4 features | 0.206 |
| **LSTM + 2 features** | **0.180** |

The LSTM came first, but the 95% range for its lead over HAR includes zero, so it is probably
better, not proven better.

![Scores on 2026](docs/charts/4_scores_2026.png)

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
| `pytest` | Checks the functions in `src/` | seconds |
| `python scripts/backtest.py configs/baselines.yaml` | Best settings for the four simple methods | seconds |
| `python scripts/backtest.py configs/lstm.yaml` | Best settings for the LSTM | 12 min |
| `python scripts/leak_check.py` | Shows the LSTM's early lead was weekends, not a leak | 5-10 min |
| `python scripts/backtest.py configs/feature_1_weekend.yaml` | Keep or drop the feature. Then run `feature_2`, `3` and `4` | 3-6 min each |
| `python scripts/backtest.py configs/final.yaml` | The final 2026 scores. Refuses to run twice | 1 min |
| `python scripts/label_check.py` | How often CALM/NORMAL/WILD is right | seconds |
| `python scripts/charts.py` | The charts in `docs/charts/` | seconds |
| `python scripts/predict.py` | Tomorrow's forecast. Run `download.py` first | seconds |

`backtest.py` needs all changes to be committed, because it saves the commit with each run.

## Notes

- `docs/how_it_works.md` explains each part in plain English
- `docs/rules.md` holds the rules, written before any model was run
- `docs/decisions.md` is the decision log, with every result
- `docs/slides.md` is the slide outline

This is a student project, not trading advice.
