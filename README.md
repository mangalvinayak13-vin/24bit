# 24bit

24bit forecasts how much Bitcoin will move tomorrow (its volatility), not which direction.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Which command gives which result

| Command | Result |
|---|---|
| `python scripts/download.py` | Downloads and cleans the candles, prints gaps and dropped days |
| `python scripts/backtest.py configs/baselines.yaml` | Tests the four simple methods on 2022-2025 and saves the scores in `runs/` |
| `pytest` | Checks the functions in `src/` |

Notes are in `docs/`: `how_it_works.md` explains each part, `rules.md` holds the rules
set before any model was run, and `decisions.md` is the decision log.
