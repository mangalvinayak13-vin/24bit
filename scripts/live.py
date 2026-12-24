"""Save a forecast before its day begins. This is the only truly clean test left.

Run in the last minutes before 00:00 UTC (05:30 in India):
    python scripts/download_other.py
    python scripts/live.py              saves tomorrow's forecast in docs/live_log.csv
    python scripts/live.py --score      scores the saved forecasts whose day is over
"""

import argparse

import numpy as np
import pandas as pd
import yaml

from btcvol import data, evaluate, experiments, models, sources, target

LOG_FILE = data.PROJECT_DIR / "docs" / "live_log.csv"


def utc_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def candles_until_now():
    """The saved candles plus everything Binance has published since."""
    saved = data.load_candles(include_locked=True)
    newest, _ = data.clean_candles(data.fetch_recent_candles(saved["time"].iloc[-1]))
    return data.clean_candles(pd.concat([saved, newest]))[0]


def past_errors(days, config, tomorrow):
    """Errors on the last 12 months, each forecast without having seen its month."""
    # The current month is not over, but its finished days can already be used.
    first = (tomorrow - pd.DateOffset(months=12)).strftime("%Y-%m")
    past = evaluate.walk_forward(models.MODELS[config["model"]], days, config["setting"], 0,
                                 first, days.index[-1].strftime("%Y-%m"))
    return (past["actual_log_vol"] - past["log_vol"]).iloc[-365:].to_numpy()


def save_forecast(config):
    now = utc_now()
    tomorrow = now.normalize() + pd.Timedelta(days=1)
    candles = candles_until_now()
    last_candle = candles["time"].iloc[-1] + data.FIVE_MINUTES
    today = target.daily_table(candles)
    if today.index[-1] != now.normalize() or np.isnan(today["vol"].iloc[-1]):
        raise SystemExit("Too early: less than 90% of today's candles exist. Run this after 21:40 UTC.")
    log = pd.read_csv(LOG_FILE) if LOG_FILE.exists() else pd.DataFrame(columns=["day"])
    if f"{tomorrow:%Y-%m-%d}" in set(log["day"]):
        raise SystemExit(f"A forecast for {tomorrow:%Y-%m-%d} is already saved. It is never changed.")
    if experiments.git("status", "--porcelain", "src", "configs/live.yaml"):
        raise SystemExit("The model has uncommitted changes. Commit them, so the log says what was used.")

    days = sources.add_other(today)
    day, vol, cutoffs = evaluate.forecast_tomorrow(
        models.MODELS[config["model"]], days, config["setting"], config["seeds"])
    outcomes = np.exp(np.log(vol) + past_errors(days, config, tomorrow))
    row = {
        "day": f"{day:%Y-%m-%d}", "saved_at_utc": f"{utc_now():%Y-%m-%d %H:%M:%S}",
        "forecast": round(vol, 5), "low": round(np.quantile(outcomes, 0.1), 5),
        "high": round(np.quantile(outcomes, 0.9), 5), "label": evaluate.label(vol, cutoffs),
        "wild_chance": round(np.mean(outcomes > cutoffs[1]), 3), "wild_from": round(cutoffs[1], 5),
        "candles_used_until_utc": f"{last_candle:%Y-%m-%d %H:%M}",
        "commit": experiments.git("rev-parse", "--short", "HEAD"),
    }
    if utc_now() >= tomorrow:
        raise SystemExit("The day has already begun, so this would not be a forecast. Nothing saved.")
    pd.concat([log, pd.DataFrame([row])]).to_csv(LOG_FILE, index=False)
    print(f"24bit | Tomorrow: {vol:.1%} volatility, {row['label']}")
    print(f"{day:%A %d %B %Y} (UTC). 80% range {row['low']:.1%} to {row['high']:.1%}, "
          f"chance of a WILD day {row['wild_chance']:.0%}. Saved in docs/live_log.csv")


def score_log():
    log = pd.read_csv(LOG_FILE, index_col="day", parse_dates=["day"])
    actual = target.daily_table(candles_until_now())["vol"].iloc[:-1]  # today is not over
    done = log.join(actual.rename("actual"), how="inner").dropna(subset=["actual"])
    if done.empty:
        raise SystemExit("No saved forecast has finished its day yet.")
    done["inside_range"] = done["actual"].between(done["low"], done["high"])
    print(done[["forecast", "low", "high", "actual", "inside_range", "label", "wild_chance"]].to_string())
    print(f"RMSE {evaluate.rmse(np.log(done['actual']), np.log(done['forecast'])):.3f} over {len(done)} days")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        score_log()
    else:
        save_forecast(yaml.safe_load((data.PROJECT_DIR / "configs" / "live.yaml").read_text()))


if __name__ == "__main__":
    main()
