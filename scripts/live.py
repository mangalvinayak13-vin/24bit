"""Save a forecast before its day begins. This is the only truly clean test left.

Run between 23:40 and 00:00 UTC (05:10 and 05:30 in India):
    python scripts/download_other.py
    python scripts/live.py              saves tomorrow's forecast in docs/live_log.csv
    python scripts/live.py --options    saves the challenger's (first run scripts/download_options.py)
    python scripts/live.py --score      scores the saved forecasts whose day is over
"""

import argparse

import numpy as np
import pandas as pd
import yaml

from btcvol import data, evaluate, experiments, models, options, sources, target

LOG_FILE = data.PROJECT_DIR / "docs" / "live_log.csv"


def utc_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def candles_until_now():
    """The saved candles plus everything Binance has published since."""
    saved = data.load_candles(include_locked=True)
    newest, _ = data.clean_candles(data.fetch_recent_candles(saved["time"].iloc[-1]))
    return data.clean_candles(pd.concat([saved, newest]))[0]


def check_sources(now):
    """Stop if the outside information is old. Otherwise old values would be used silently."""
    dvol_until = pd.read_csv(sources.DVOL_FILE, parse_dates=["known_at"])["known_at"].iloc[-1]
    daily = pd.read_csv(sources.DAILY_FILE, index_col="day", parse_dates=["day"])
    oi_day = daily["open_interest"].last_valid_index()  # dated one day after it was measured
    if dvol_until < now - pd.Timedelta(hours=1) or oi_day != now.normalize():
        raise SystemExit(f"Old data (DVOL until {dvol_until}, open interest {oi_day:%Y-%m-%d}). "
                         "Run python scripts/download_other.py first.")
    return dvol_until, oi_day


def check_options(now):
    """The challenger must have today's option prices. Otherwise it would only repeat the main model."""
    table = pd.read_csv(options.DAILY_FILE, index_col="day", parse_dates=["day"])
    if table.index[-1] != now.normalize():
        raise SystemExit(f"Old option prices ({table.index[-1]:%Y-%m-%d}). "
                         "Run python scripts/download_options.py first.")


def past_errors(model, days, setting, extra, tomorrow):
    """Errors on the last 12 months, each forecast without having seen its month."""
    # The current month is not over, but its finished days can already be used.
    first = (tomorrow - pd.DateOffset(months=12)).strftime("%Y-%m")
    past = evaluate.walk_forward(model, days, setting, 0, first,
                                 days.index[-1].strftime("%Y-%m"), extra)
    return (past["actual_log_vol"] - past["log_vol"]).iloc[-365:].to_numpy()


def save_forecast(config):
    now = utc_now()
    tomorrow = now.normalize() + pd.Timedelta(days=1)
    candles = candles_until_now()
    last_candle = candles["time"].iloc[-1].tz_localize(None) + data.FIVE_MINUTES
    today = target.daily_table(candles)
    # The last hour of the day is one of the strongest inputs, so an early forecast is a worse one.
    if now < tomorrow - pd.Timedelta(minutes=20):
        raise SystemExit("Too early: run this between 23:40 and 00:00 UTC (05:10 and 05:30 in India).")
    if tomorrow - last_candle > pd.Timedelta(minutes=30) or np.isnan(today["last_hour_var"].iloc[-1]):
        raise SystemExit(f"The candles stop at {last_candle}, so the end of the day is missing.")
    dvol_until, oi_day = check_sources(now)
    model = models.MODELS[config["model"]]
    if config["model"] == "har_options":
        check_options(now)
    log = pd.read_csv(LOG_FILE) if LOG_FILE.exists() else pd.DataFrame(columns=["day"])
    saved = set(log.loc[log["day"] == f"{tomorrow:%Y-%m-%d}", "version"]) if len(log) else set()
    if saved & set(config["versions"]):
        raise SystemExit(f"A forecast for {tomorrow:%Y-%m-%d} is already saved. It is never changed.")
    if experiments.git("status", "--porcelain", "src", "scripts", "configs"):
        raise SystemExit("The model has uncommitted changes. Commit them, so the log says what was used.")

    days = sources.add_other(today)
    noon = sources.add_other(target.daily_table(candles, start_hour=12), start_hour=12)
    rows = []
    for version, setting in config["versions"].items():
        extra = [("hour", 12, noon)] if "every_hours" in setting else []
        day, vol, variance, cutoffs = evaluate.forecast_tomorrow(model, days, setting, [0], extra)
        outcomes = np.exp(np.log(vol) + past_errors(model, days, setting, extra, tomorrow))
        rows.append({
            "day": f"{day:%Y-%m-%d}", "version": version, "saved_at_utc": f"{utc_now():%Y-%m-%d %H:%M:%S}",
            "forecast": round(vol, 5), "variance": float(f"{variance:.6g}"),
            "low": round(np.quantile(outcomes, 0.1), 5), "high": round(np.quantile(outcomes, 0.9), 5),
            "label": evaluate.label(vol, cutoffs), "wild_chance": round(np.mean(outcomes > cutoffs[1]), 3),
            "wild_from": round(cutoffs[1], 5), "candles_used_until_utc": f"{last_candle:%Y-%m-%d %H:%M}",
            "dvol_known_at_utc": f"{min(dvol_until, now):%Y-%m-%d %H:%M}",
            "open_interest_day": f"{oi_day:%Y-%m-%d}",
            "commit": experiments.git("rev-parse", "--short", "HEAD"),
        })
    if utc_now() >= tomorrow:
        raise SystemExit("The day has already begun, so this would not be a forecast. Nothing saved.")
    pd.concat([log, pd.DataFrame(rows)]).to_csv(LOG_FILE, index=False)
    main_row = rows[0]
    print(f"24bit | Tomorrow: {main_row['forecast']:.1%} volatility, {main_row['label']}")
    print(f"{tomorrow:%A %d %B %Y} (UTC). 80% range {main_row['low']:.1%} to {main_row['high']:.1%}, "
          f"chance of a WILD day {main_row['wild_chance']:.0%}. Saved in docs/live_log.csv")


def score_log():
    log = pd.read_csv(LOG_FILE, index_col="day", parse_dates=["day"])
    actual = target.daily_table(candles_until_now())["vol"].iloc[:-1]  # today is not over
    done = log.join(actual.rename("actual"), how="inner").dropna(subset=["actual"])
    if done.empty:
        raise SystemExit("No saved forecast has finished its day yet.")
    done["inside_range"] = done["actual"].between(done["low"], done["high"])
    print(done[["version", "forecast", "low", "high", "actual", "inside_range", "wild_chance"]].to_string())
    for version, part in done.groupby("version", sort=False):
        print(f"{version}: QLIKE {evaluate.qlike(part['actual'] ** 2, part['variance']).mean():.3f}, "
              f"RMSE {evaluate.rmse(np.log(part['actual']), np.log(part['forecast'])):.3f}, "
              f"inside the 80% range {part['inside_range'].mean():.0%}, {len(part)} days")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--options", action="store_true")
    choice = parser.parse_args()
    if choice.score:
        score_log()
    else:
        name = "live_options.yaml" if choice.options else "live.yaml"
        save_forecast(yaml.safe_load((data.PROJECT_DIR / "configs" / name).read_text()))


if __name__ == "__main__":
    main()
