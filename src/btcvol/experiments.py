"""Running many monthly fits side by side, and saving what came out."""

import ast
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd
import yaml

from btcvol import data, evaluate, fine, models, sources, target

RUNS_DIR = data.PROJECT_DIR / "runs"
MAX_SETTINGS = 30  # the same limit for every method, see docs/rules.md


def git(*words):
    return subprocess.run(["git", *words], cwd=data.PROJECT_DIR, capture_output=True,
                          text=True, check=True).stdout.strip()


def committed_version():
    """The commit is saved with each run, which is only true if everything is committed."""
    if git("status", "--porcelain"):
        raise SystemExit("Please commit your changes first, so this run can be repeated.")
    return git("rev-parse", "HEAD")


def load_days(include_locked=False, first_day=data.FIRST_DAY, with_fine=False, coin=data.COIN):
    """The daily table of the coin we forecast, with the outside information added if it was downloaded."""
    days = target.daily_table(data.load_candles(include_locked, first_day, coin))
    if with_fine:
        days = fine.add_fine(days)
    return sources.add_other(days, coin=coin) if sources.DAILY_FILE.exists() else days


def load_extra(job):
    """One extra table to learn from."""
    kind, value, first_day, include_locked, main_coin = job
    if kind == "hour":
        table = target.daily_table(data.load_candles(include_locked, first_day, main_coin), start_hour=value)
        return kind, value, sources.add_other(table, start_hour=value, coin=main_coin)
    # Futures, options and US markets are the same for every coin, so the Bitcoin values are used.
    return kind, 0, sources.add_other(target.daily_table(data.load_candles(include_locked, first_day, coin=value)))


def load_all_extra(settings, first_day=data.FIRST_DAY, include_locked=False, coin=data.COIN):
    """The extra tables needed by a list of settings."""
    settings = list(settings) + [setting["on_har"] for setting in settings if "on_har" in setting]
    every = [setting["every_hours"] for setting in settings if "every_hours" in setting]
    jobs = [("hour", hour, first_day, include_locked, coin)
            for hour in range(1, 24) if any(hour % e == 0 for e in every)]
    kinds = {setting["coins"] for setting in settings if setting.get("coins")}
    if len(kinds) > 1:
        raise ValueError("Use the five coins or the thirty, not both in one run.")
    if kinds:
        others = data.many_coins() if kinds == {"many"} else data.OTHER_COINS
        jobs += [("coin", other, first_day, include_locked, coin) for other in others]
    if not jobs:
        return []
    with ProcessPoolExecutor(6) as pool:
        return list(pool.map(load_extra, jobs))


def run_job(job):
    """One model, one setting, one seed, one month. Every month is trained from scratch."""
    name, number, setting, seed, month = job
    result = evaluate.walk_forward(models.MODELS[name], shared_days, setting, seed, month, month,
                                   shared_extra)
    result.insert(0, "model", name)
    result.insert(1, "setting", number)
    result.insert(2, "seed", seed)
    return result


def share(days, extra):
    """Give each worker one copy of the tables, instead of sending them along with every job."""
    global shared_days, shared_extra
    shared_days, shared_extra = days, extra


def start_pool(days, extra=()):
    return ProcessPoolExecutor(initializer=share, initargs=(days, extra))


def run_setting(pool, name, number, setting, seeds, first_month, last_month):
    """Walk-forward forecasts of one setting for all seeds."""
    months = pd.period_range(first_month, last_month, freq="M")
    jobs = [(name, number, setting, seed, month) for seed in seeds for month in months]
    return pd.concat(pool.map(run_job, jobs))


def save_run(name, config, commit, tables, **info):
    """Write a new folder under runs/. An existing folder is never changed."""
    folder = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    folder.mkdir(parents=True)
    (folder / "settings.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (folder / "info.json").write_text(json.dumps({"commit": commit, **info}, indent=2))
    for file_name, table in tables.items():
        table.to_csv(folder / f"{file_name}.csv")
    print(f"\nSaved in runs/{folder.name}")


def load_result(name):
    """Where an earlier list of ideas ended: its best setting and that setting's forecasts."""
    folder = sorted(RUNS_DIR.glob(f"????-??-??_??????_{name}"))[-1]
    kept = pd.read_csv(folder / "ideas.csv", index_col="number").query("keep")
    forecasts = load_run(name)
    if len(kept):
        # In a list the ideas build on each other, so the last one kept is the end point. In a
        # study they compete, so it is the best one.
        study = yaml.safe_load((folder / "settings.yaml").read_text()).get("study")
        end = kept["qlike"].idxmin() if study else kept.index[-1]
        return ast.literal_eval(kept.loc[end, "setting"]), forecasts[forecasts["setting"] == end]
    # Nothing was kept, so it ended where it began.
    start = json.loads((folder / "info.json").read_text()).get("start")
    start = start or yaml.safe_load((folder / "settings.yaml").read_text())["start"]
    return start, forecasts[forecasts["setting"] == 0]


def load_run(name):
    """Forecasts from the newest run of an experiment."""
    folder = sorted(RUNS_DIR.glob(f"????-??-??_??????_{name}"))[-1]
    return pd.read_csv(folder / "forecasts.csv", index_col="day", parse_dates=["day"])
