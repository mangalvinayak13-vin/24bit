"""Running many monthly fits side by side, and saving what came out."""

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd
import yaml

from btcvol import data, evaluate, models, sources, target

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


def load_days(include_locked=False, first_day=data.FIRST_DAY):
    """The daily Bitcoin table, with the outside information added if it was downloaded."""
    days = target.daily_table(data.load_candles(include_locked, first_day))
    return sources.add_other(days) if sources.DAILY_FILE.exists() else days


def run_job(job):
    """One model, one setting, one seed, one month. Every month is trained from scratch."""
    name, number, setting, seed, month = job
    result = evaluate.walk_forward(models.MODELS[name], shared_days, setting, seed, month, month)
    result.insert(0, "model", name)
    result.insert(1, "setting", number)
    result.insert(2, "seed", seed)
    return result


def share(days):
    """Give each worker one copy of the table, instead of sending it along with every job."""
    global shared_days
    shared_days = days


def start_pool(days):
    return ProcessPoolExecutor(initializer=share, initargs=(days,))


def run_setting(pool, name, number, setting, seeds, first_month, last_month):
    """Walk-forward forecasts of one setting for all seeds."""
    months = pd.period_range(first_month, last_month, freq="M")
    jobs = [(name, number, setting, seed, month) for seed in seeds for month in months]
    return pd.concat(pool.map(run_job, jobs))


def save_run(name, config, commit, tables):
    """Write a new folder under runs/. An existing folder is never changed."""
    folder = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    folder.mkdir(parents=True)
    (folder / "settings.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (folder / "info.json").write_text(json.dumps({"commit": commit}, indent=2))
    for file_name, table in tables.items():
        table.to_csv(folder / f"{file_name}.csv")
    print(f"\nSaved in runs/{folder.name}")


def load_run(name):
    """Forecasts from the newest run of an experiment."""
    folder = sorted(RUNS_DIR.glob(f"????-??-??_??????_{name}"))[-1]
    return pd.read_csv(folder / "forecasts.csv", index_col="day", parse_dates=["day"])
