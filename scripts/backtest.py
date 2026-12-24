"""Run one experiment from a settings file and save it in its own folder under runs/.

Run:  python scripts/backtest.py configs/baselines.yaml
"""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd
import yaml

from btcvol import data, evaluate, models, target

RUNS_DIR = data.PROJECT_DIR / "runs"
MAX_SETTINGS = 10  # the same limit for every method, see docs/rules.md


def git(*words):
    return subprocess.run(["git", *words], cwd=data.PROJECT_DIR, capture_output=True,
                          text=True, check=True).stdout.strip()


def run_job(job):
    """One model, one setting, one seed, one month. Jobs run side by side.

    Every month is trained from scratch, so the order of the jobs does not matter.
    """
    days, name, number, setting, seed, month = job
    result = evaluate.walk_forward(models.MODELS[name], days, setting, seed, month, month)
    result.insert(0, "model", name)
    result.insert(1, "setting", number)
    result.insert(2, "seed", seed)
    return result


def check_final_run(name):
    """The locked data may be used once only."""
    if list(RUNS_DIR.glob(f"*_{name}")):
        raise SystemExit("The final run has already been done. The rules allow it only once.")


def load_earlier_run(name, setting):
    """Forecasts of one setting from the newest run of an earlier experiment.

    The same settings and seed always give the same forecasts, so a feature test can
    reuse the "without" half from the test before it instead of computing it again.
    """
    folder = sorted(RUNS_DIR.glob(f"*_{name}"))[-1]
    old = pd.read_csv(folder / "forecasts.csv", index_col="day", parse_dates=["day"])
    print(f"Reusing setting {setting} of runs/{folder.name} as 'without'")
    return old[old["setting"] == setting].assign(setting=0)


def print_feature_verdict(forecasts):
    """In a feature test, setting 0 is without the feature and setting 1 is with it."""
    print()
    for name, table in forecasts.groupby("model", sort=False):
        # HAR is judged by day and year, the LSTM by seed.
        by = table.index if name == "har" else table["seed"]
        scores = table.groupby([by, "setting"])["qlike"].mean().unstack()
        rule = evaluate.keep_for_har if name == "har" else evaluate.keep_for_lstm
        keep, reason = rule(scores[0], scores[1])
        print(f"{name}: {'KEEP' if keep else 'DROP'} the feature ({reason})")


def print_final_verdict(forecasts):
    """LSTM against HAR on the locked data. Setting 0 of each is the contender."""
    main_setting = forecasts[forecasts["setting"] == 0]
    har = main_setting.loc[main_setting["model"] == "har", "qlike"]
    lstm = main_setting[main_setting["model"] == "lstm"].groupby(level="day")["qlike"].mean()
    difference = lstm - har  # one number per day, below zero means the LSTM was better
    low, high = evaluate.difference_range(difference)
    print(f"\nLSTM minus HAR: {difference.mean():+.4f} QLIKE, 95% range {low:+.4f} to {high:+.4f}")
    print("The LSTM beats HAR." if difference.mean() < 0 else "The LSTM does not beat HAR.")
    if low < 0 < high:
        print("The range includes zero, so the difference could be luck.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    path = parser.parse_args().config
    with open(path) as file:
        config = yaml.safe_load(file)

    # The run records the git commit, which is only true if everything is committed.
    if git("status", "--porcelain"):
        raise SystemExit("Please commit your changes first, so this run can be repeated.")
    commit = git("rev-parse", "HEAD")
    is_final = config.get("final", False)
    if is_final:
        check_final_run(config["name"])
    for name, options in config["models"].items():
        if len(options["settings"]) > MAX_SETTINGS:
            raise SystemExit(f"{name} has more than {MAX_SETTINGS} settings.")

    days = target.daily_table(data.load_candles(include_locked=is_final))
    months = pd.period_range(config["first_month"], config["last_month"], freq="M")
    jobs = [(days, name, number, setting, seed, month)
            for name, options in config["models"].items()
            for number, setting in enumerate(options["settings"])
            for seed in options.get("seeds", [0])
            for month in months]
    print(f"{config['name']}: {len(jobs)} monthly fits, "
          f"{config['first_month']} to {config['last_month']}")
    with ProcessPoolExecutor() as pool:
        forecasts = pd.concat(pool.map(run_job, jobs))

    # One score per model, setting and seed.
    groups = forecasts.groupby(["model", "setting", "seed"], sort=False)
    scores = groups.apply(lambda g: pd.Series({
        "qlike": g["qlike"].mean(),
        "rmse": evaluate.rmse(g["actual_log_vol"], g["log_vol"]),
        "days": len(g),
    })).reset_index()
    scores["days"] = scores["days"].astype(int)

    folder = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{config['name']}"
    folder.mkdir(parents=True)  # stops if the folder exists, so old runs are never changed
    (folder / "settings.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    info = {"commit": commit, "config_file": path,
            "seeds": {name: options.get("seeds", [0]) for name, options in config["models"].items()},
            "last_candle": str(days.index[-1].date())}
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    scores.to_csv(folder / "scores.csv", index=False)
    forecasts.index.name = "day"
    forecasts.to_csv(folder / "forecasts.csv")

    # Average over seeds, then show the settings of each model from best to worst.
    average = scores.groupby(["model", "setting"], sort=False)[["qlike", "rmse"]].mean().reset_index()
    for name, options in config["models"].items():
        table = average[average["model"] == name].sort_values("qlike")
        print(f"\n{name}")
        for row in table.itertuples():
            print(f"  QLIKE {row.qlike:.4f}  RMSE {row.rmse:.4f}  {options['settings'][row.setting]}")
    if config.get("feature_test"):
        if "without_run" in config:
            earlier = load_earlier_run(config["without_run"], config["without_setting"])
            forecasts = pd.concat([earlier, forecasts.assign(setting=1)])
        print_feature_verdict(forecasts)
    if is_final:
        print_final_verdict(forecasts)
    print(f"\nSaved in runs/{folder.name}")


if __name__ == "__main__":
    main()
