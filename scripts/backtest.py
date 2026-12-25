"""Run one experiment from a settings file and save it in its own folder under runs/.

Run:  python scripts/backtest.py configs/baselines.yaml
"""

import argparse

import pandas as pd
import yaml

from btcvol import data, evaluate, experiments
from btcvol.experiments import MAX_SETTINGS, RUNS_DIR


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

    commit = experiments.committed_version()
    is_final = config.get("final", False)
    for name, options in config["models"].items():
        if len(options["settings"]) > MAX_SETTINGS:
            raise SystemExit(f"{name} has more than {MAX_SETTINGS} settings.")

    # Round 2 may report 2026 once more, for its frozen model, marked as seen before.
    use_locked = is_final or config.get("seen_before", False)
    if use_locked:
        check_final_run(config["name"])
    first_day = config.get("first_day", "2019-01-01")
    coin = config.get("coin", data.COIN)
    days = experiments.load_days(use_locked, first_day, coin=coin)
    extra = experiments.load_all_extra(
        [setting for options in config["models"].values() for setting in options["settings"]],
        first_day, use_locked, coin)
    print(f"{config['name']}: {config['first_month']} to {config['last_month']}")
    with experiments.start_pool(days, extra) as pool:
        forecasts = pd.concat([
            experiments.run_setting(pool, name, number, setting, options.get("seeds", [0]),
                                    config["first_month"], config["last_month"])
            for name, options in config["models"].items()
            for number, setting in enumerate(options["settings"])])

    # One score per model, setting and seed.
    groups = forecasts.groupby(["model", "setting", "seed"], sort=False)
    scores = groups.apply(lambda g: pd.Series({
        "qlike": g["qlike"].mean(),
        "rmse": evaluate.rmse(g["actual_log_vol"], g["log_vol"]),
        "days": len(g),
    })).reset_index()
    scores["days"] = scores["days"].astype(int)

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
            print_feature_verdict(pd.concat([earlier, forecasts.assign(setting=1)]))
        else:
            print_feature_verdict(forecasts)
    if is_final:
        print_final_verdict(forecasts)
    forecasts.index.name = "day"
    experiments.save_run(config["name"], config, commit, {"scores": scores, "forecasts": forecasts})


if __name__ == "__main__":
    main()
