"""Does the LSTM learn more from an example every 12, 6, 3 or 1 hours? Rules: docs/rules.md, step 3.

Each interval is compared with the once-a-day LSTM, and also with a once-a-day LSTM that takes
the same number of training steps. That separates more examples from more training.

Run:  python scripts/shorter_intervals.py configs/lstm_intervals.yaml
"""

import sys

import pandas as pd
import yaml

from btcvol import evaluate, experiments, fast_lstm


def main():
    config = yaml.safe_load(open(sys.argv[1]))
    commit = experiments.committed_version()
    days = experiments.load_days()
    extra = experiments.load_all_extra([{"every_hours": hours} for hours in config["every_hours"]])
    setting, log, forecasts = config["setting"], [], []

    def run(name, setting, epochs, examples, is_idea=True):
        table = fast_lstm.walk_forward(days, extra, setting, config["seeds"], "2022-01", "2025-12", epochs)
        table["setting"] = len(forecasts)
        forecasts.append(table)
        keep, reason = evaluate.keep_idea(forecasts[0], table)
        log.append({"number": len(forecasts) - 1, "idea": name, "keep": keep and is_idea,
                    "result": reason, "qlike": table["qlike"].mean(), "examples": examples, "setting": str(setting)})
        print(f"{'KEEP' if log[-1]['keep'] else 'drop'}  {name:<44} {reason}", flush=True)

    per_year = 365
    run("once a day", setting, setting["epochs"], per_year, is_idea=False)
    for hours in config["every_hours"]:
        times = 24 // hours
        run(f"every {hours} hours", {**setting, "every_hours": hours}, setting["epochs"], per_year * times)
        run(f"once a day, as many steps as every {hours} hours", setting, setting["epochs"] * times, per_year,
            is_idea=False)  # only shown for comparison
    forecasts = pd.concat(forecasts)
    forecasts.index.name = "day"
    experiments.save_run(config["name"], config, commit,
                         {"ideas": pd.DataFrame(log).set_index("number"), "forecasts": forecasts}, start=setting)


if __name__ == "__main__":
    main()
