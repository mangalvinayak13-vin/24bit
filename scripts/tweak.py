"""One try of the weight agent (rules: docs/rules.md). Shows 2022-2024 only, and keeps a log.

Run:  python scripts/tweak.py '{"after_training": [{"part": "all", "times": 0.95}]}' "why this try"
      python scripts/tweak.py --final 7      scores try 7 on 2025 as well. Works once.
"""

import argparse
import json

import pandas as pd
import yaml

from btcvol import data, evaluate, experiments

FOLDER = experiments.RUNS_DIR / "weight_agent"
MAX_TRIES = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tweak", nargs="?")
    parser.add_argument("reason", nargs="?", default="")
    parser.add_argument("--final", type=int)
    options = parser.parse_args()
    config = yaml.safe_load((data.PROJECT_DIR / "configs" / "weight_agent.yaml").read_text())
    FOLDER.mkdir(parents=True, exist_ok=True)
    log_file = FOLDER / "tries.jsonl"
    log = [json.loads(line) for line in log_file.read_text().splitlines()] if log_file.exists() else []
    if (FOLDER / "final.csv").exists():
        raise SystemExit("The final choice was already scored. No more tries.")

    # Cut the table at the end of 2024, so 2025 is not even loaded during the search.
    days = experiments.load_days()
    if options.final is not None:
        with experiments.start_pool(days) as pool:
            tables = [experiments.run_setting(pool, "lstm", number, {**config["start"], **log[number]["tweak"]},
                                              config["seeds"], "2022-01", "2025-12") for number in (0, options.final)]
        pd.concat(tables).rename_axis("day").to_csv(FOLDER / "final.csv")
        for name, pick in {"2022-2025": slice(None), "2025": slice("2025-01-01", None)}.items():
            before, after = [table.sort_index().loc[pick] for table in tables]
            better = int((after.groupby("seed")["qlike"].mean() < before.groupby("seed")["qlike"].mean()).sum())
            print(f"{name}: {before['qlike'].mean():.4f} -> {after['qlike'].mean():.4f}, better for {better} of 5 seeds")
        print("Rule:", evaluate.keep_idea(*tables))
        return

    if len(log) >= MAX_TRIES + 1:  # try 0 is the untouched net
        raise SystemExit("All 30 tries are used.")
    tweak = json.loads(options.tweak)
    if not set(tweak) <= {"before_training", "after_training"}:
        raise SystemExit("Only weights may be changed: before_training and after_training.")
    with experiments.start_pool(days.loc[:"2024-12-31"]) as pool:
        table = experiments.run_setting(pool, "lstm", len(log), {**config["start"], **tweak},
                                        config["seeds"], "2022-01", "2024-12")
    result = {"try": len(log), "tweak": tweak, "reason": options.reason, "qlike_2022_2024": round(table["qlike"].mean(), 5),
              "by_year": table.groupby(table.index.year)["qlike"].mean().round(4).to_dict(),
              "by_seed": table.groupby("seed")["qlike"].mean().round(4).tolist()}
    with open(log_file, "a") as file:
        file.write(json.dumps(result) + "\n")
    table.rename_axis("day").to_csv(FOLDER / f"try_{len(log):02d}.csv")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
