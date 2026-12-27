"""Try designs of the hourly net one at a time, on the design coins only (docs/rules.md, round 5).

Run:  python scripts/hourly_tries.py configs/hourly_tries.yaml

Every change is added to the best design so far, and stays if the score is lower. A second list can go on
where the first one ended (start_after). Changes with only_look are measured but can never be chosen.
"""

import argparse
import ast
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

from btcvol import data, experiments, hourly, laptop

MAX_TRIES = 10
MONTHS = pd.period_range("2022-01", "2025-12", freq="M")


def read_names(name):
    return (data.PROJECT_DIR / "configs" / f"coins_{name}.txt").read_text().split()


def load_coins(names):
    with ProcessPoolExecutor(8) as pool:
        return dict(zip(names, pool.map(hourly.load_coin, names)))


def earlier_tries(name):
    folder = sorted(experiments.RUNS_DIR.glob(f"????-??-??_??????_{name}"))[-1]
    return pd.read_csv(folder / "tries.csv", index_col="number")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    with open(parser.parse_args().config) as file:
        config = yaml.safe_load(file)
    commit = experiments.committed_version()
    laptop.check_power()

    names = read_names("design")
    rows, forecasts = [], {}
    if "start_after" in config:
        old = earlier_tries(config["start_after"])
        best_row = old[old["kept"]].iloc[-1]
        best, best_score, number = ast.literal_eval(best_row["design"]), best_row["qlike"], old.index[-1] + 1
        todo = config["tries"]
    else:
        best, best_score, number = config["start"], float("inf"), 1
        todo = [{"name": "The start", "set": {}}, *config["tries"]]
    if number - 1 + len(todo) > MAX_TRIES:
        raise SystemExit(f"The rules allow at most {MAX_TRIES} tries.")

    with ProcessPoolExecutor(8, initializer=hourly.share, initargs=(load_coins(names),)) as pool:
        har = hourly.har_forecasts(pool, names, MONTHS)
        for one in todo:
            clock = time.time()
            design = {**best, **one["set"]}
            table = hourly.net_forecasts(pool, design, names, names, MONTHS)
            net_scores, har_scores = hourly.same_days([table, har])
            score, rival = hourly.per_coin(net_scores), hourly.per_coin(har_scores)
            kept = score < best_score and not one.get("only_look", False)
            print(f"{number:>2}  {one['name']:<42} QLIKE {score:.4f}  (HAR {rival:.4f}, {score / rival - 1:+.1%})  "
                  f"{'keep' if kept else 'drop'}  {time.time() - clock:.0f}s", flush=True)
            rows.append({"number": number, "name": one["name"], "qlike": score, "har": rival, "kept": kept,
                         "coins_better": int((net_scores.mean() < har_scores.mean()).sum()), "design": design})
            forecasts[number] = table
            if kept:
                best, best_score = design, score
            number += 1
    print(f"Best so far: {best_score:.4f} {best}")
    experiments.save_run(config["name"], config, commit, {
        "tries": pd.DataFrame(rows).set_index("number"), "har": har,
        "forecasts": pd.concat([table.assign(number=n) for n, table in forecasts.items()])})


if __name__ == "__main__":
    main()
