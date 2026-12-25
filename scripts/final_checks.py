"""The final checks from docs/rules.md. Everything is measured on 2022-2025.

Run:  python scripts/final_checks.py remove     which parts are not needed?
      python scripts/final_checks.py earlier    the same choices with earlier years only
      python scripts/final_checks.py luck       could the best of so many ideas be luck?
      python scripts/final_checks.py rivals     against round 1 and DVOL alone
      python scripts/final_checks.py averages   does mixing in another model help?
"""

import argparse

import pandas as pd
import yaml
from try_ideas import apply_idea

from btcvol import data, evaluate, experiments

FIRST, LAST = "2022-01", "2025-12"


def read_config(name):
    return yaml.safe_load((data.PROJECT_DIR / "configs" / f"{name}.yaml").read_text())


def forecast_har(pool, settings, last=LAST):
    """Forecasts of several HAR settings at once."""
    jobs = [("har", n, s, 0, m) for n, s in enumerate(settings) for m in pd.period_range(FIRST, last, freq="M")]
    table = pd.concat(pool.map(experiments.run_job, jobs, chunksize=12))
    return [part for _, part in table.groupby("setting")]


def compare(name, model, rival):
    difference = model.groupby(level=0)["qlike"].mean() - rival.groupby(level=0)["qlike"].mean()
    low, high = evaluate.difference_range(difference)
    print(f"  {name:<32} {rival['qlike'].mean():.4f}   ours minus it {difference.mean():+.4f}, "
          f"95% range {low:+.4f} to {high:+.4f}")


def remove_parts(pool, setting, last=LAST, show=print):
    """Take out the part that is missed least while the score stays within 1% of the best."""
    full = forecast_har(pool, [setting], last)[0]
    limit = full["qlike"].mean() * 1.01
    show(f"All parts: {full['qlike'].mean():.4f}. Staying below {limit:.4f}")
    parts = list(setting["features"])
    while parts:
        options = [{**setting, "features": [f for f in setting["features"] if f != part]} for part in parts]
        scores = [table["qlike"].mean() for table in forecast_har(pool, options, last)]
        for part, score in zip(parts, scores):
            show(f"    without {part:<16} {score:.4f}")
        least_missed = min(range(len(parts)), key=lambda i: scores[i])
        if scores[least_missed] > limit:
            break
        show(f"  Removed {parts[least_missed]}: {scores[least_missed]:.4f}")
        setting = options[least_missed]
        parts.pop(least_missed)
    show(f"Left: {setting}")
    return setting


def choose_before(pool, config, year):
    """Repeat every HAR choice with the years before `year`, then return that setting."""
    last = f"{year - 1}-12"
    settings = read_config(config["settings_run"])["models"]["har"]["settings"]
    tables = forecast_har(pool, settings, last)
    best = min(range(len(settings)), key=lambda i: tables[i]["qlike"].mean())
    setting, table = settings[best], tables[best]
    for name in config["idea_lists"]:
        for idea in read_config(name)["ideas"]:
            option = apply_idea(setting, idea)
            result = forecast_har(pool, [option], last)[0]
            if evaluate.keep_idea(table, result)[0]:
                setting, table = option, result
    return remove_parts(pool, setting, last, show=lambda text: None)


def earlier_years(pool, config):
    real = experiments.load_run(config["frozen_run"])
    round_1 = experiments.load_run("feature_4_volume").query("model == 'har'")
    honest = []
    for year in (2023, 2024, 2025):
        setting = choose_before(pool, config, year)
        result = forecast_har(pool, [setting])[0]
        result = result[result.index.year == year]
        honest.append(result)
        print(f"  {year}: chosen with earlier years {result['qlike'].mean():.4f}, "
              f"with all years {real[real.index.year == year]['qlike'].mean():.4f}, "
              f"round 1 HAR {round_1[round_1.index.year == year]['qlike'].mean():.4f}\n"
              f"        {setting}", flush=True)
    honest = pd.concat(honest)
    same_days = real[real.index.year >= 2023]
    print(f"2023-2025: {honest['qlike'].mean():.4f} against {same_days['qlike'].mean():.4f} with hindsight")
    compare("round 1 HAR, 2023-2025", honest, round_1[round_1.index.year >= 2023])


def luck(config):
    """One column of daily scores per idea ever tried. Seeds are averaged."""
    best = experiments.load_run(config["frozen_run"])
    ideas = {}
    for name in config["round_2_runs"]:
        run = experiments.load_run(name)
        for number, table in run.groupby("setting"):
            ideas[f"{name} {number}"] = table.groupby(level=0)["qlike"].mean()
    ideas = pd.DataFrame(ideas)
    round_1 = {"round 1 HAR": experiments.load_run("feature_4_volume").query("model == 'har'"),
               "round 1 LSTM": experiments.load_run("feature_3_negative_return").query("model == 'lstm' and setting == 1")}
    print(f"{ideas.shape[1]} forecasts tried in round 2. Candidate {best['qlike'].mean():.4f}")
    for name, table in round_1.items():
        gain, lucky, chance, fair_chance = evaluate.luck_check(table.groupby(level=0)["qlike"].mean(), ideas)
        print(f"  Against {name}: best gain {gain:.4f}. Luck alone reaches {lucky:.4f} one time in 20, "
              f"and this much {chance:.1%} of the time.\n"
              f"    Each gain divided by its own uncertainty: {fair_chance:.1%} of the time")


def averages(config):
    """Half our model, half another one. Models that make different mistakes can cancel them out."""
    ours = experiments.load_run(config["frozen_run"])
    print(f"Ours {ours['qlike'].mean():.4f}")
    for name in config["mix_with"]:
        run = experiments.load_run(name)
        other = run[run["setting"] == run.groupby("setting")["qlike"].mean().idxmin()]  # its best one
        other = evaluate.average_forecasts([part for _, part in other.groupby("seed")])
        mixed = evaluate.average_forecasts([ours, other])
        keep, reason = evaluate.keep_idea(ours, mixed)
        print(f"  {'KEEP' if keep else 'drop'}  with {name:<18} (alone {other['qlike'].mean():.4f})  {reason}")


def rivals(pool, config):
    best = experiments.load_run(config["frozen_run"])
    base = {"window": 1095, "average": "vol"}
    dvol, dvol_weekend = forecast_har(pool, [{**base, "features": ["dvol"], "only_features": True},
                                             {**base, "features": ["dvol", "sat_sun"], "only_features": True}])
    round_1 = experiments.load_run("feature_4_volume").query("model == 'har'")
    lstm = experiments.load_run("feature_3_negative_return").query("model == 'lstm' and setting == 1")
    print(f"Ours {best['qlike'].mean():.4f}")
    for name, table in {"round 1 HAR": round_1, "round 1 LSTM": lstm, "DVOL alone": dvol,
                        "DVOL + weekend switches": dvol_weekend}.items():
        compare(name, best, table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["remove", "earlier", "luck", "rivals", "averages"])
    parser.add_argument("--config", default="final_checks")
    options = parser.parse_args()
    check, config = options.check, read_config(options.config)
    if check in ("luck", "averages"):
        {"luck": luck, "averages": averages}[check](config)
        return
    # The candidate, or the ideas it came from, may use extra examples.
    wanted = [experiments.load_result(config["candidate"])[0]]
    wanted += [idea.get("set", {}) for name in config["idea_lists"] for idea in read_config(name)["ideas"]]
    with experiments.start_pool(experiments.load_days(), experiments.load_all_extra(wanted)) as pool:
        if check == "remove":
            remove_parts(pool, wanted[0])
        else:
            {"earlier": earlier_years, "rivals": rivals}[check](pool, config)


if __name__ == "__main__":
    main()
