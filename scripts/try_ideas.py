"""Try a list of ideas one at a time and apply the keep-or-drop rule from docs/rules.md.

An idea that is kept stays in while the next is tried.

Run:  python scripts/try_ideas.py configs/har_ideas.yaml
"""

import argparse

import pandas as pd
import yaml

from btcvol import evaluate, experiments


def apply_idea(setting, idea):
    """A copy of the setting with the idea's features added or removed and options changed."""
    features = [f for f in setting.get("features", []) if f not in idea.get("remove", [])]
    features += [f for f in idea.get("add", []) if f not in features]
    return {**setting, "features": features, **idea.get("set", {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    with open(parser.parse_args().config) as file:
        config = yaml.safe_load(file)
    commit = experiments.committed_version()
    first_day = config.get("first_day", "2019-01-01")
    days = experiments.load_days(first_day=first_day, with_fine=config.get("fine", False))
    extra = experiments.load_all_extra([idea.get("set", {}) for idea in config["ideas"]], first_day)

    log, forecasts = [], []
    with experiments.start_pool(days, extra) as pool:
        def run(number, setting):
            return experiments.run_setting(pool, config["model"], number, setting,
                                           config.get("seeds", [0]), "2022-01", "2025-12")
        if "start_after" in config:
            # Begin where an earlier list ended. Its forecasts are reused, because the same
            # settings and seeds always give the same forecasts.
            best, best_run = experiments.load_result(config["start_after"])
            best_run = best_run.assign(setting=0)
        else:
            best = config["start"]
            best_run = run(0, best)
        start = best
        forecasts.append(best_run)
        print(f"{config['name']}: start {best_run['qlike'].mean():.4f}  {best}", flush=True)
        for number, idea in enumerate(config["ideas"], start=1):
            setting = apply_idea(best, idea)
            result = run(number, setting)
            keep, reason = evaluate.keep_idea(best_run, result)
            if idea.get("compare_only"):
                keep = False  # shown next to the ideas, but not an idea itself
            print(f"  {'KEEP' if keep else 'drop'}  {idea['name']:<28} {reason}", flush=True)
            log.append({"number": number, "idea": idea["name"], "keep": keep, "result": reason,
                        "qlike": result["qlike"].mean(), "setting": str(setting)})
            forecasts.append(result)
            # In a study every idea is compared with the start, so its members compete.
            if keep and not config.get("study"):
                best, best_run = setting, result
    print(f"End: {best_run['qlike'].mean():.4f}  {best}")
    forecasts = pd.concat(forecasts)
    forecasts.index.name = "day"
    experiments.save_run(config["name"], config, commit,
                         {"ideas": pd.DataFrame(log).set_index("number"), "forecasts": forecasts}, start=start)


if __name__ == "__main__":
    main()
