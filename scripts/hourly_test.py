"""The one and only test of the frozen hourly net: 10 unseen coins and Bitcoin (docs/rules.md, round 5).

Run:  python scripts/hourly_test.py            forecasts, then the verdict. Refuses to run twice
      python scripts/hourly_test.py --show     prints the verdict of the saved run again
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

from btcvol import data, experiments, hourly, laptop
from hourly_tries import MONTHS, load_coins, read_names

NAME = "hourly_test"
CRASH = pd.Timestamp("2023-08-17")


def make_forecasts(design):
    design_names, wanted = read_names("design"), read_names("unseen") + [data.COIN]
    with ProcessPoolExecutor(8, initializer=hourly.share, initargs=(load_coins(design_names + wanted),)) as pool:
        return {"har": hourly.har_forecasts(pool, wanted, MONTHS),
                "har_together": hourly.together_forecasts(pool, design_names, wanted, MONTHS),
                "net": hourly.net_forecasts(pool, design, design_names, wanted, MONTHS)}


def compare(title, net, har):
    """One line for one group of coins. Returns the change in QLIKE."""
    change = hourly.per_coin(net) / hourly.per_coin(har) - 1
    low, high = hourly.change_range(net, har)
    print(f"  {title:<34} {hourly.per_coin(net):.4f} against {hourly.per_coin(har):.4f}  {change:+.1%}"
          f"  95% range {low:+.1%} to {high:+.1%}")
    return change


def verdict(tables):
    net, har, together = hourly.same_days([tables[name] for name in ("net", "har", "har_together")])
    unseen = read_names("unseen")
    for title, days in [("ALL DAYS", net.index), ("WITHOUT 17 AUGUST 2023 (for information)", net.index.drop(CRASH))]:
        n, h, t = net.loc[days], har.loc[days], together.loc[days]
        print(f"\n{title}, {int(n[unseen].notna().sum().sum())} coin-days and {int(n[data.COIN].notna().sum())} Bitcoin days")
        change = compare("Unseen coins, net against HAR", n[unseen], h[unseen])
        bitcoin = compare("Bitcoin, net against HAR", n[[data.COIN]], h[[data.COIN]])
        compare("Unseen coins, net against pooled", n[unseen], t[unseen])
        compare("Bitcoin, net against pooled", n[[data.COIN]], t[[data.COIN]])
        compare("Unseen coins, pooled against HAR", t[unseen], h[unseen])
        compare("Bitcoin, pooled against HAR", t[[data.COIN]], h[[data.COIN]])
        by_coin = pd.DataFrame({"net": n.mean(), "har": h.mean(), "har_together": t.mean()})
        by_coin["change"] = by_coin["net"] / by_coin["har"] - 1
        by_coin["days"] = n.notna().sum()
        print(by_coin.round(4).to_string())
        years = {}
        for year in range(2022, 2026):
            part = n.index.year == year
            years[year] = {"unseen": hourly.per_coin(n.loc[part, unseen]) / hourly.per_coin(h.loc[part, unseen]) - 1,
                           "bitcoin": n.loc[part, data.COIN].mean() / h.loc[part, data.COIN].mean() - 1}
        years = pd.DataFrame(years)
        print(years.map("{:+.1%}".format).to_string())
        coins_better, years_better = int((by_coin.loc[unseen, "change"] < 0).sum()), int((years.loc["unseen"] < 0).sum())
        wins = change <= -0.01 and coins_better >= 7 and years_better >= 3 and bitcoin <= -0.01
        print(f"  {coins_better} of 10 coins and {years_better} of 4 years better on the unseen coins")
        print(f"  {'THE NET WINS' if wins else 'The net does not win'} by the rule")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    show = parser.parse_args().show
    done = sorted(experiments.RUNS_DIR.glob(f"*_{NAME}"))
    if show:
        tables = {name: pd.read_csv(done[-1] / f"{name}.csv", index_col="day", parse_dates=["day"])
                  for name in ("net", "har", "har_together")}
        return verdict(tables)
    if done:
        raise SystemExit("The test has already been done. The rules allow it only once.")
    commit = experiments.committed_version()
    laptop.check_power()
    with open(data.PROJECT_DIR / "configs" / "hourly_net.yaml") as file:
        config = yaml.safe_load(file)
    tables = make_forecasts(config["design"])
    experiments.save_run(NAME, config, commit, tables)
    verdict(tables)


if __name__ == "__main__":
    main()
