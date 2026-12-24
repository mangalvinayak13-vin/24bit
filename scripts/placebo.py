"""How often does pure luck pass our keep-or-drop rule? HAR gets one column of random numbers.

Run:  python scripts/placebo.py     (about a minute)
"""

import numpy as np
import pandas as pd
import yaml

from btcvol import data, evaluate, experiments, models

TRIES = 200


def make_noise(number, length, slow):
    """Unrelated numbers, or slow-moving ones (each day keeps 97% of the day before)."""
    noise = np.random.default_rng(number).normal(size=length)
    if slow:
        noise = pd.Series(noise).ewm(alpha=0.03).mean().to_numpy()
    return noise / noise.std()


def one_try(job):
    number, slow, setting = job
    days = experiments.shared_days.copy()
    if number is not None:
        days["placebo"] = make_noise(number, len(days), slow)
        setting = {**setting, "features": setting["features"] + ["placebo"]}
    return evaluate.walk_forward(models.MODELS["har"], days, setting, 0, "2022-01", "2025-12").assign(seed=0)


def main():
    config = yaml.safe_load((data.PROJECT_DIR / "configs" / "har_ideas.yaml").read_text())
    with experiments.start_pool(experiments.load_days()) as pool:
        without = pool.submit(one_try, (None, False, config["start"])).result()
        for slow in (False, True):
            jobs = [(number, slow, config["start"]) for number in range(TRIES)]
            results = list(pool.map(one_try, jobs, chunksize=5))
            passed = sum(evaluate.keep_idea(without, result)[0] for result in results)
            changes = [result["qlike"].mean() / without["qlike"].mean() - 1 for result in results]
            print(f"{'slow-moving' if slow else 'unrelated'} numbers: {passed} of {TRIES} passed. "
                  f"Luckiest change {min(changes):+.1%}, typical {np.median(changes):+.1%}")


if __name__ == "__main__":
    main()
