"""Save tomorrow's forecast, score the finished days and commit the log. Runs by itself every day.

Started at 05:12 in India by scripts/install_daily.py. If the laptop slept and it is too late, nothing
is saved: a missed day stays empty.
"""

import subprocess
import sys
import time

import pandas as pd

from btcvol import data, experiments

OPENS, CLOSES = pd.Timedelta(hours=23, minutes=40), pd.Timedelta(hours=23, minutes=58)  # UTC
LOG = "docs/live_log.csv"


def utc_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def in_time():
    now = utc_now()
    return OPENS <= now - now.normalize() < CLOSES


def run(*words):
    """Run one of our scripts. True if it worked."""
    print(f"{utc_now():%Y-%m-%d %H:%M:%S} UTC  {' '.join(words)}", flush=True)
    try:
        return subprocess.run([sys.executable, *words], cwd=data.PROJECT_DIR, timeout=600).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def try_until_closing(*steps):
    """Do the steps in order. If one fails, for example without internet, start again until it is too late."""
    while in_time():
        if all(run(*step) for step in steps):
            return True
        time.sleep(30)
    return False


def tell(message):
    """A small message on the screen (macOS)."""
    print(message, flush=True)
    subprocess.run(["osascript", "-e", f'display notification "{message}" with title "24bit"'], check=False)


def main():
    if not in_time():
        tell("Too late or too early for a forecast. Nothing was saved.")
        return
    # The main forecast goes first and on its own, so the challenger can never get in its way.
    saved = try_until_closing(["scripts/download_other.py"], ["scripts/live.py"])
    challenger = try_until_closing(["scripts/download_options.py"], ["scripts/live.py", "--options"])
    if saved or challenger:
        experiments.git("add", LOG)
        experiments.git("commit", "-m", f"Save the live forecast made on {utc_now():%Y-%m-%d}", "--", LOG)
    run("scripts/live.py", "--score")  # on the first day there is nothing to score yet
    tell(f"Main forecast {'saved' if saved else 'MISSED'}, challenger {'saved' if challenger else 'MISSED'}.")


if __name__ == "__main__":
    main()
