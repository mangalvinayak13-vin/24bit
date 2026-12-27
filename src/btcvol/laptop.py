"""Being kind to the laptop: no long runs on battery, and nothing heavy while the daily forecast is made."""

import subprocess
import time

import pandas as pd


def is_busy_time(now):
    """The daily forecast runs at 05:12 in India. Keep 04:55 to 05:36 free, so that it has the laptop to itself."""
    return "04:55" <= f"{now:%H:%M}" < "05:36"


def wait_for_quiet_time():
    while is_busy_time(pd.Timestamp.now(tz="Asia/Kolkata")):
        time.sleep(30)


def check_power():
    """macOS only. Elsewhere we cannot tell, so we carry on."""
    try:
        answer = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return
    if "Battery Power" in answer:
        raise SystemExit("The laptop is not plugged in. Plug it in before a long run.")
