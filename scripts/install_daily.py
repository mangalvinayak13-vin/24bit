"""Make this Mac run scripts/daily.py every day at 05:12 (India time), or stop doing so.

Run:  python scripts/install_daily.py            starts it
      python scripts/install_daily.py --remove   stops it

The Mac must be on or asleep, plugged in, online and logged in. To wake it by itself, run once:
      sudo pmset repeat wakeorpoweron MTWRFSU 05:08:00
"""

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from btcvol import data

NAME = "in.24bit.daily"
FILE = Path.home() / "Library" / "LaunchAgents" / f"{NAME}.plist"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove", action="store_true")
    parser.add_argument("--time", default="05:12", help="only for testing")
    choice = parser.parse_args()
    user = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", f"{user}/{NAME}"], capture_output=True)  # stop an older one
    if choice.remove:
        FILE.unlink(missing_ok=True)
        print("The daily forecast is off.")
        return
    hour, minute = map(int, choice.time.split(":"))
    log = str(data.PROJECT_DIR / "runs" / "daily_job.txt")
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(plistlib.dumps({
        "Label": NAME,
        # caffeinate keeps the Mac awake until the script is done.
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", sys.executable, "-W", "ignore",
                             str(data.PROJECT_DIR / "scripts" / "daily.py")],
        "EnvironmentVariables": {"PYTHONPATH": str(data.PROJECT_DIR / "src")},
        "WorkingDirectory": str(data.PROJECT_DIR),
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }))
    subprocess.run(["launchctl", "bootstrap", user, str(FILE)], check=True)
    print(f"The daily forecast runs at {choice.time}. Its messages go to runs/daily_job.txt")


if __name__ == "__main__":
    main()
