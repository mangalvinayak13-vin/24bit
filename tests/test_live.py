"""The live script must refuse anything that would spoil the only clean test."""

import sys

import numpy as np
import pandas as pd
import pytest

from btcvol import data, options, sources

sys.path.insert(0, str(data.PROJECT_DIR / "scripts"))
import daily  # noqa: E402
import live  # noqa: E402


def set_clock(monkeypatch, moment):
    monkeypatch.setattr(live, "utc_now", lambda: pd.Timestamp(moment))


def candles_until(moment):
    times = pd.date_range("2024-01-01", moment, freq="5min", tz="UTC", inclusive="left")
    random = np.random.default_rng(0)
    return pd.DataFrame({"time": times, "close": 100 * np.exp(np.cumsum(random.normal(0, 0.001, len(times)))),
                         "volume": 1.0, "trades": 5, "bought": 0.5})


@pytest.mark.parametrize("now, candles_end, message", [
    ("2024-01-10 21:45", "2024-01-10 21:45", "Too early"),
    ("2024-01-10 23:50", "2024-01-10 23:05", "end of the day is missing"),
])
def test_refuses_an_early_run_or_missing_candles(monkeypatch, tmp_path, now, candles_end, message):
    set_clock(monkeypatch, now)
    monkeypatch.setattr(live, "candles_until_now", lambda: candles_until(candles_end))
    monkeypatch.setattr(live, "LOG_FILE", tmp_path / "log.csv")
    with pytest.raises(SystemExit, match=message):
        live.save_forecast({})
    assert not (tmp_path / "log.csv").exists()


def test_refuses_old_outside_data(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "DVOL_FILE", tmp_path / "dvol.csv")
    monkeypatch.setattr(sources, "DAILY_FILE", tmp_path / "daily.csv")
    now = pd.Timestamp("2024-01-10 23:50")
    pd.DataFrame({"known_at": ["2024-01-11 00:00"], "close": [60]}).to_csv(tmp_path / "dvol.csv", index=False)
    pd.DataFrame({"day": ["2024-01-10"], "open_interest": [1.0]}).to_csv(tmp_path / "daily.csv", index=False)
    assert live.check_sources(now)[1] == pd.Timestamp("2024-01-10")
    pd.DataFrame({"day": ["2024-01-09"], "open_interest": [1.0]}).to_csv(tmp_path / "daily.csv", index=False)
    with pytest.raises(SystemExit, match="Old data"):
        live.check_sources(now)


def test_the_challenger_needs_todays_option_prices(monkeypatch, tmp_path):
    monkeypatch.setattr(options, "DAILY_FILE", tmp_path / "options.csv")
    pd.DataFrame({"day": ["2024-01-09", "2024-01-10"], "iv_near": 50.0}).to_csv(tmp_path / "options.csv", index=False)
    live.check_options(pd.Timestamp("2024-01-10 23:50"))
    with pytest.raises(SystemExit, match="Old option prices"):
        live.check_options(pd.Timestamp("2024-01-11 23:50"))


@pytest.mark.parametrize("now, expected", [("2024-01-10 23:39", False), ("2024-01-10 23:41", True),
                                           ("2024-01-10 23:59", False), ("2024-01-11 04:00", False)])
def test_the_daily_job_only_works_in_its_window(monkeypatch, now, expected):
    monkeypatch.setattr(daily, "utc_now", lambda: pd.Timestamp(now))
    assert daily.in_time() == expected
