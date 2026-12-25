import json

import numpy as np
import pandas as pd
import pytest

from btcvol import options


def trade(name, iv, moment="2025-01-10 22:00", price=100_000):
    return {"timestamp": pd.Timestamp(moment).value // 10**6, "instrument_name": name, "iv": iv, "index_price": price}


def test_distance_and_time_left():
    row = options.describe(pd.DataFrame([trade("BTC-12JAN25-110000-C", 50.0)])).iloc[0]
    days = 1 + 10 / 24  # from the 10th at 22:00 to the 12th at 08:00
    assert row["days_left"] == pytest.approx(days)
    assert row["distance"] == pytest.approx(np.log(1.1) / (0.5 * np.sqrt(days / 365)))


def test_clues_use_the_right_options():
    rows = [trade("BTC-12JAN25-100000-C", 40.0)] * 5       # ends soon, close to today's price
    rows += [trade("BTC-17JAN25-100000-P", 50.0)] * 5      # a week away
    rows += [trade("BTC-28MAR25-100000-C", 60.0)] * 5      # months away
    rows += [trade("BTC-17JAN25-93000-P", 58.0)] * 5       # insurance against a fall
    rows += [trade("BTC-17JAN25-107000-C", 53.0)] * 5      # the same distance up
    rows += [trade("BTC-17JAN25-100000-P", 999.0)] * 9     # broken values
    clues = options.day_clues(pd.DataFrame(rows))
    assert clues == pytest.approx({"iv_near": 40, "iv_weeks": 50, "iv_months": 60, "crash_price": 5 / 50})
    assert np.isnan(options.day_clues(pd.DataFrame(rows[:4]))["iv_near"])  # four trades are too few


def test_download_joins_pages_without_losing_or_repeating_trades(monkeypatch, tmp_path):
    """Pages of 3 trades, where three trades share one millisecond across a page border."""
    day = pd.Timestamp("2025-01-10")
    start = int((day + options.WINDOW[0]).timestamp() * 1000)
    trades = [{"trade_id": str(i), "timestamp": start + t, "instrument_name": "BTC-12JAN25-100000-C", "iv": 50.0,
               "index_price": 1.0} for i, t in enumerate([0, 1, 5, 5, 5, 9, 9, 12])]

    def fake_fetch(url):
        first = int(url.split("start_timestamp=")[1].split("&")[0])
        found = [t for t in trades if t["timestamp"] >= first]
        return json.dumps({"result": {"trades": found[:3], "has_more": len(found) > 3}})

    monkeypatch.setattr(options, "fetch", fake_fetch)
    monkeypatch.setattr(options, "RAW_DIR", tmp_path)
    assert len(options.download_day(day)) == 8


def test_todays_unfinished_hours_are_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(options, "RAW_DIR", tmp_path)
    with pytest.raises(ValueError, match="not over"):
        options.download_day(pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() + pd.Timedelta(days=1))
