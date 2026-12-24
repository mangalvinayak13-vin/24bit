import pandas as pd

from btcvol import data


def make_candles(times, volume=1.0):
    return pd.DataFrame({"time": pd.to_datetime(times, utc=True), "close": 100.0, "volume": volume})


def test_milliseconds_and_microseconds_give_the_same_time():
    moment = pd.Timestamp("2025-01-01", tz="UTC")
    milliseconds = int(moment.timestamp() * 1000)
    parsed = data.parse_time(pd.Series([milliseconds, milliseconds * 1000]))
    assert (parsed == moment).all()


def test_cleaning_removes_duplicates_and_zero_volume():
    candles = make_candles(["2024-01-01 00:05", "2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:10"])
    candles.loc[3, "volume"] = 0
    clean, removed = data.clean_candles(candles)
    assert len(clean) == 2 and clean["time"].is_monotonic_increasing
    assert removed == {"duplicates": 1, "zero_volume": 1}


def test_gap_is_reported_and_not_filled():
    candles = make_candles(["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:20"])
    gaps = data.find_gaps(candles)
    assert len(gaps) == 1 and gaps["missing_candles"].iloc[0] == 2


def test_locked_period_is_hidden_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CLEAN_FILE", tmp_path / "candles.csv.gz")
    make_candles(["2025-12-31 23:55", "2026-01-01 00:00"]).to_csv(data.CLEAN_FILE, index=False)
    assert len(data.load_candles()) == 1
    assert len(data.load_candles(include_locked=True)) == 2
