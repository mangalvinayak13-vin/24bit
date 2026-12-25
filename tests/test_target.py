import numpy as np
import pandas as pd
import pytest

from btcvol.target import daily_table, find_jumps, five_minute_returns


def fake_candles(days=3, seed=0):
    """Random prices, one candle every 5 minutes."""
    n = days * 288
    steps = np.random.default_rng(seed).normal(0, 0.001, n)
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "close": 100 * np.exp(np.cumsum(steps)),
        "volume": 1.0, "trades": 10, "bought": 0.5,
    })


def test_volatility_matches_the_formula():
    candles = fake_candles()
    returns = np.diff(np.log(candles["close"]))
    # Day 2 owns the returns ending at candles 288 to 575.
    expected = np.sqrt(np.sum(returns[287:575] ** 2))
    assert daily_table(candles)["vol"].iloc[1] == pytest.approx(expected)


def test_no_return_is_computed_across_a_gap():
    candles = fake_candles().drop(index=[300, 301]).reset_index(drop=True)
    assert np.isnan(five_minute_returns(candles).iloc[300])


def test_missing_candles_are_scaled_up():
    candles = fake_candles()
    # Make every 5-minute move the same size, so the right answer is known exactly.
    candles["close"] = 100 * np.exp(0.001 * np.arange(len(candles)))
    full = daily_table(candles)["vol"].iloc[1]
    holes = daily_table(candles.drop(index=range(400, 420)).reset_index(drop=True))
    assert holes["n_returns"].iloc[1] == 267  # 20 candles lost = 21 returns lost
    assert holes["vol"].iloc[1] == pytest.approx(full)


def test_day_under_90_percent_is_dropped_but_keeps_its_row():
    candles = fake_candles().drop(index=range(400, 440)).reset_index(drop=True)
    table = daily_table(candles)
    assert len(table) == 3 and np.isnan(table["vol"].iloc[1])


def test_up_and_down_moves_add_up_to_the_whole():
    table = daily_table(fake_candles())
    np.testing.assert_allclose(table["up_var"] + table["down_var"], table["vol"] ** 2)


def test_one_big_jump_counts_for_less_in_smooth_variance():
    candles = fake_candles()
    candles.loc[400:, "close"] *= 1.05  # one sudden 5% move on day 2
    row = daily_table(candles).iloc[1]
    assert row["smooth_var"] < 0.3 * row["vol"] ** 2
    assert daily_table(fake_candles()).iloc[1]["smooth_var"] == pytest.approx(0.001 ** 2 * 288, rel=0.25)


def test_last_hours_are_on_the_scale_of_a_full_day():
    candles = fake_candles()
    candles["close"] = 100 * np.exp(0.001 * np.arange(len(candles)))  # equal moves all day
    row = daily_table(candles).iloc[1]
    assert row["last_hour_var"] == pytest.approx(row["vol"] ** 2)
    assert row["last_6h_var"] == pytest.approx(row["vol"] ** 2)


def test_a_day_is_not_changed_by_later_candles():
    """The leak test on raw prices: spoil day 3, and days 1 and 2 must stay the same."""
    candles = fake_candles()
    spoiled = candles.copy()
    spoiled.loc[576:, ["close", "volume", "trades", "bought"]] *= 3
    pd.testing.assert_frame_equal(daily_table(candles).iloc[:2], daily_table(spoiled).iloc[:2])
    assert daily_table(candles).iloc[2]["vol"] != daily_table(spoiled).iloc[2]["vol"]


def test_jumps_are_found_and_described():
    """Put one rise of 3% and one fall of 5% into calm prices. Only those two are jumps."""
    candles = fake_candles(4)
    log_price = np.log(candles["close"]).to_numpy(copy=True)
    log_price[700:] += 0.03   # on day 3
    log_price[800:] -= 0.05   # also on day 3
    candles["close"] = np.exp(log_price)
    jumps = find_jumps(five_minute_returns(candles))
    assert list(jumps.index[jumps.abs() > 0]) == [700, 800]
    table = daily_table(candles)
    assert table["n_jumps"].tolist() == [0, 0, 2, 0]
    assert table["jump_sum"].iloc[2] == pytest.approx(-0.02, abs=0.005)
    assert table["down_jump_fading"].iloc[2] > table["up_jump_fading"].iloc[2] > 0
    # A day later half is forgotten.
    assert table["down_jump_fading"].iloc[3] == pytest.approx(table["down_jump_fading"].iloc[2] / 2, rel=0.35)
