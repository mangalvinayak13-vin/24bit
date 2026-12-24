"""Tests for the extra training examples: other starting hours and other coins."""

import numpy as np
import pandas as pd
import pytest

from btcvol import evaluate, features, models
from btcvol.target import daily_table

FEATURES = ["sat_sun", "last_hours", "harq", "volume", "buy_share", "daily_return"]


def fake_candles(days=130):
    random = np.random.default_rng(0)
    n = days * 288
    calm_or_wild = np.exp(np.repeat(pd.Series(random.normal(0, 1, days)).ewm(alpha=0.2).mean(), 288)).to_numpy()
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "close": 100 * np.exp(np.cumsum(random.normal(0, 0.001, n) * calm_or_wild)),
        "volume": random.uniform(1, 2, n), "trades": random.integers(5, 15, n), "bought": random.uniform(0, 1, n)})


def spoil(candles, moment):
    """Change every candle that opens at or after a moment."""
    late = candles["time"] >= pd.Timestamp(moment, tz="UTC")
    random = np.random.default_rng(1)
    copy = candles.copy()
    for column in ["close", "volume", "bought"]:
        copy.loc[late, column] = copy.loc[late, column] * random.uniform(0.5, 2, late.sum())
    return copy


def test_a_moved_day_covers_the_right_hours():
    candles = fake_candles(5)
    returns = np.diff(np.log(candles["close"]))
    row = daily_table(candles, start_hour=6).loc["2024-01-02"]
    first = 288 + 72  # 2 January 06:00
    assert row["vol"] == pytest.approx(np.sqrt(np.sum(returns[first - 1:first + 287] ** 2)))


@pytest.mark.parametrize("start_hour", [1, 6, 12])
def test_inputs_at_a_starting_time_ignore_later_candles(start_hour):
    """Spoil everything from 10 April at the starting hour. The example starting then must not move."""
    candles, moment = fake_candles(), f"2024-04-10 {start_hour:02d}:00"
    before, after = [features.feature_columns(daily_table(c, start_hour), FEATURES, start_hour)
                     for c in (candles, spoil(candles, moment))]
    pd.testing.assert_frame_equal(before.loc[:"2024-04-09"], after.loc[:"2024-04-09"])
    assert not before.loc["2024-04-10":].equals(after.loc["2024-04-10":])


@pytest.mark.parametrize("name, setting", [
    ("har", {"window": None, "average": "vol"}), ("lstm", {"hidden": 4, "lr": 0.01, "epochs": 1})])
def test_forecast_for_the_first_of_the_month_ignores_that_month(name, setting):
    """With extra examples every 6 hours, spoiling April must not move the forecast for 1 April."""
    setting = {**setting, "every_hours": 6, "features": FEATURES}
    candles, results = fake_candles(), []
    for c in (candles, spoil(candles, "2024-04-01 00:00")):
        extra = [("hour", h, daily_table(c, h)) for h in (6, 12, 18)]
        results.append(evaluate.walk_forward(models.MODELS[name], daily_table(c), setting, 0,
                                             "2024-04", "2024-04", extra)["log_vol"])
    assert results[0].iloc[0] == results[1].iloc[0]
    assert results[0].iloc[1] != results[1].iloc[1]


def test_calendar_shares():
    index = pd.date_range("2024-05-01", "2024-05-10", freq="D")  # 4 May is a Saturday
    table = features.feature_columns(pd.DataFrame({"vol": 0.02}, index=index), ["sat_sun"], start_hour=6)
    assert table.loc["2024-05-03"].tolist() == [0.75, 0.25]  # from Saturday 06:00 to Sunday 06:00
    assert table.loc["2024-05-02"].tolist() == [0.25, 0]


def test_other_coins_get_bitcoins_level():
    index = pd.date_range("2024-01-01", periods=50, freq="D")
    btc = pd.DataFrame({"vol": 0.02, "up_var": 0.0002}, index=index)
    coin = pd.DataFrame({"vol": 0.06, "up_var": 0.0018}, index=index)
    pd.testing.assert_frame_equal(evaluate.same_level(coin, btc, index[-1]), btc)
