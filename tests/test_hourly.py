import numpy as np
import pandas as pd
import pytest
import torch

from btcvol import evaluate, hourly, models

DESIGN = {"cells": 4, "reader": "conv", "line": False, "loss": "squared", "copy_rounds": 1, "real_rounds": 1,
          "speed": 0.002, "last_rounds": 1, "last_speed": 0.0005, "last_only_output": False}
MONTH = pd.Period("2022-03", freq="M")


def fake_candles(seed, days=330, spoil_from=None):
    """Made-up 5-minute candles whose volatility changes slowly. Optionally other prices from a moment on."""
    random = np.random.default_rng(seed)
    n = days * 288
    times = pd.date_range("2021-05-01", periods=n, freq="5min", tz="UTC")
    level = np.repeat(np.exp(pd.Series(random.normal(0, 0.5, days)).ewm(alpha=0.2).mean()), 288).to_numpy()
    returns = random.normal(0, 0.002, n) * level
    volume = random.uniform(1, 2, n)
    if spoil_from is not None:
        late = times >= pd.Timestamp(spoil_from, tz="UTC")
        returns[late] *= 4
        volume[late] *= 3
    return pd.DataFrame({"time": times, "close": 100 * np.exp(np.cumsum(returns)), "volume": volume,
                         "trades": 10.0, "bought": volume * random.uniform(0.3, 0.7, n)})


def fake_coin(seed, spoil_from=None):
    """Like hourly.load_coin, but with made-up DVOL and open interest, so no files are needed."""
    from btcvol import target
    candles = fake_candles(seed, spoil_from=spoil_from)
    tables = []
    for hour in (0, 12):
        table = target.daily_table(candles, start_hour=hour)
        random = np.random.default_rng(100 + hour)
        table["dvol"], table["open_interest"] = random.uniform(50, 80, len(table)), random.uniform(1, 2, len(table))
        tables.append(table)
    return {"midnight": tables[0], "noon": tables[1], "hours": hourly.hour_table(candles),
            "examples": hourly.make_examples(*tables)}


@pytest.fixture(scope="module")
def coins():
    return [fake_coin(0), fake_coin(1)]


def test_the_split_follows_the_rule():
    last = {f"C{i}USDT": pd.Timestamp("2025-01-01") for i in range(28)}
    last.update(ETHUSDT=pd.Timestamp("2025-01-01"), DEADUSDT=pd.Timestamp("2022-01-17"))
    design, unseen = hourly.split_coins(last)
    assert len(design) == 20 and len(unseen) == 10 and not set(design) & set(unseen)
    assert "ETHUSDT" in design and "DEADUSDT" in design


def test_an_hour_holds_its_own_12_candles():
    candles = fake_candles(0, days=3)
    table = hourly.hour_table(candles)
    returns = np.log(candles["close"]).diff()
    assert table["hour_vol"].iloc[5] == pytest.approx(0.5 * np.log((returns.iloc[60:72] ** 2).sum()))


def test_the_window_ends_with_the_last_hour_that_is_over(coins):
    coin = coins[0]
    learn, scales = hourly.measure_scales(coin, MONTH.start_time)
    start = learn.index[-1]
    hours, _ = hourly.make_tensors(coin, learn.index[-1:], scales)
    expected = hourly.apply_scale(coin["hours"], scales["hours"]).loc[start - pd.Timedelta(hours=1), "hour_vol"]
    assert hours.shape == (1, 168, 2)
    assert hours[0, -1, 0].item() == pytest.approx(expected, abs=1e-5)


def test_only_examples_that_are_over_are_learned_from(coins):
    learn = hourly.learning_examples(coins[0]["examples"], MONTH.start_time)
    assert learn.index.max() + pd.Timedelta(days=1) <= MONTH.start_time


def test_the_copied_forecast_is_the_real_har(coins):
    """The net must copy the same HAR it is compared with."""
    coin, now = coins[0], MONTH.start_time
    learn = hourly.learning_examples(coin["examples"], now)
    copy = pd.Series(hourly.har_copy(learn), index=learn.index)
    days = coin["midnight"]
    usable = evaluate.usable_days(days)
    extra = evaluate.extra_examples([("hour", 12, coin["noon"])], hourly.HAR, days, now)
    real = models.har(days, usable[usable < now], usable[usable >= now][:5], hourly.HAR, 0, extra)
    midnights = copy.index[copy.index.hour == 0]
    np.testing.assert_allclose(copy[midnights], real[midnights], rtol=1e-6)


@pytest.mark.parametrize("change", [{}, {"line": True, "loss": "qlike"}, {"reader": "gru", "har_share": 0.5},
                                    {"reader": "none", "copy_rounds": 0}])
def test_changing_the_future_never_changes_a_forecast(coins, change):
    design, day = {**DESIGN, **change}, pd.Timestamp("2022-03-10")
    spoiled = [fake_coin(0, day), fake_coin(1, day)]

    def everything(group):
        nets = [hourly.train_on_many(group, pd.Timestamp("2022-01-01"), design, seed) for seed in (0, 1)]
        together = hourly.har_together(group, {"a": group[0]}, MONTH)["a"]
        return [hourly.forecast_month(group[0], MONTH, design, nets), hourly.har_alone(group[0], MONTH), together]

    for before, after in zip(everything(coins), everything(spoiled)):
        same = before.index <= day
        np.testing.assert_array_equal(before.loc[same, "variance"], after.loc[same, "variance"])
        # And check that the test can fail.
        assert not np.allclose(before.loc[~same, "variance"], after.loc[~same, "variance"])


def test_the_last_step_can_leave_the_reader_alone(coins):
    net = hourly.HourlyNet(3, DESIGN)
    before = {name: weights.clone() for name, weights in net.state_dict().items()}
    x = torch.randn(20, 168, 2), torch.randn(20, 3), torch.randn(20)
    hourly.train(net, *x, torch.ones(20), "squared", 1, 0.01, 10, only_output=True)
    for name, weights in net.state_dict().items():
        assert torch.equal(weights, before[name]) == name.startswith("reader")


def test_the_range_treats_coins_that_move_together_as_one():
    random = np.random.default_rng(0)
    har = pd.DataFrame(np.ones((400, 10)))
    shared = pd.DataFrame(np.repeat(random.normal(1, 0.5, (400, 1)), 10, axis=1))
    apart = pd.DataFrame(random.normal(1, 0.5, (400, 10)))
    widths = [np.diff(hourly.change_range(net, har, repeats=300))[0] for net in (shared, apart)]
    assert widths[0] > 2 * widths[1]
