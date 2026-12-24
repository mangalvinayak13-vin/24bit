import numpy as np
import pandas as pd
import pytest
import torch

from btcvol import evaluate, features, models, sources

FEATURES = ["weekend", "daily_return", "negative_return", "volume"]
ALL_FEATURES = FEATURES + ["sat_sun", "holiday", "news", "trades", "buy_share", "up_down", "jump",
                           "last_hours", "fading", "harq", "long_memory", "dvol", "funding",
                           "open_interest", "vix", "dollar", "placebo"]
SETTINGS = {
    "last_value": {},
    "ewma": {"decay": 0.8},
    "garch": {"window": None, "dist": "t"},
    "har": {"window": None, "average": "log", "features": FEATURES},
    "trees": {"window": None, "average": "vol", "lr": 0.1, "trees": 20, "leaves": 4, "min_days": 20,
              "features": FEATURES},
    "lstm": {"hidden": 8, "lr": 0.01, "epochs": 2, "features": FEATURES},
}


def fake_days(n=400):
    """Made-up days with calm and wild spells, like a real market."""
    random = np.random.default_rng(0)
    slow = pd.Series(random.normal(0, 1, n)).ewm(alpha=0.1).mean().to_numpy()
    vol = np.exp(-3.7 + 2 * slow)
    table = pd.DataFrame({
        "vol": vol,
        "daily_return": random.normal(0, 1, n) * vol,
        "volume": np.exp(random.normal(10, 0.3, n)),
    }, index=pd.date_range("2021-01-01", periods=n, freq="D"))
    for name in ["trades", "dvol", "open_interest", "vix", "dollar", "placebo", "funding", "buy_share"]:
        table[name] = random.uniform(0.3, 0.7, n)
    for name in ["up_var", "down_var", "smooth_var", "last_hour_var", "last_6h_var", "quarticity",
                 "fading_2h_var", "fading_8h_var", "fading_24h_var"]:
        table[name] = vol ** (4 if name == "quarticity" else 2) * random.uniform(0.3, 0.7, n)
    return table


@pytest.mark.parametrize("name", list(models.MODELS))
def test_changing_the_future_never_changes_a_forecast(name):
    """The leak test. Spoil day 380 onwards: forecasts up to and including day 380 must not move."""
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[380:] *= 5
    usable = evaluate.usable_days(days)
    train_days, forecast_days = usable[usable < days.index[350]], usable[usable >= days.index[350]]
    before = models.MODELS[name](days, train_days, forecast_days, SETTINGS[name], 0)
    after = models.MODELS[name](spoiled, train_days, forecast_days, SETTINGS[name], 0)
    same = before.index <= days.index[380]
    np.testing.assert_allclose(before[same], after[same])
    # And check that the test can fail: later forecasts should have moved.
    assert not np.allclose(before[~same], after[~same])


@pytest.fixture
def no_files(monkeypatch):
    """Use made-up news dates, so the tests need no downloads."""
    dates = pd.date_range("2021-01-13", periods=24, freq="30D")
    monkeypatch.setattr(sources, "load_events", lambda: {"inflation": dates, "interest_rate": dates + pd.Timedelta(days=9)})


@pytest.mark.parametrize("name", ALL_FEATURES)
def test_no_feature_looks_ahead(name, no_files):
    """Spoil every day after day 380. No feature row up to day 380 may change."""
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[381:] *= 5
    before = features.feature_columns(days, [name])
    after = features.feature_columns(spoiled, [name])
    pd.testing.assert_frame_equal(before.iloc[:381], after.iloc[:381])
    assert before.iloc[100:].notna().all().all()


def test_lstm_on_top_of_har_does_not_look_ahead():
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[380:] *= 5
    usable = evaluate.usable_days(days)
    train_days, forecast_days = usable[usable < days.index[350]], usable[usable >= days.index[350]]
    setting = {**SETTINGS["lstm"], "on_har": SETTINGS["har"]}
    before = models.lstm(days, train_days, forecast_days, setting, 0)
    after = models.lstm(spoiled, train_days, forecast_days, setting, 0)
    np.testing.assert_allclose(before.loc[:days.index[380]], after.loc[:days.index[380]])


@pytest.mark.parametrize("extra", [{"weekday_adjust": True}, {"half_life": 90}, {"loss": "qlike"}])
def test_har_options_do_not_look_ahead(extra, no_files):
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[380:] *= 5
    usable = evaluate.usable_days(days)
    train_days, forecast_days = usable[usable < days.index[350]], usable[usable >= days.index[350]]
    setting = {"window": None, "average": "var", "features": ALL_FEATURES, **extra}
    before = models.har(days, train_days, forecast_days, setting, 0)
    after = models.har(spoiled, train_days, forecast_days, setting, 0)
    same = before.index <= days.index[380]
    np.testing.assert_allclose(before[same], after[same])
    assert not np.allclose(before[~same], after[~same])


def test_qlike_fit_is_better_on_qlike_than_the_usual_fit():
    random = np.random.default_rng(0)
    x = np.column_stack([np.ones(2000), random.normal(size=2000)])
    y = x @ [-3.7, 0.4] + random.gumbel(0, 0.4, 2000)  # errors that lean to one side
    def score(loss):
        ratio = np.exp(2 * (y - x @ models.fit_line(x, y, np.ones(2000), loss)))
        return np.mean(ratio - np.log(ratio) - 1)
    assert score("qlike") < score("squared")


def test_us_holidays():
    index = pd.date_range("2024-12-20", "2025-01-05", freq="D")
    table = features.feature_columns(pd.DataFrame({"vol": 0.02}, index=index), ["holiday"])
    eve = table.index[table["holiday"] == 1]  # the row before the holiday knows it is coming
    assert list(eve.strftime("%m-%d")) == ["12-24", "12-31"]


def test_garch_variance_matches_a_plain_loop():
    returns = np.random.default_rng(0).normal(0, 1, 50)
    expected = [0.1 / (1 - 0.1 - 0.8)]
    for r in returns[:-1]:
        expected.append(0.1 + 0.1 * r ** 2 + 0.8 * expected[-1])
    np.testing.assert_allclose(models.garch_variance(returns, 0.1, 0.1, 0.8), expected)


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_garch_finds_the_numbers_used_to_make_the_data(dist):
    random = np.random.default_rng(2)
    returns, variance = [], 1.0
    for _ in range(20_000):
        returns.append(random.normal() * np.sqrt(variance))
        variance = 0.05 + 0.10 * returns[-1] ** 2 + 0.85 * variance
    omega, alpha, beta = models.fit_garch(np.array(returns), dist)
    assert alpha == pytest.approx(0.10, abs=0.02) and beta == pytest.approx(0.85, abs=0.03)


def test_har_recovers_a_known_line():
    """If tomorrow really is a linear mix of past averages, HAR should fit it perfectly."""
    random = np.random.default_rng(0)
    log_vol = list(random.normal(-3.7, 0.4, 30))
    for _ in range(300):
        log_vol.append(-0.4 + 0.5 * log_vol[-1] + 0.4 * np.mean(log_vol[-7:]))
    index = pd.date_range("2021-01-01", periods=330, freq="D")
    days = pd.DataFrame({"vol": np.exp(log_vol)}, index=index)
    forecast = models.har(days, index[30:80], index[80:90], {"window": None, "average": "log"}, 0)
    np.testing.assert_allclose(forecast, np.log(days["vol"]).loc[forecast.index], atol=1e-6)


def test_lstm_window_ends_the_day_before():
    index = pd.date_range("2021-01-01", periods=60, freq="D")
    inputs = pd.DataFrame({"position": np.arange(60.0)}, index=index)
    window = models.make_windows(inputs, index[[40]])
    assert window[0, :, 0].tolist() == list(range(10, 40))


def test_lstm_gives_the_same_answer_for_the_same_seed():
    days = fake_days()
    usable = evaluate.usable_days(days)
    runs = [models.lstm(days, usable[:300], usable[300:310], SETTINGS["lstm"], seed) for seed in (1, 1, 2)]
    assert runs[0].equals(runs[1]) and not runs[0].equals(runs[2])


@pytest.mark.parametrize("name", ["har", "trees", "lstm"])
def test_tomorrow_gets_a_real_forecast(name):
    """Tomorrow's own volatility is unknown, and that must not empty the forecast."""
    _, vol, _, _ = evaluate.forecast_tomorrow(models.MODELS[name], fake_days(), SETTINGS[name], [0])
    assert 0.001 < vol < 1


def test_tweak_changes_only_the_named_weights():
    net = models.SmallLSTM(3, 5)
    before = {name: weight.detach().clone() for name, weight in net.named_parameters()}
    models.tweak_weights(net, [{"part": "bias keep", "plus": 1.0}, {"part": "output", "times": 0.5}])
    for name, weight in net.named_parameters():
        change = (weight - before[name]).detach()
        if name == "lstm.bias_ih_l0":
            assert change.tolist() == pytest.approx([0] * 5 + [1] * 5 + [0] * 10, abs=1e-6)
        elif name == "output.weight":
            torch.testing.assert_close(weight, before[name] * 0.5)
        else:
            assert (change == 0).all()


def test_tweaking_by_nothing_changes_nothing():
    days = fake_days()
    usable = evaluate.usable_days(days)
    plain = models.lstm(days, usable[:300], usable[300:310], SETTINGS["lstm"], 0)
    same = models.lstm(days, usable[:300], usable[300:310],
                       {**SETTINGS["lstm"], "after_training": [{"part": "all", "times": 1.0}]}, 0)
    assert plain.equals(same)
