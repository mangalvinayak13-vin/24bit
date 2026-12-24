import numpy as np
import pandas as pd
import pytest

from btcvol import evaluate, models

FEATURES = ["weekend", "daily_return", "negative_return", "volume"]
SETTINGS = {
    "last_value": {},
    "ewma": {"decay": 0.8},
    "garch": {"window": None, "dist": "t"},
    "har": {"window": None, "average": "log", "features": FEATURES},
    "lstm": {"hidden": 8, "lr": 0.01, "epochs": 2, "features": FEATURES},
}


def fake_days(n=400):
    """Made-up days with calm and wild spells, like a real market."""
    random = np.random.default_rng(0)
    slow = pd.Series(random.normal(0, 1, n)).ewm(alpha=0.1).mean().to_numpy()
    vol = np.exp(-3.7 + 2 * slow)
    return pd.DataFrame({
        "vol": vol,
        "daily_return": random.normal(0, 1, n) * vol,
        "volume": np.exp(random.normal(10, 0.3, n)),
    }, index=pd.date_range("2021-01-01", periods=n, freq="D"))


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
