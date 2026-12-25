import numpy as np
import pandas as pd
import pytest

from btcvol import evaluate, features, models, sources

FEATURES = ["weekend", "daily_return", "negative_return", "volume"]
ALL_FEATURES = FEATURES + ["sat_sun", "holiday", "news", "trades", "buy_share", "up_down", "jump",
                           "last_hours", "fading", "harq", "long_memory", "dvol", "funding",
                           "open_interest", "vix", "dollar", "placebo", "dvol_change", "eth_dvol", "averages", "jump_part", "merton", "jumps_breed"]
SETTINGS = {
    "last_value": {},
    "ewma": {"decay": 0.8},
    "garch": {"window": None, "dist": "t"},
    "har": {"window": None, "average": "log", "features": FEATURES},
    "har_options": {"window": None, "average": "log", "features": FEATURES},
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
    for name in ["trades", "dvol", "eth_dvol", "open_interest", "vix", "dollar", "placebo", "funding", "buy_share"]:
        table[name] = random.uniform(0.3, 0.7, n)
    for name in ["up_var", "down_var", "smooth_var", "last_hour_var", "last_6h_var", "quarticity",
                 "jump_squares", "up_jump_fading", "down_jump_fading", "fading_2h_var", "fading_8h_var", "fading_24h_var"]:
        table[name] = vol ** (4 if name == "quarticity" else 2) * random.uniform(0.3, 0.7, n)
    for name in ["iv_near", "iv_weeks", "iv_months", "crash_price"]:
        table[name] = random.uniform(0.3, 0.7, n)
    table["n_jumps"] = random.integers(0, 5, n)
    table["jump_sum"] = random.normal(0, 0.1, n) * vol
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


@pytest.mark.parametrize("extra", [{"shrink": 100}, {"windows": [150, 250]}])
def test_newer_har_options_do_not_look_ahead(extra, no_files):
    check_har_options(extra, "vol")


@pytest.mark.parametrize("extra", [{"weekday_adjust": True}, {"half_life": 90}, {"loss": "qlike"}])
def test_har_options_do_not_look_ahead(extra, no_files):
    check_har_options(extra, "var")


def check_har_options(extra, average):
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[380:] *= 5
    usable = evaluate.usable_days(days)
    train_days, forecast_days = usable[usable < days.index[350]], usable[usable >= days.index[350]]
    setting = {"window": None, "average": average, "features": ALL_FEATURES, **extra}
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


def test_shrink_pulls_weights_to_zero_but_not_the_constant():
    random = np.random.default_rng(0)
    x = np.column_stack([np.ones(500), random.normal(size=500)])
    y = x @ [-3.7, 0.4] + random.normal(0, 0.1, 500)
    plain, pulled, all_pulled = [models.fit_line(x, y, np.ones(500), "squared", s) for s in (0, 500, 1e9)]
    assert pulled[1] == pytest.approx(plain[1] / 2)  # as many made-up days as real ones
    assert all_pulled == pytest.approx([y.mean(), 0], abs=1e-5)
    # The same input in other units must be pulled equally hard.
    other_units = models.fit_line(x * [1, 1000], y, np.ones(500), "squared", 500)
    assert other_units[1] * 1000 == pytest.approx(pulled[1])


def test_windows_is_the_average_of_its_parts():
    days = fake_days()
    usable = evaluate.usable_days(days)
    run = lambda **window: models.har(days, usable[:300], usable[300:310], {"average": "vol", **window}, 0)
    both, short, long = run(windows=[150, 250]), run(window=150), run(window=250)
    assert both.index.equals(short.index)
    np.testing.assert_allclose(both, (short + long.loc[short.index]) / 2)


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


@pytest.mark.parametrize("extra", [{"stop_in_time": True}, {"dropout": 0.2, "weight_decay": 1.0}, {"nets": 2},
                                   {"remember": [0.5, -0.4]}])
def test_newer_lstm_options_do_not_look_ahead(extra):
    days = fake_days()
    spoiled = days.copy()
    spoiled.iloc[380:] *= 5
    usable = evaluate.usable_days(days)
    train_days, forecast_days = usable[usable < days.index[350]], usable[usable >= days.index[350]]
    setting = {**SETTINGS["lstm"], **extra}
    before = models.lstm(days, train_days, forecast_days, setting, 0)
    after = models.lstm(spoiled, train_days, forecast_days, setting, 0)
    np.testing.assert_allclose(before.loc[:days.index[380]], after.loc[:days.index[380]])
    plain = models.lstm(days, train_days, forecast_days, SETTINGS["lstm"], 0)
    assert not np.allclose(plain, before)  # the option does something
