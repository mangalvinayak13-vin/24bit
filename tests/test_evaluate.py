import numpy as np
import pandas as pd
import pytest

from btcvol import evaluate


def test_qlike_is_zero_when_perfect_and_punishes_low_forecasts_more():
    assert evaluate.qlike(4.0, 4.0) == 0
    assert evaluate.qlike(4.0, 2.0) > evaluate.qlike(4.0, 8.0) > 0


def test_bias_correction_makes_variance_right_on_average():
    noise = np.random.default_rng(0).normal(0, 0.4, 50_000)
    actual = pd.Series(-3.5 + noise)
    guess = pd.Series(np.full(50_000, -3.7))  # always 0.2 too low
    log_vol, variance = evaluate.correct_bias(actual, guess, guess)
    assert log_vol.iloc[0] == pytest.approx(-3.5, abs=0.01)
    assert variance.iloc[0] == pytest.approx(np.exp(2 * actual).mean(), rel=0.01)


def test_walk_forward_only_trains_on_the_past():
    index = pd.date_range("2021-01-01", "2022-03-31", freq="D")
    days = pd.DataFrame({"vol": 0.02}, index=index)
    months = []

    def spy(seen, train_days, forecast_days, setting, seed):
        assert train_days.max() < forecast_days.min()
        assert seen.index[-1] == forecast_days.max()
        months.append(forecast_days[0].month)
        return pd.Series(-4.0, index=train_days.append(forecast_days))

    result = evaluate.walk_forward(spy, days, {}, 0, "2022-01", "2022-03")
    assert months == [1, 2, 3] and len(result) == 90


def test_difference_range_contains_the_true_average():
    values = np.random.default_rng(1).normal(0.5, 1, 1000)
    low, high = evaluate.difference_range(values)
    assert low < 0.5 < high


def test_feature_rules():
    old = pd.Series([1.0] * 5)
    assert evaluate.keep_for_lstm(old, pd.Series([0.9, 0.9, 0.9, 0.9, 1.1]))[0]
    assert not evaluate.keep_for_lstm(old, pd.Series([0.9, 0.9, 0.9, 1.1, 1.1]))[0]

    days = pd.to_datetime(["2022-06-01", "2023-06-01", "2024-06-01", "2025-06-01"])
    old = pd.Series(1.0, index=days)
    assert evaluate.keep_for_har(old, pd.Series([0.9, 0.9, 0.9, 1.1], index=days))[0]
    assert not evaluate.keep_for_har(old, pd.Series([0.1, 0.9, 1.1, 1.1], index=days))[0]


def test_forecast_tomorrow_uses_the_last_day():
    random = np.random.default_rng(0)
    index = pd.date_range("2021-01-01", periods=100, freq="D")
    days = pd.DataFrame({"vol": np.exp(random.normal(-3.7, 0.4, 100))}, index=index)

    def same_as_today(table, train_days, forecast_days, setting, seed):
        return np.log(table["vol"]).shift(1).loc[train_days.append(forecast_days)]

    day, vol, variance, cutoffs = evaluate.forecast_tomorrow(same_as_today, days, {}, [0])
    assert day == index[-1] + pd.Timedelta(days=1)
    assert vol == pytest.approx(days["vol"].iloc[-1], rel=0.1)  # only the bias shift differs
    assert variance > vol ** 2  # the average variance is above the typical one
    assert cutoffs[0] < cutoffs[1]


def test_labels():
    assert [evaluate.label(v, [0.02, 0.03]) for v in (0.01, 0.025, 0.05)] == ["CALM", "NORMAL", "WILD"]


def test_past_cutoffs_ignore_the_month_being_forecast():
    index = pd.date_range("2021-01-01", "2021-04-30", freq="D")
    days = pd.DataFrame({"vol": np.linspace(0.01, 0.05, len(index))}, index=index)
    spoiled = days.copy()
    spoiled.loc["2021-04-01":, "vol"] *= 9
    april = index[index >= "2021-04-01"]
    np.testing.assert_array_equal(
        evaluate.past_cutoffs(days, april), evaluate.past_cutoffs(spoiled, april))


def test_round_2_rule_needs_one_percent_and_three_years():
    days = pd.to_datetime(["2022-06-01", "2023-06-01", "2024-06-01", "2025-06-01"])
    old = pd.DataFrame({"seed": 0, "qlike": 1.0}, index=days)
    assert evaluate.keep_idea(old, old.assign(qlike=[0.9, 0.9, 0.9, 1.1]))[0]
    assert not evaluate.keep_idea(old, old.assign(qlike=0.995))[0]             # too small
    assert not evaluate.keep_idea(old, old.assign(qlike=[0.1, 0.1, 1.1, 1.1]))[0]  # two years only


def fake_forecasts(days=500):
    index = pd.date_range("2022-01-01", periods=days, freq="D")
    random = np.random.default_rng(0)
    table = pd.DataFrame({"actual_log_vol": -3.7 + random.normal(0, 0.4, days), "log_vol": -4.0}, index=index)
    table["variance"] = np.exp(2 * table["log_vol"])
    table["qlike"] = evaluate.qlike(np.exp(2 * table["actual_log_vol"]), table["variance"])
    return table


def test_bias_from_unseen_months_repairs_the_level_and_ignores_the_future():
    table = fake_forecasts()
    fixed = evaluate.bias_from_unseen(table)
    assert fixed["variance"].iloc[:150].equals(table["variance"].iloc[:150])  # too early to repair
    assert fixed["log_vol"].iloc[-1] == pytest.approx(-3.7, abs=0.05)
    spoiled = table.copy()
    spoiled.loc["2023-01-01":, "actual_log_vol"] += 1
    again = evaluate.bias_from_unseen(spoiled)
    assert fixed["variance"].loc[:"2023-01-31"].equals(again["variance"].loc[:"2023-01-31"])
    assert not fixed["variance"].loc["2023-02-01":].equals(again["variance"].loc["2023-02-01":])


def test_average_of_a_forecast_with_itself_is_itself():
    table = fake_forecasts()
    np.testing.assert_allclose(evaluate.average_forecasts([table, table])["qlike"], table["qlike"])


def test_luck_check_tells_a_real_gain_from_noise():
    random = np.random.default_rng(0)
    baseline = pd.Series(random.normal(1, 0.3, 1000))
    noise = pd.DataFrame({k: baseline + random.normal(0, 0.3, 1000) for k in range(50)})
    assert evaluate.luck_check(baseline, noise, repeats=300)[2] > 0.05
    assert evaluate.luck_check(baseline, noise.assign(good=noise[0] - 0.1), repeats=300)[2] < 0.01


def test_one_terrible_idea_does_not_hide_a_real_gain():
    random = np.random.default_rng(0)
    baseline = pd.Series(random.normal(1, 0.3, 1000))
    ideas = pd.DataFrame({k: baseline + random.normal(0, 0.3, 1000) for k in range(20)})
    wild = baseline + random.normal(1, 10, 1000)
    chances = evaluate.luck_check(baseline, ideas.assign(good=ideas[0] - 0.1, wild=wild), repeats=300)[2:]
    assert chances[0] > 0.05 and chances[1] < 0.01
    assert evaluate.luck_check(baseline, ideas.assign(wild=wild), repeats=300)[3] > 0.05


def test_ranges_and_chances_are_honest_on_made_up_data():
    table = fake_forecasts(1500).assign(log_vol=-3.7)
    result = evaluate.ranges_and_chances(table, pd.Series(np.exp(-3.5), index=table.index))
    actual = np.exp(table["actual_log_vol"].loc[result.index])
    assert ((actual > result["low"]) & (actual < result["high"])).mean() == pytest.approx(0.8, abs=0.04)
    assert result["wild_chance"].mean() == pytest.approx((actual > np.exp(-3.5)).mean(), abs=0.04)


@pytest.mark.parametrize("method", ["daily", "recent", "widen"])
def test_range_methods_are_honest_and_never_look_ahead(method):
    table = fake_forecasts(1500).assign(log_vol=-3.7)
    wild_from = pd.Series(np.exp(-3.5), index=table.index)
    result = evaluate.ranges_and_chances(table, wild_from, method)
    actual = np.exp(table["actual_log_vol"].loc[result.index])
    assert ((actual > result["low"]) & (actual < result["high"])).mean() == pytest.approx(0.8, abs=0.04)
    # Spoil what happened from day 1000 on. The ranges up to and including day 1000 must not move.
    spoiled = table.copy()
    spoiled.iloc[1000:, spoiled.columns.get_loc("actual_log_vol")] += 3
    other = evaluate.ranges_and_chances(spoiled, wild_from, method)
    day = table.index[1000]
    pd.testing.assert_frame_equal(result.loc[:day], other.loc[:day])
    assert not result.loc[day:].equals(other.loc[day:])


def test_interval_score():
    one = lambda actual: evaluate.interval_score(pd.Series([np.exp(actual)]), pd.Series([np.exp(1.0)]), pd.Series([np.exp(2.0)]))[0]
    assert one(1.5) == pytest.approx(1.0)
    assert one(2.3) == pytest.approx(1.0 + 10 * 0.3)
