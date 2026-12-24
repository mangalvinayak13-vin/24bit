import numpy as np
import pytest

from btcvol import fine


def test_all_steps_agree_when_there_is_no_bounce():
    prices = np.cumsum(np.random.default_rng(0).normal(0, 1e-4, 86_401))
    row = fine.day_measures(prices)
    for name in ["var_1s", "var_30s", "var_1m", "var_5m_averaged", "var_corrected"]:
        assert row[name] == pytest.approx(86_400 * 1e-8, rel=0.2)


def test_bounce_fools_1_second_steps_but_is_corrected():
    random = np.random.default_rng(0)
    true = np.cumsum(random.normal(0, 1e-4, 86_401))
    row = fine.day_measures(true + random.choice([-3e-4, 3e-4], 86_401))
    assert row["var_1s"] > 10 * 86_400 * 1e-8
    assert abs(row["var_corrected"] / 8.64e-4 - 1) < abs(row["var_1m"] / 8.64e-4 - 1)


def test_missing_seconds_are_not_invented():
    prices = np.zeros(86_401)
    prices[:20_000] = np.nan
    assert np.isnan(fine.day_measures(prices)["var_5m"])
