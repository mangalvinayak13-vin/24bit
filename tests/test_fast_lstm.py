import numpy as np
import pandas as pd
import pytest

from btcvol import evaluate, fast_lstm, models
from btcvol.target import daily_table
from test_extra import fake_candles, spoil

SETTING = {"hidden": 6, "lr": 0.01, "epochs": 2, "features": ["weekend", "negative_return"]}


@pytest.mark.parametrize("setting", [SETTING, {**SETTING, "every_hours": 6}])
def test_same_forecasts_as_the_ordinary_lstm(setting):
    candles = fake_candles()
    days = daily_table(candles)
    extra = [("hour", h, daily_table(candles, h)) for h in (6, 12, 18)]
    fast = fast_lstm.walk_forward(days, extra, setting, [0, 1], "2024-03", "2024-04", device="cpu")
    slow = pd.concat([evaluate.walk_forward(models.lstm, days, setting, seed, m, m, extra)
                      for m in ("2024-03", "2024-04") for seed in (0, 1)])
    np.testing.assert_allclose(fast["log_vol"], slow["log_vol"], atol=1e-4)
    np.testing.assert_allclose(fast["qlike"], slow["qlike"], atol=1e-3)


def test_no_leak_from_the_month_being_forecast():
    setting, results = {**SETTING, "every_hours": 6}, []
    candles = fake_candles()
    for c in (candles, spoil(candles, "2024-04-01 00:00")):
        extra = [("hour", h, daily_table(c, h)) for h in (6, 12, 18)]
        results.append(fast_lstm.walk_forward(daily_table(c), extra, setting, [0], "2024-04", "2024-04",
                                              device="cpu")["log_vol"])
    assert results[0].iloc[0] == results[1].iloc[0]
    assert results[0].iloc[1] != results[1].iloc[1]
