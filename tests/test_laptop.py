import pandas as pd
import pytest

from btcvol import laptop


@pytest.mark.parametrize("clock, busy", [("04:54", False), ("04:55", True), ("05:12", True), ("05:35", True), ("05:36", False)])
def test_the_daily_forecast_has_the_laptop_to_itself(clock, busy):
    assert laptop.is_busy_time(pd.Timestamp(f"2026-01-01 {clock}")) == busy
