"""The optional inputs. Each feature is a small group of columns.

Row s holds what is known at the end of day s, and is used to forecast day s + 1.
"""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay)

from btcvol import sources


class USMarketHolidays(AbstractHolidayCalendar):
    """Days on which US share markets are closed. Known years in advance."""
    rules = [Holiday("New Year", month=1, day=1), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
             USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01"),
             Holiday("Independence Day", month=7, day=4), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25)]


def compared_with_usual(values):
    """How far today is above or below the average of the past 30 days, in logs."""
    logs = np.log(values)
    return logs - logs.rolling(30, min_periods=24).mean()


def feature_columns(days, names, start_hour=0):
    """A table with the columns of every feature in `names`.

    start_hour is the hour at which the days of this table begin (see target.daily_table).
    """
    tomorrow = days.index + pd.Timedelta(days=1)

    def share(test):
        """The part of the next 24 hours for which a calendar test is true."""
        return test(tomorrow) * (1 - start_hour / 24) + test(tomorrow + pd.Timedelta(days=1)) * start_hour / 24

    def is_holiday(dates):
        return dates.isin(USMarketHolidays().holidays(days.index[0], tomorrow[-1] + pd.Timedelta(days=1)))

    log_var = 2 * np.log(days["vol"])
    groups = {
        # ----- the calendar, which is known in advance -----
        "weekend": lambda: {"weekend": share(lambda d: d.day_of_week >= 5)},
        "sat_sun": lambda: {"saturday": share(lambda d: d.day_of_week == 5),
                            "sunday": share(lambda d: d.day_of_week == 6)},
        "holiday": lambda: {"holiday": share(is_holiday)},
        "news": lambda: {name: share(lambda d, dates=dates: d.isin(dates))
                         for name, dates in sources.load_events().items()},

        # ----- from the Bitcoin candles -----
        "daily_return": lambda: {"daily_return": days["daily_return"]},
        # Volatility often rises more after falls than after gains.
        "negative_return": lambda: {"negative_return": days["daily_return"].clip(upper=0)},
        # Volume and trades drift over the years, so compare them with their own recent average.
        "volume": lambda: {"volume": compared_with_usual(days["volume"])},
        "trades": lambda: {"trades": compared_with_usual(days["trades"])},
        "buy_share": lambda: {"buy_share": days["buy_share"] - 0.5,
                              "one_sided": (days["buy_share"] - 0.5).abs()},
        "up_down": lambda: {"up_down": np.log(days["down_var"] / days["up_var"])},
        # The part of the day's variance that came from jumps. Jumps usually fade faster.
        "jump": lambda: {"jump": (log_var - np.log(days["smooth_var"])).clip(lower=0)},
        # The same over 1, 7 and 30 days, to use next to averages of the volatility without jumps.
        "jump_part": lambda: {f"jump_part_{n}d": np.log(sums(days["vol"] ** 2, n) / sums(days["smooth_var"], n)).clip(lower=0)
                              for n in (1, 7, 30)},
        "merton": lambda: merton_columns(days),
        # A jump often brings more jumps, and falls may do so more than rises.
        "jumps_breed": lambda: {name: np.log1p(days[f"{name}_jump_fading"] / sums(days["smooth_var"], 30) * 30)
                                for name in ("up", "down")},
        # Did the day end wilder or calmer than it was on average?
        "last_hours": lambda: {"last_hour": np.log(days["last_hour_var"]) - log_var,
                               "last_6h": np.log(days["last_6h_var"]) - log_var},
        "last_hours_1m": lambda: {"last_hour_1m": np.log(days["late_1h_1m"]) - log_var,
                                  "last_6h_1m": np.log(days["late_6h_1m"]) - log_var},
        "fading": lambda: {f"fading_{h}h": np.log(days[f"fading_{h}h_var"]) for h in (2, 8, 24)},
        # HARQ: a few huge returns make the day's volatility an unreliable measurement.
        # The second column lets the fit lean less on today when it was measured badly.
        "harq": lambda: harq_columns(days, log_var),
        # What HAR is given and the LSTM otherwise has to work out for itself.
        "averages": lambda: {"week_average": np.log(days["vol"].rolling(7, min_periods=5).mean()),
                             "month_average": np.log(days["vol"].rolling(30, min_periods=24).mean())},
        "long_memory": lambda: {"quarter": np.log(days["vol"].rolling(90, min_periods=60).mean())},

        # ----- from outside -----
        "dvol": lambda: {"dvol": np.log(days["dvol"])},
        # Is the options market getting more nervous, or less?
        "dvol_change": lambda: {"dvol_1d": np.log(days["dvol"]).diff(), "dvol_7d": np.log(days["dvol"]).diff(7)},
        "eth_dvol": lambda: {"eth_dvol": np.log(days["eth_dvol"] / days["dvol"])},
        "funding": lambda: {"funding": days["funding"] * 1000, "funding_size": days["funding"].abs() * 1000},
        "open_interest": lambda: {"oi_change": np.log(days["open_interest"]).diff(),
                                  "oi_level": compared_with_usual(days["open_interest"])},
        "vix": lambda: {"vix": np.log(days["vix"]), "vix_change": np.log(days["vix"]).diff()},
        "dollar": lambda: {"dollar_move": np.log(days["dollar"]).diff(7).abs() * 100},

        # Random numbers, to see how often pure luck passes our rule.
        "placebo": lambda: {"placebo": days["placebo"]},
    }
    columns = {}
    for name in names:
        columns.update(groups[name]())
    table = pd.DataFrame(columns, index=days.index).astype(float)
    # A missing day repeats the last known value for up to a week. Nothing is filled in before
    # a source starts.
    return table.replace([np.inf, -np.inf], np.nan).ffill(limit=7)


def sums(column, n):
    """The sum of the last n days, scaled up if a few are missing."""
    return column.rolling(n, min_periods=max(1, int(0.7 * n))).mean() * n


def merton_columns(days):
    """Merton's three numbers from the jumps of the past 30 days: how often, average size, spread.

    Sizes are compared with a usual day's volatility, so that a calm year and a wild year can be compared.
    """
    count, total, squares = [sums(days[name], 30) for name in ("n_jumps", "jump_sum", "jump_squares")]
    usual_day = np.sqrt(sums(days["smooth_var"], 30) / 30)
    # One made-up jump of size 0 keeps the averages steady when there were hardly any jumps.
    average = total / (count + 1)
    spread = np.sqrt((squares / (count + 1) - average ** 2).clip(lower=0))
    return {"jump_rate": np.log1p(count / 30), "jump_mean": average / usual_day, "jump_spread": spread / usual_day}


def harq_columns(days, log_var):
    error = np.sqrt(days["quarticity"]) / days["vol"] ** 2
    usual_level = log_var.expanding(min_periods=5).mean()  # only the past, so no leak
    return {"measured_badly": error, "harq": error * (log_var - usual_level)}
