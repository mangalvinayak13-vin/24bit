"""Walk-forward testing and the error measures."""

import numpy as np
import pandas as pd


# ---------- error measures ----------

def qlike(actual_variance, forecast_variance):
    """0 is perfect, lower is better. Forecasting too low costs more than too high."""
    ratio = actual_variance / forecast_variance
    return ratio - np.log(ratio) - 1


def rmse(actual, forecast):
    """Typical size of the error."""
    return np.sqrt(np.mean((actual - forecast) ** 2))


# ---------- bias correction ----------

def correct_bias(train_actual, train_forecast, forecast):
    """Return a corrected log-volatility forecast and a variance forecast.

    Step 1: if the log forecasts were, say, 0.1 too low on average in training, add 0.1.
    Step 2: exp() of an average is smaller than the average of exp(), so the variance would
            be too low. Multiply by the average of exp(2 * error) to fix that.
            (2 because variance is volatility squared.)
    Only training errors are used.
    """
    shift = np.mean(train_actual - train_forecast)
    error = train_actual - train_forecast - shift
    log_vol = forecast + shift
    variance = np.exp(2 * log_vol) * np.mean(np.exp(2 * error))
    return log_vol, variance


def bias_from_unseen(forecasts, max_days=365, min_days=180):
    """Redo the bias correction with the model's own earlier forecasts of unseen months.

    A flexible model looks better on its training days than it really is, so training errors can
    be too small. The first months, before there are min_days of unseen errors, are left as is.
    """
    result = forecasts.copy()
    months = forecasts.index.to_period("M")
    for month in months.unique():
        past = forecasts[months < month].iloc[-max_days:]
        if len(past) < min_days:
            continue
        now = months == month
        result.loc[now, "log_vol"], result.loc[now, "variance"] = correct_bias(
            past["actual_log_vol"], past["log_vol"], forecasts.loc[now, "log_vol"])
    result["qlike"] = qlike(np.exp(2 * result["actual_log_vol"]), result["variance"])
    return result


def average_forecasts(parts):
    """The average of several forecasts of the same days. Averages the logs, like the models do."""
    result = parts[0][["actual_log_vol"]].copy()
    result["log_vol"] = np.mean([part["log_vol"].loc[result.index] for part in parts], axis=0)
    result["variance"] = np.exp(np.mean([np.log(part["variance"].loc[result.index]) for part in parts], axis=0))
    result["qlike"] = qlike(np.exp(2 * result["actual_log_vol"]), result["variance"])
    return result.assign(seed=0)


# ---------- walk-forward ----------

def usable_days(days):
    """The days every model is trained and scored on, so the contest is fair."""
    known = days["vol"].notna()
    yesterday = known.shift(1, fill_value=False)
    week = known.rolling(7).sum().shift(1) >= 5
    month = known.rolling(30).sum().shift(1) >= 24
    return days.index[known & yesterday & week & month]


def same_level(table, days, last_row):
    """Scale another coin so that its usual volatility equals Bitcoin's.

    Other coins move more than Bitcoin. We want to learn how volatility changes, not how high
    it is. The usual levels are measured on the same days of the training period only.
    """
    gap = (np.log(days["vol"]) - np.log(table["vol"])).loc[:last_row].mean()
    powers = {"vol": 1, "daily_return": 1, "quarticity": 4, "jump_sum": 1, "jump_squares": 2,
              "up_jump_fading": 2, "down_jump_fading": 2}
    powers.update({column: 2 for column in table if column.endswith("_var")})
    table = table.copy()
    for column in table.columns.intersection(list(powers)):
        table[column] *= np.exp(gap * powers[column])
    return table


def extra_examples(extra, setting, days, month_start):
    """More tables to learn from: days that start at other hours, or other coins.

    extra is a list of (kind, start_hour, table). Returns the ones this setting asks for, cut so
    that no example runs into the month being forecast.
    """
    every = setting.get("every_hours") or setting.get("on_har", {}).get("every_hours")
    if (every or setting.get("coins")) and not extra:
        raise ValueError("This setting needs extra examples, but none were given.")
    chosen = []
    for kind, start_hour, table in extra:
        if kind == "hour" and start_hour % (every or 24) != 0:
            continue
        if kind == "coin" and not setting.get("coins"):
            continue
        # A row that starts at 06:00 ends at 06:00 the next day, so it must start a day earlier.
        last_row = month_start - pd.Timedelta(days=2 if start_hour else 1)
        table = table.loc[:last_row]
        chosen.append((start_hour, same_level(table, days, last_row) if kind == "coin" else table))
    return chosen


def walk_forward(model, days, setting, seed, first_month, last_month, extra=()):
    """Train on everything before a month, forecast that month, then move one month on."""
    usable = usable_days(days)
    results = []
    for month in pd.period_range(first_month, last_month, freq="M"):
        train_days = usable[usable < month.start_time]
        forecast_days = usable[(usable >= month.start_time) & (usable <= month.end_time)]
        if len(forecast_days) == 0:
            continue
        # Cut the table at the end of the month, so later months cannot leak in.
        seen = days.loc[:month.end_time]
        more = extra_examples(extra, setting, days, month.start_time)
        options = {"extra": more} if more else {}
        forecast = model(seen, train_days, forecast_days, setting, seed, **options)
        actual = np.log(seen["vol"])
        train_forecast = forecast.drop(forecast_days)
        log_vol, variance = correct_bias(
            actual.loc[train_forecast.index], train_forecast, forecast.loc[forecast_days])
        results.append(pd.DataFrame({
            "actual_log_vol": actual.loc[forecast_days],
            "log_vol": log_vol,
            "variance": variance,
        }))
    results = pd.concat(results)
    results["qlike"] = qlike(np.exp(2 * results["actual_log_vol"]), results["variance"])
    return results


# ---------- is a feature worth keeping? (docs/rules.md) ----------

def keep_for_lstm(without, with_feature):
    """Inputs: one QLIKE per seed. Keep if at least 4 of the 5 seeds improve."""
    better = int((with_feature < without).sum())
    return better >= 4, f"{better} of {len(without)} seeds improved"


def keep_for_har(without, with_feature):
    """Inputs: one QLIKE per day. Keep if better overall and in at least 3 of the 4 years."""
    by_year = (with_feature - without).groupby(without.index.year).mean()
    better = int((by_year < 0).sum())
    overall = with_feature.mean() - without.mean()
    return overall < 0 and better >= 3, f"overall {overall:+.4f}, {better} of {len(by_year)} years improved"


def keep_idea(without, with_idea):
    """The round 2 rule. Inputs: forecast tables with the columns seed and qlike.

    Keep an idea if QLIKE falls by at least 1%, and it falls in at least 3 of the 4 years
    (one seed) or for at least 4 of the 5 seeds.
    """
    before, after = without["qlike"].mean(), with_idea["qlike"].mean()
    change = after / before - 1
    if without["seed"].nunique() > 1:
        groups, needed, word = "seed", 4, "seeds"
    else:
        groups, word = without.index.year, "years"
        needed = int(np.ceil(0.75 * groups.nunique()))  # 3 of 4
    difference = with_idea.groupby(groups)["qlike"].mean() - without.groupby(groups)["qlike"].mean()
    better = int((difference < 0).sum())
    keep = change <= -0.01 and better >= needed
    return keep, f"{before:.4f} -> {after:.4f} ({change:+.1%}), better in {better} of {len(difference)} {word}"


def luck_check(baseline, ideas, block=20, repeats=2000, seed=0):
    """Could the best of many ideas be luck? White's reality check.

    baseline: one QLIKE per day. ideas: one column of QLIKE per idea, same days.
    We redraw the days in blocks after removing each idea's real gain, so that every idea is
    worthless by construction, and look at the best gain that still appears. Returns the best real
    gain, the gain luck reaches 5% of the time, how often luck does at least as well, and the same
    chance with every gain divided by its own uncertainty.

    The last one (Hansen, 2005) is fairer when some ideas are terrible: their scores jump around so
    much that without the division they decide alone what "luck" can reach.
    """
    gains = (-ideas.sub(baseline, axis=0)).to_numpy()
    average = gains.mean(axis=0)
    no_gain = gains - average
    random = np.random.default_rng(seed)
    n = len(gains)
    n_blocks = int(np.ceil(n / block))
    lucky = np.empty((repeats, gains.shape[1]))
    for r in range(repeats):
        starts = random.integers(0, n - block + 1, size=n_blocks)
        positions = (starts[:, None] + np.arange(block)).ravel()[:n]
        lucky[r] = no_gain[positions].mean(axis=0)
    best = lucky.max(axis=1)
    spread = lucky.std(axis=0) + 1e-12  # an idea equal to the baseline has no spread at all
    fair_chance = np.mean((lucky / spread).max(axis=1) >= (average / spread).max())
    return average.max(), np.quantile(best, 0.95), np.mean(best >= average.max()), fair_chance


# ---------- ranges and chances ----------

def weighted_quantile(values, weights, share):
    """The value below which `share` of the total weight lies."""
    order = np.argsort(values)
    below = np.cumsum(weights[order]) - weights[order] / 2
    return np.interp(share, below / weights.sum(), values[order])


def ranges_and_chances(forecasts, wild_from, method="monthly", max_days=365, min_days=180):
    """An 80% range and the chance of a WILD day, from errors on earlier unseen days.

    forecasts: one row per day. wild_from: the volatility above which each day counts as WILD.
    method:
      monthly   errors up to the end of last month, all counting the same
      daily     errors up to yesterday
      recent    as daily, but an error 60 days old counts half
      widen     as daily, and the range grows after each miss and shrinks a little after each hit
    """
    error = (forecasts["actual_log_vol"] - forecasts["log_vol"]).to_numpy()
    months = forecasts.index.to_period("M")
    last_month_end = np.searchsorted(months, months)  # how many days came before each day's month
    outside = 0.2  # the share of days that may fall outside. Only "widen" changes it
    rows = []
    for t, day in enumerate(forecasts.index):
        # Every method starts on the same day, so that all are scored on the same days.
        if last_month_end[t] < min_days:
            continue
        known = last_month_end[t] if method == "monthly" else t
        past = error[max(0, known - max_days):known]
        weights = np.ones(len(past))
        if method == "recent":
            weights = 0.5 ** (np.arange(len(past))[::-1] / 60)
            low, high = weighted_quantile(past, weights, [outside / 2, 1 - outside / 2])
        else:
            low, high = np.quantile(past, [outside / 2, 1 - outside / 2])
        centre = forecasts["log_vol"].iloc[t]
        rows.append({"day": day, "low": np.exp(centre + low), "high": np.exp(centre + high),
                     "wild_chance": np.average(centre + past > np.log(wild_from[day]), weights=weights)})
        if method == "widen":
            # A miss lowers the share allowed outside by 0.016, a hit raises it by 0.004. If 20% of
            # days miss, the two cancel out. Day t's result is used from day t + 1 on.
            missed = not low < error[t] < high
            outside = float(np.clip(outside + 0.02 * (0.2 - missed), 0.01, 0.5))
    return pd.DataFrame(rows).set_index("day")


def interval_score(actual, low, high, outside=0.2):
    """Judges a range, in logs: its width plus a fine for each miss. Lower is better.

    The fine is 2 / 0.2 = 10 times the distance by which the range was missed. It is set so that
    neither a very wide nor a very narrow range can win by cheating.
    """
    actual, low, high = np.log(actual), np.log(low), np.log(high)
    missed_by = (low - actual).clip(lower=0) + (actual - high).clip(lower=0)
    return high - low + 2 / outside * missed_by


# ---------- comparing two models ----------

def difference_range(difference, block=20, repeats=5000, seed=0):
    """95% range for the average daily QLIKE difference between two models.

    We redraw the test period many times and see how much the average moves. Whole blocks
    of 20 days are drawn because neighbouring days are alike, not independent.
    """
    values = np.asarray(difference)
    random = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(values) / block))
    starts = random.integers(0, len(values) - block + 1, size=(repeats, n_blocks))
    positions = (starts[:, :, None] + np.arange(block)).reshape(repeats, -1)[:, :len(values)]
    return np.percentile(values[positions].mean(axis=1), [2.5, 97.5])


# ---------- tomorrow ----------

def forecast_tomorrow(model, days, setting, seeds, extra=()):
    """Train on every past day and forecast the day after the last one.

    Returns the day, the typical volatility, the forecast variance (corrected for bias, the
    number QLIKE scores), and the two cut-offs between CALM, NORMAL and WILD, which split the
    training days into three equal groups.
    """
    if np.isnan(days["vol"].iloc[-1]):
        raise ValueError("The last day has no volatility, so there is nothing to forecast from.")
    train_days = usable_days(days)
    tomorrow = days.index[-1] + pd.Timedelta(days=1)
    # Add an empty row for tomorrow. Models only look at the rows before it.
    table = days.reindex(days.index.append(pd.DatetimeIndex([tomorrow])))
    more = extra_examples(extra, setting, days, tomorrow)
    options = {"extra": more} if more else {}
    actual = np.log(days.loc[train_days, "vol"])
    forecasts, variances = [], []
    for seed in seeds:
        raw = model(table, train_days, pd.DatetimeIndex([tomorrow]), setting, seed, **options)
        train_forecast = raw.drop(tomorrow)
        log_vol, variance = correct_bias(
            actual.loc[train_forecast.index], train_forecast, raw.loc[[tomorrow]])
        forecasts.append(log_vol.iloc[0])
        variances.append(np.log(variance.iloc[0]))
    if np.isnan(forecasts).any():
        raise ValueError("The forecast is empty, so an input for today is missing.")
    # Seeds disagree a little, so use their average.
    cutoffs = np.quantile(days.loc[train_days, "vol"], [1 / 3, 2 / 3])
    return tomorrow, np.exp(np.mean(forecasts)), np.exp(np.mean(variances)), cutoffs


def label(vol, cutoffs):
    """CALM, NORMAL or WILD."""
    return ["CALM", "NORMAL", "WILD"][int(np.searchsorted(cutoffs, vol))]


def past_cutoffs(days, forecast_days):
    """The CALM/NORMAL/WILD cut-offs for each day, using only days before its month.

    This is what predict.py would have used at the time, so no future is involved.
    """
    train = days.loc[usable_days(days), "vol"]
    rows = {}
    for day in forecast_days:
        month_start = day.replace(day=1)
        if month_start not in rows:
            rows[month_start] = np.quantile(train[train.index < month_start], [1 / 3, 2 / 3])
    return [rows[day.replace(day=1)] for day in forecast_days]
