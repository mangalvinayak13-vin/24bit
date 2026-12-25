"""The forecasting methods.

Every model is a plain function with the same shape:

    model(days, train_days, forecast_days, setting, seed) -> log-volatility forecasts

days           the daily table from target.py
train_days     the days whose volatility the model may learn from
forecast_days  the days to forecast
setting        a dictionary from the settings file
seed           only used by models with randomness

It returns forecasts for the training days followed by the forecast days. The training
forecasts are needed to measure the bias. A forecast for day t uses days before t only.
"""

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from btcvol.features import feature_columns
from btcvol.options import clue_columns


# ---------- helpers ----------

def recent(train_days, window):
    """Keep only the last `window` training days. None means keep all."""
    return train_days if window is None else train_days[-window:]


def weekday_pattern(log_vol, train_days):
    """How far each weekday usually is from the average, learned from training days only."""
    known = log_vol.loc[train_days]
    usual = known.groupby(known.index.day_of_week).mean() - known.mean()
    return pd.Series(log_vol.index.day_of_week, index=log_vol.index).map(usual).fillna(0)


# ---------- simple rivals ----------

def last_value(days, train_days, forecast_days, setting, seed):
    """Tomorrow = today."""
    forecast = np.log(days["vol"]).shift(1)
    return forecast.loc[train_days.append(forecast_days)]


def ewma(days, train_days, forecast_days, setting, seed):
    """Weighted average of the past. Each day back counts `decay` times as much as the next."""
    average = np.log(days["vol"]).ewm(alpha=1 - setting["decay"], ignore_na=True).mean()
    return average.shift(1).loc[train_days.append(forecast_days)]


# ---------- GARCH(1,1) ----------

def garch_variance(returns, omega, alpha, beta):
    """Tomorrow's variance = omega + alpha * (today's return)^2 + beta * today's variance.

    Element t is the variance expected for day t, using returns before t.
    lfilter runs exactly this loop, but in fast compiled code.
    """
    start = omega / (1 - alpha - beta)  # the long-run average variance
    news = omega + alpha * returns[:-1] ** 2
    rest, _ = lfilter([1.0], [1.0, -beta], news, zi=[beta * start])
    return np.concatenate([[start], rest])


def unpack_garch(numbers):
    """Turn any numbers into valid GARCH settings: all positive and alpha + beta < 1."""
    omega = np.exp(numbers[0])
    persistence = 0.9999 / (1 + np.exp(-numbers[1]))  # alpha + beta
    alpha = persistence / (1 + np.exp(-numbers[2]))
    fat_tails = 2.05 + np.exp(numbers[3])             # Student-t degrees of freedom
    return omega, alpha, persistence - alpha, fat_tails


def fit_garch(returns, dist):
    """Find the GARCH numbers that make the observed returns most likely."""
    def badness(numbers):
        omega, alpha, beta, nu = unpack_garch(numbers)
        variance = garch_variance(returns, omega, alpha, beta)
        squared = returns ** 2 / variance
        if dist == "normal":
            return 0.5 * np.mean(np.log(variance) + squared)
        # Student-t: like the normal curve, but extreme days are less surprising.
        constant = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu - 2)
        return np.mean(0.5 * np.log(variance) + (nu + 1) / 2 * np.log1p(squared / (nu - 2))) - constant

    # Start from typical values: alpha + beta = 0.95, alpha = 0.1.
    start = [np.log(0.05 * np.var(returns)), np.log(0.95 / 0.05), np.log(0.1 / 0.85), np.log(4.0)]
    best = minimize(badness, start, method="Nelder-Mead",
                    options={"maxiter": 4000, "maxfev": 4000, "xatol": 1e-4, "fatol": 1e-8})
    return unpack_garch(best.x)[:3]


def garch(days, train_days, forecast_days, setting, seed):
    """GARCH(1,1) on daily returns, turned into a log-volatility forecast."""
    fit_days = recent(train_days, setting["window"])
    # Returns in percent keep the numbers near 1, which helps the search.
    history = days.loc[fit_days[0]:forecast_days[-1], "daily_return"] * 100
    fit_part = history.loc[:fit_days[-1]].to_numpy()
    centre = fit_part.mean()
    omega, alpha, beta = fit_garch(fit_part - centre, setting["dist"])
    variance = garch_variance(history.to_numpy() - centre, omega, alpha, beta)
    log_vol = pd.Series(0.5 * np.log(variance) - np.log(100), index=history.index)
    return log_vol.loc[fit_days.append(forecast_days)]


# ---------- HAR ----------

def har_inputs(log_vol, average):
    """1-day, 7-day and 30-day average volatility, known at the end of each day."""
    # Average the logs, the volatility, or the variance. The last one lets wild days count most.
    power = {"log": 0, "vol": 1, "var": 2}[average]
    values = np.exp(power * log_vol) if power else log_vol
    table = pd.DataFrame({
        "day": values,
        "week": values.rolling(7, min_periods=5).mean(),
        "month": values.rolling(30, min_periods=24).mean(),
    })
    return np.log(table) / power if power else table


def fit_line(x, y, day_weights, loss, shrink=0):
    """Find the weights of a straight-line fit.

    shrink adds that many made-up days which all say "this input does nothing". It pulls every
    weight towards zero, except the constant. Real evidence has to outvote them (ridge regression).
    """
    root = np.sqrt(day_weights)
    if shrink and loss == "qlike":
        raise ValueError("shrink only works with the squared loss")
    # One extra row per input. Using its spread makes the pull equal for inputs of any size. The
    # constant has no spread, so it is left free.
    pull = np.diag(np.sqrt(shrink) * x.std(axis=0))
    rows = np.vstack([x * root[:, None], pull])
    weights = np.linalg.lstsq(rows, np.append(y * root, np.zeros(len(pull))), rcond=None)[0]
    if loss == "qlike":
        # Start from the usual fit, then walk downhill on QLIKE itself (Newton's method).
        for _ in range(50):
            ratio = np.exp(2 * (y - x @ weights))
            slope = x.T @ (day_weights * (1 - ratio))
            curve = (x * (day_weights * 2 * ratio)[:, None]).T @ x
            step = np.linalg.lstsq(curve, slope, rcond=None)[0]
            weights = weights - step
            if np.abs(step).max() < 1e-9:
                break
    return weights


def clock_columns(table, start_hour):
    """Tell the model what time the forecast is made. Sine and cosine make 23:00 close to 00:00."""
    angle = 2 * np.pi * start_hour / 24
    return table.assign(clock_sin=np.sin(angle), clock_cos=np.cos(angle))


def har_table(days, setting, start_hour, pattern):
    """All inputs of HAR. The row for day t only holds what was known before t."""
    # Optionally measure the past with another step size. The answer stays the 5-minute volatility.
    measured = np.log(days["vol"])
    if "measure" in setting:
        measured = (np.log(days[setting["measure"]]) / 2).ffill(limit=7)
    inputs = har_inputs(measured - pattern, setting["average"])
    if setting.get("only_features"):
        inputs = inputs[[]]  # for rivals that ignore past volatility, such as DVOL alone
    inputs = inputs.join(feature_columns(days, setting.get("features", ()), start_hour))
    if "every_hours" in setting:
        inputs = clock_columns(inputs, start_hour)
    inputs.insert(0, "constant", 1.0)
    return inputs.shift(1)


def without(setting, name):
    return {key: value for key, value in setting.items() if key != name}


def har(days, train_days, forecast_days, setting, seed, extra=()):
    """Linear fit: log vol = a + b*day + c*week + d*month (+ extra features).

    Optional settings: features, weekday_adjust (remove the weekday pattern first),
    half_life (a day this many days old counts half as much), loss ("squared" or "qlike"),
    every_hours and coins (more examples to learn from, given in `extra`), shrink (see fit_line),
    windows (average the same model trained on each of these numbers of days).
    """
    if "windows" in setting:
        parts = [har(days, train_days, forecast_days, {**without(setting, "windows"), "window": window}, seed, extra)
                 for window in setting["windows"]]
        # Keep the days that every part was trained on, which are those of the shortest window.
        return pd.concat(parts, axis=1, join="inner").mean(axis=1)
    log_vol = np.log(days["vol"])
    pattern = pd.Series(0.0, index=days.index)
    if setting.get("weekday_adjust"):
        pattern = weekday_pattern(log_vol, train_days)
    inputs = har_table(days, setting, 0, pattern)
    fit_days = recent(train_days, setting["window"])
    # A source that starts late has empty rows at first. Train only where every input exists.
    fit_days = fit_days[inputs.loc[fit_days].notna().all(axis=1)]

    x, y = [inputs.loc[fit_days]], [(log_vol - pattern).loc[fit_days]]
    for start_hour, table in extra:
        more = har_table(table, setting, start_hour, 0)
        rows = usable_rows(table, more, fit_days[0])
        x.append(more.loc[rows])
        y.append(np.log(table["vol"]).loc[rows])
    x, y = pd.concat(x), pd.concat(y)

    age = (fit_days[-1] - x.index).days.to_numpy()
    half_life = setting.get("half_life")
    day_weights = 0.5 ** (age / half_life) if half_life else np.ones(len(x))
    weights = fit_line(x.to_numpy(), y.to_numpy(), day_weights, setting.get("loss", "squared"),
                       setting.get("shrink", 0))
    # Only the usual midnight days are returned, so the bias is measured on those alone.
    all_days = fit_days.append(forecast_days)
    return inputs.loc[all_days] @ weights + pattern.loc[all_days]


def har_options(days, train_days, forecast_days, setting, seed, extra=()):
    """HAR, then a small correction learned from option prices (docs/rules.md, round 4)."""
    base = har(days, train_days, forecast_days, setting, seed, extra)
    clues = clue_columns(days).shift(1).loc[base.index].dropna()
    clues.insert(0, "constant", 1.0)
    learn = clues.index.difference(forecast_days)
    if len(learn) < 180:
        return base
    errors = (np.log(days["vol"]) - base).loc[learn]
    weights = fit_line(clues.loc[learn].to_numpy(), errors.to_numpy(), np.ones(len(learn)), "squared", shrink=100)
    # Days without clues get no correction.
    return base + (clues @ weights).reindex(base.index).fillna(0.0)


def usable_rows(table, inputs, first_day):
    """Rows of an extra table that have an answer and every input."""
    good = table["vol"].notna() & inputs.notna().all(axis=1)
    return table.index[good & (table.index >= first_day)]


# ---------- boosted trees ----------

def trees(days, train_days, forecast_days, setting, seed, extra=()):
    """Many small decision trees, each one correcting the errors of the trees before it.

    They read the same inputs as HAR. With on_har, the trees start from HAR's forecast instead of
    from the average, so they only have to learn what a straight line cannot.
    """
    log_vol = np.log(days["vol"])
    fit_days = recent(train_days, setting["window"])
    # Trees can handle an empty input, so days before DVOL existed can stay.
    inputs = har_table(days, setting, 0, 0).drop(columns="constant")
    base = pd.Series(log_vol.loc[fit_days].mean(), index=days.index)
    if setting.get("on_har"):
        base = har(days, train_days, forecast_days, setting, seed)
        fit_days = fit_days.intersection(base.index)
    model = HistGradientBoostingRegressor(
        learning_rate=setting["lr"], max_iter=setting["trees"], max_leaf_nodes=setting["leaves"],
        min_samples_leaf=setting["min_days"], early_stopping=False, random_state=seed)
    all_days = fit_days.append(forecast_days)
    with threadpool_limits(1):  # many tests run side by side, so each uses one core
        model.fit(inputs.loc[fit_days].to_numpy(), (log_vol - base).loc[fit_days].to_numpy())
        steps = model.predict(inputs.loc[all_days].to_numpy())
    return base.loc[all_days] + steps


# ---------- LSTM ----------

HIDDEN_DAYS = 180  # training days hidden to find out when to stop training
LOOKBACK = 30  # days the LSTM reads, the same reach as HAR


class SmallLSTM(torch.nn.Module):
    """Reads the days one by one, keeps a small memory, then outputs one number."""

    def __init__(self, n_inputs, hidden, dropout=0):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_inputs, hidden, batch_first=True)
        self.output = torch.nn.Linear(hidden, 1)
        self.dropout = dropout

    def forget(self, x):
        """Switch off a random part while training, so the net cannot lean on any single number."""
        return torch.nn.functional.dropout(x, self.dropout) if self.dropout and self.training else x

    def forward(self, x):
        memory, _ = self.lstm(self.forget(x))
        return self.output(self.forget(memory[:, -1])).squeeze(1)  # use the memory after the last day


def lstm_table(days, setting, start_hour=0):
    return pd.DataFrame({"log_vol": np.log(days["vol"])}).join(
        feature_columns(days, setting.get("features", ()), start_hour))


def scaled(table, training, setting, start_hour=0):
    """Give each column mean 0 and spread 1 over the training days.

    Mean and spread come from training days only. Using all days would be a leak.
    """
    table = (table - training.mean()) / training.std()
    # A missing day repeats the last known value. Before any value exists, use the average (0).
    table = table.ffill().fillna(0)
    return clock_columns(table, start_hour) if "every_hours" in setting else table


def make_windows(inputs, wanted_days):
    """For each wanted day t, stack the 30 days t-30 ... t-1. Day t itself is not included."""
    values = inputs.to_numpy(dtype=np.float32)
    positions = inputs.index.get_indexer(wanted_days)
    return torch.from_numpy(np.stack([values[p - LOOKBACK:p] for p in positions]))


GATES = ["let_in", "keep", "new", "let_out"]  # the order in which torch stores the four gates


def more_willing_to_remember(net, amount):
    """Change the bias of the gate that decides what the net keeps. Below zero it forgets faster."""
    size, row = net.lstm.hidden_size, GATES.index("keep")
    with torch.no_grad():
        net.lstm.bias_ih_l0[row * size:(row + 1) * size] += amount


def train_net(net, x, y, spread, setting, rounds, lr, batch=64, after_round=None):
    """Show the net all examples, `rounds` times, and adjust its weights after every batch."""
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=setting.get("weight_decay", 0))
    for number in range(1, rounds + 1):
        net.train()
        for some in torch.randperm(len(x)).split(batch):
            error = y[some] - net(x[some])
            if setting.get("loss") == "qlike":
                gap = 2 * spread * error  # log of actual variance / forecast variance
                loss = torch.mean(torch.exp(gap) - gap - 1)
            else:
                loss = torch.mean(error ** 2)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        net.eval()
        if after_round:
            after_round(number)


def best_rounds(net, x, y, spread, setting, hidden_days):
    """How many rounds of training forecast the last few training days best?

    Those days are hidden from this trial net. The real net is then trained on all days.
    """
    errors = {}

    def check(number):
        with torch.no_grad():
            errors[number] = float(torch.mean((y[-hidden_days:] - net(x[-hidden_days:])) ** 2))

    # Day t's answer is known before day t + 1 begins, so no gap is needed between the two parts.
    train_net(net, x[:-hidden_days], y[:-hidden_days], spread, setting, setting["epochs"], setting["lr"],
              after_round=check)
    return min(errors, key=errors.get)


def lstm(days, train_days, forecast_days, setting, seed, extra=()):
    """Train a small LSTM and return its forecasts.

    Settings: hidden, lr, epochs. Optional:
    features, window, loss ("squared" or "qlike"), dropout, weight_decay
    every_hours and coins   more examples to learn from, given in `extra`
    on_har                  a HAR setting. The LSTM starts from its forecast and learns only its errors
    stop_in_time            choose the number of rounds on hidden days. epochs is then the most allowed
    remember                [change before training, change after it] of the net's willingness to remember
    nets                    average this many nets with different random starts
    pretrain                rounds on all examples together, before the usual rounds on Bitcoin alone
    """
    if setting.get("nets", 1) > 1:
        return sum(lstm(days, train_days, forecast_days, {**setting, "nets": 1}, 100 * (seed + 1) + number, extra)
                   for number in range(setting["nets"])) / setting["nets"]
    torch.manual_seed(seed)   # same seed, same result
    torch.set_num_threads(1)  # many tests run side by side, so each uses one core

    table = lstm_table(days, setting)
    train_days = recent(train_days, setting.get("window"))
    # If a source starts late, train only from when 30 days of it exist.
    late = max(table[column].first_valid_index() for column in table)
    if late > days.index[0] + pd.Timedelta(days=60):
        train_days = train_days[train_days >= late + pd.Timedelta(days=LOOKBACK)]

    training = table.loc[:train_days[-1]]
    inputs = scaled(table, training, setting)
    log_vol = np.log(days["vol"])
    base = pd.Series(0.0, index=days.index)
    if "on_har" in setting:
        base = har(days, train_days, forecast_days, setting["on_har"], seed, extra)
        extra = ()  # HAR has used them. The LSTM learns HAR's errors on the usual days only
        train_days = train_days.intersection(base.index)
        log_vol = log_vol - base  # what is left to learn
    centre, spread = log_vol.loc[train_days].mean(), log_vol.loc[train_days].std()

    def answers(values):
        return torch.tensor(((values - centre) / spread).to_numpy(dtype=np.float32))

    x, y = make_windows(inputs, train_days), answers(log_vol.loc[train_days])
    all_x, all_y, all_dates = [x], [y], [train_days]
    for start_hour, other in extra:
        more = scaled(lstm_table(other, setting, start_hour), training, setting, start_hour)
        rows = usable_rows(other, more, max(train_days[0], other.index[0] + pd.Timedelta(days=LOOKBACK)))
        if len(rows):
            all_x.append(make_windows(more, rows))
            all_y.append(answers(np.log(other["vol"]).loc[rows]))
            all_dates.append(rows)
    all_x, all_y = torch.cat(all_x), torch.cat(all_y)
    all_dates = np.concatenate(all_dates)

    def make_net(before=None):
        """A new net. If it learns from other coins first, only from days before a date."""
        net = SmallLSTM(x.shape[2], setting["hidden"], setting.get("dropout", 0))
        more_willing_to_remember(net, setting.get("remember", [0, 0])[0])
        if setting.get("pretrain"):
            seen = torch.from_numpy(all_dates < (before or np.datetime64("2100")))
            train_net(net, all_x[seen], all_y[seen], spread, setting, setting["pretrain"], setting["lr"], batch=256)
        return net

    if not setting.get("pretrain"):
        x, y = all_x, all_y  # one round of training for everything together
    rounds = setting["epochs"]
    if setting.get("stop_in_time"):
        if extra and not setting.get("pretrain"):
            raise ValueError("stop_in_time needs Bitcoin days only, so use it with pretrain")
        trial = make_net(before=train_days[-HIDDEN_DAYS].to_datetime64())
        rounds = best_rounds(trial, x, y, spread, setting, HIDDEN_DAYS)
    net = make_net()
    train_net(net, x, y, spread, setting, rounds, setting["lr"])
    more_willing_to_remember(net, setting.get("remember", [0, 0])[1])

    all_days = train_days.append(forecast_days)
    with torch.no_grad():
        forecast = net(make_windows(inputs, all_days)).numpy().astype(float)
    return pd.Series(forecast * spread + centre, index=all_days) + base.loc[all_days]


MODELS = {"last_value": last_value, "ewma": ewma, "garch": garch, "har": har, "har_options": har_options, "trees": trees,
          "lstm": lstm}
