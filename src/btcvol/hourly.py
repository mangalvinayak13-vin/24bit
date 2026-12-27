"""Round 5: a neural net that reads the last 7 days hour by hour and learns from many coins.

It is trained in three steps:
  1. copy   on the design coins, learn to give the same forecast as HAR
  2. real   on the design coins, learn what really happened
  3. last   on the coin we want to forecast, learn what is special about it

An example is one stretch of 24 hours, named by the moment it starts. Its inputs hold only what was known
at that moment. Examples start at 00:00 and at 12:00, like those of the final HAR. Only the ones that
start at 00:00 are forecast and scored.
"""

import hashlib

import numpy as np
import pandas as pd
import torch

from btcvol import data, evaluate, laptop, models, sources, target

HOURS = 168          # 7 days
LEARN_DAYS = 1095    # HAR also learns from the last 3 years
QUIET = 1e-4         # an hour with a volatility below 0.01% is treated as 0.01%
ONE_DAY = pd.Timedelta(days=1)
# The final HAR (configs/live.yaml, main).
HAR = {"window": LEARN_DAYS, "average": "vol", "every_hours": 12,
       "features": ["sat_sun", "last_hours", "harq", "buy_share", "dvol", "open_interest"]}


# ---------- which coins ----------

def split_coins(last_days):
    """Split the coins into 20 design coins and 10 unseen coins, by the rule in docs/rules.md.

    last_days: for each coin, the last day it traded. SHA-256 turns a name into a fixed, scrambled code,
    so the order has nothing to do with the coin itself.
    """
    allowed = [coin for coin, last in last_days.items()
               if coin != "ETHUSDT" and last >= pd.Timestamp("2022-12-31")]
    unseen = sorted(sorted(allowed, key=lambda coin: hashlib.sha256(coin.encode()).hexdigest())[:10])
    return sorted(set(last_days) - set(unseen)), unseen


# ---------- the inputs ----------

def hour_table(candles):
    """One row per hour, named by the moment the hour starts: its volatility and its share of buyers."""
    hour = candles["time"].dt.tz_localize(None).dt.floor("h")
    squared = (target.five_minute_returns(candles) ** 2).groupby(hour)
    volume = candles["volume"].groupby(hour).sum()
    vol = np.sqrt(squared.mean() * 12).where(squared.count() >= 6)  # at least half of the 12 returns
    table = pd.DataFrame({
        "hour_vol": np.log(vol.clip(lower=QUIET)),
        "hour_buyers": candles["bought"].groupby(hour).sum() / volume - 0.5,
    })
    return table.reindex(pd.date_range(table.index[0], table.index[-1], freq="h"))


def coin_tables(candles):
    """The daily table, the same with days that start at 12:00, and the hourly table."""
    # DVOL and open interest are Bitcoin's for every coin.
    midnight, noon = [sources.add_other(target.daily_table(candles, start_hour=h), start_hour=h) for h in (0, 12)]
    return midnight, noon, hour_table(candles)


def make_examples(midnight, noon):
    """All examples of a coin. The columns of `inputs` are exactly the inputs of the final HAR."""
    parts = []
    for hour, table in [(0, midnight), (12, noon)]:
        inputs = models.har_table(table, HAR, hour, 0)  # already moved one row, so only the past
        with np.errstate(divide="ignore"):
            answer = np.log(table["vol"]).replace(-np.inf, np.nan)
        usable = table.index.isin(evaluate.usable_days(table)) if hour == 0 else answer.notna()
        part = inputs.assign(answer=answer, usable=usable)
        part.index = part.index + pd.Timedelta(hours=hour)
        parts.append(part)
    return pd.concat(parts).sort_index()


def load_coin(coin):
    """Everything about one coin. 2026 is never loaded."""
    midnight, noon, hours = coin_tables(data.load_candles(coin=coin))
    return {"midnight": midnight, "noon": noon, "hours": hours, "examples": make_examples(midnight, noon)}


def input_names(examples):
    return [name for name in examples.columns if name not in ("answer", "usable")]


def learning_examples(examples, now):
    """The examples HAR may learn from at the moment `now`: those that were over by then."""
    known = examples[examples["usable"] & (examples.index + ONE_DAY <= now)]
    midnights = known.index[known.index.hour == 0][-LEARN_DAYS:]
    if len(midnights) == 0:
        return known
    known = known.dropna()  # DVOL starts in March 2021
    return known[known.index >= midnights[0]]


def make_scale(table):
    """The average and the spread of each column. Measured on the past only."""
    return table.mean(), table.std().clip(lower=1e-6)


def apply_scale(table, scale):
    """Average 0 and spread 1, so that all coins look alike. Extreme values are cut off at 5."""
    average, spread = scale
    return ((table - average) / spread).clip(-5, 5)


def measure_scales(coin, now):
    """How to scale the daily inputs, the hours and the answer of a coin, known at the moment `now`."""
    learn = learning_examples(coin["examples"], now)
    hours = coin["hours"].loc[learn.index[0] - 7 * ONE_DAY:now - pd.Timedelta(hours=1)]
    inputs = learn[input_names(learn)].drop(columns="constant")
    return learn, {"inputs": make_scale(inputs), "hours": make_scale(hours),
                   "centre": learn["answer"].mean(), "spread": learn["answer"].std()}


def make_tensors(coin, starts, scales):
    """The scaled daily inputs, and the 168 hours that ended when each example starts."""
    names = scales["inputs"][0].index
    inputs = apply_scale(coin["examples"].loc[starts, names], scales["inputs"])
    # A missing hour counts as an average hour.
    hours = apply_scale(coin["hours"], scales["hours"]).fillna(0)
    first = ((starts - hours.index[0]) // pd.Timedelta(hours=1)).to_numpy() - HOURS
    values = hours.to_numpy(np.float32)
    windows = np.stack([values[p:p + HOURS] for p in first])  # hour p + 167 is the last one that is over
    return torch.from_numpy(windows), torch.tensor(inputs.to_numpy(np.float32))


# ---------- the net ----------

class HourlyNet(torch.nn.Module):
    """One part reads the hours and sums them up in a few numbers. The other part adds HAR's inputs.

    design: cells (size), reader ("conv", "gru" or "none"), line (add a straight line next to the net)
    """

    def __init__(self, n_inputs, design):
        super().__init__()
        cells, self.kind = design["cells"], design["reader"]
        if self.kind == "conv":
            # 168 hours -> 28 blocks of 6 hours -> 7 days -> 1 week
            self.reader = torch.nn.Sequential(
                torch.nn.Conv1d(2, cells, 6, stride=6), torch.nn.ReLU(),
                torch.nn.Conv1d(cells, cells, 4, stride=4), torch.nn.ReLU(),
                torch.nn.Conv1d(cells, cells, 7), torch.nn.ReLU())
        elif self.kind == "gru":
            self.reader = torch.nn.GRU(2, cells, batch_first=True)
        n_read = 0 if self.kind == "none" else cells
        self.mix = torch.nn.Sequential(
            torch.nn.Linear(n_read + n_inputs, 2 * cells), torch.nn.ReLU(), torch.nn.Linear(2 * cells, 1))
        self.line = torch.nn.Linear(n_inputs, 1) if design["line"] else None

    def forward(self, hours, inputs):
        parts = [inputs]
        if self.kind == "conv":
            parts.append(self.reader(hours.transpose(1, 2)).squeeze(2))
        elif self.kind == "gru":
            parts.append(self.reader(hours)[0][:, -1])  # the memory after the last hour
        answer = self.mix(torch.cat(parts, dim=1))
        if self.line is not None:
            answer = answer + self.line(inputs)
        return answer.squeeze(1)


def train(net, hours, inputs, answers, spread, loss, rounds, speed, batch, only_output=False):
    """Show the net all examples `rounds` times and adjust its weights after every batch.

    spread turns scaled answers back into logs. QLIKE needs that, the squared error does not.
    """
    weights = [w for name, w in net.named_parameters() if not (only_output and name.startswith("reader"))]
    optimiser = torch.optim.Adam(weights, lr=speed)
    for _ in range(rounds):
        for some in torch.randperm(len(answers)).split(batch):
            error = answers[some] - net(hours[some], inputs[some])
            if loss == "qlike":
                gap = 2 * spread[some] * error              # log of real variance / forecast variance
                gap = gap.clamp(max=3)                      # one crash must not decide everything
                badness = torch.mean(torch.exp(gap) - gap - 1)
            else:
                badness = torch.mean(error ** 2)
            optimiser.zero_grad()
            badness.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)    # no huge steps
            optimiser.step()


def har_copy(learn):
    """HAR's own forecasts of the examples it learned from. This is what the net copies first."""
    x = learn[input_names(learn)].to_numpy()
    weights = models.fit_line(x, learn["answer"].to_numpy(), np.ones(len(x)), "squared")
    return x @ weights


def mixed_answers(answers, copies, design):
    """What to aim for in steps 2 and 3. With har_share 0.5 it is halfway between the truth and HAR."""
    share_of_har = design.get("har_share", 0)
    return (1 - share_of_har) * answers + share_of_har * copies


def train_on_many(coins, now, design, seed):
    """Steps 1 and 2: learn from all design coins, using only what was over at the moment `now`."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # several trainings run side by side
    hours, inputs, answers, copies, spreads = [], [], [], [], []
    for coin in coins:
        learn, scales = measure_scales(coin, now)
        h, x = make_tensors(coin, learn.index, scales)
        hours.append(h)
        inputs.append(x)
        for values, store in [(learn["answer"].to_numpy(), answers), (har_copy(learn), copies)]:
            store.append(torch.tensor((values - scales["centre"]) / scales["spread"], dtype=torch.float32))
        spreads.append(torch.full((len(learn),), scales["spread"], dtype=torch.float32))
    hours, inputs, answers, copies, spreads = [torch.cat(p) for p in (hours, inputs, answers, copies, spreads)]
    net = HourlyNet(inputs.shape[1], design)
    if design["copy_rounds"]:
        train(net, hours, inputs, copies, spreads, "squared", design["copy_rounds"], design["speed"], 256)
    train(net, hours, inputs, mixed_answers(answers, copies, design), spreads, design["loss"],
          design["real_rounds"], design["speed"], 256)
    return net.state_dict()


def forecast_month(coin, month, design, nets):
    """Step 3 for one coin and one month, then the average of the nets, corrected for bias."""
    torch.set_num_threads(1)
    examples, now = coin["examples"], month.start_time
    wanted = examples[examples["usable"] & (examples.index.hour == 0) & (examples.index >= now)
                      & (examples.index <= month.end_time)].dropna()
    if len(wanted) == 0:
        return None
    learn, scales = measure_scales(coin, now)
    centre, spread = scales["centre"], scales["spread"]
    hours, inputs = make_tensors(coin, learn.index, scales)
    answers = mixed_answers(learn["answer"].to_numpy(), har_copy(learn), design)
    answers = torch.tensor((answers - centre) / spread, dtype=torch.float32)
    midnights = learn.index[learn.index.hour == 0]
    asked = midnights.append(wanted.index)
    asked_hours, asked_inputs = make_tensors(coin, asked, scales)

    total = 0
    for seed, weights in enumerate(nets):
        torch.manual_seed(seed)
        net = HourlyNet(inputs.shape[1], design)
        net.load_state_dict(weights)
        train(net, hours, inputs, answers, torch.full_like(answers, spread), design["loss"], design["last_rounds"],
              design["last_speed"], 64, design["last_only_output"])
        with torch.no_grad():
            total = total + net(asked_hours, asked_inputs).numpy().astype(float)
    raw = pd.Series(total / len(nets) * spread + centre, index=asked)
    return finish(raw, learn["answer"].loc[midnights], wanted["answer"])


def finish(raw, known, wanted):
    """Correct the bias with the training days, then score. The same steps as evaluate.walk_forward."""
    log_vol, variance = evaluate.correct_bias(known, raw.loc[known.index], raw.loc[wanted.index])
    table = pd.DataFrame({"actual_log_vol": wanted, "log_vol": log_vol, "variance": variance})
    table["qlike"] = evaluate.qlike(np.exp(2 * table["actual_log_vol"]), table["variance"])
    return table


# ---------- the rivals ----------

def har_alone(coin, month):
    """The final HAR, fitted on this coin's own past."""
    days = coin["midnight"]
    usable = evaluate.usable_days(days)
    if not ((usable >= month.start_time) & (usable <= month.end_time)).any():
        return None
    return evaluate.walk_forward(models.har, days, HAR, 0, month, month, [("hour", 12, coin["noon"])])


def har_together(design_coins, wanted_coins, month):
    """HAR with one set of weights for all design coins. Each coin keeps its own averages.

    wanted_coins: {name: coin}. Returns {name: forecasts}.
    """
    now, x, y = month.start_time, [], []
    for coin in design_coins:
        learn = learning_examples(coin["examples"], now)
        away = learn.drop(columns=["constant", "usable"]).astype(float)
        away = away - away.mean()  # how far each value is from the coin's own average
        x.append(away.drop(columns="answer"))
        y.append(away["answer"])
    x, y = pd.concat(x), pd.concat(y)
    weights = models.fit_line(x.to_numpy(), y.to_numpy(), np.ones(len(x)), "squared")
    results = {}
    for name, coin in wanted_coins.items():
        examples = coin["examples"]
        days = examples[examples["usable"] & (examples.index.hour == 0)].dropna()
        wanted = days[(days.index >= now) & (days.index <= month.end_time)]
        if len(wanted) == 0:
            continue
        learn = learning_examples(examples, now)
        midnights = learn[learn.index.hour == 0]
        average = learn[x.columns].mean()
        raw = (pd.concat([midnights, wanted])[x.columns] - average) @ weights + learn["answer"].mean()
        results[name] = finish(raw, midnights["answer"], wanted["answer"])
    return results


# ---------- the verdict ----------

def per_coin(table):
    """table: one row per day, one column per coin. The average over coins, each counting the same."""
    return table.mean().mean()


def change_range(net, har, block=20, repeats=5000, seed=0):
    """95% range of the change in QLIKE (-0.01 means 1% lower).

    Blocks of 20 days are redrawn, and each block is taken for all coins together. Coins move together, so
    redrawing every coin apart would make us far too sure.
    """
    net, har = net.to_numpy(), har.to_numpy()
    random = np.random.default_rng(seed)
    n = len(net)
    changes = []
    for _ in range(repeats):
        starts = random.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        rows = (starts[:, None] + np.arange(block)).ravel()[:n]
        changes.append(np.nanmean(np.nanmean(net[rows], axis=0)) / np.nanmean(np.nanmean(har[rows], axis=0)) - 1)
    return np.percentile(changes, [2.5, 97.5])


# ---------- running everything ----------

def share(coins):
    """Give each worker one copy of the coins."""
    global shared
    shared = coins


def job(task):
    """One piece of work for one worker. It waits if the daily forecast is about to run."""
    laptop.wait_for_quiet_time()
    kind, *rest = task
    if kind == "many":       # steps 1 and 2 for one year and one random start
        design_names, year, design, seed = rest
        return train_on_many([shared[name] for name in design_names], pd.Timestamp(f"{year}-01-01"), design, seed)
    if kind == "net":        # step 3 for one coin and one month
        name, month, design, nets = rest
        return {name: forecast_month(shared[name], month, design, nets)}
    if kind == "har":
        name, month = rest
        return {name: har_alone(shared[name], month)}
    design_names, wanted, month = rest
    return har_together([shared[name] for name in design_names], {name: shared[name] for name in wanted}, month)


def collect(results):
    """One long table of forecasts from many small ones."""
    parts = [table.assign(coin=name) for result in results for name, table in result.items() if table is not None]
    return pd.concat(parts).rename_axis("day").sort_values(["coin", "day"])


def net_forecasts(pool, design, design_names, wanted, months, n_nets=5):
    """The walk-forward forecasts of the net for all wanted coins."""
    years = sorted({month.year for month in months})
    tasks = [("many", design_names, year, design, seed) for year in years for seed in range(n_nets)]
    trained = list(pool.map(job, tasks))
    nets = {year: trained[i * n_nets:(i + 1) * n_nets] for i, year in enumerate(years)}
    return collect(pool.map(job, [("net", name, month, design, nets[month.year]) for name in wanted for month in months]))


def har_forecasts(pool, wanted, months):
    return collect(pool.map(job, [("har", name, month) for name in wanted for month in months]))


def together_forecasts(pool, design_names, wanted, months):
    return collect(pool.map(job, [("together", design_names, wanted, month) for month in months]))


def same_days(tables):
    """Put the QLIKE of several models next to each other, on the days that all of them forecast.

    Returns one table per model with a row per day and a column per coin.
    """
    wide = [table.dropna().set_index("coin", append=True)["qlike"] for table in tables]
    joined = pd.concat(wide, axis=1, join="inner")
    return [joined.iloc[:, i].unstack("coin").sort_index() for i in range(len(tables))]
