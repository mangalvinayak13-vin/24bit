"""The same LSTM as in models.py, but many of them trained side by side on the graphics chip.

Shorter training intervals mean up to 24 times more training. Doing one net at a time would take
all night, so here one net per month and seed (240 in all) take every step together. Each net
starts from the same random numbers and sees the same batches as in models.py, so apart from
rounding the forecasts are the same. tests/test_fast_lstm.py checks this.
"""

import numpy as np
import pandas as pd
import torch

from btcvol import evaluate
from btcvol.models import LOOKBACK, SmallLSTM, clock_columns, lstm_table

BATCH = 64


def run_nets(weights, x):
    """Forecasts of all nets. x: (net, example, day, input). This is the LSTM written out."""
    into, from_memory, bias_1, bias_2, out, out_bias = weights
    n_nets, n_examples, n_days, _ = x.shape
    hidden = from_memory.shape[1]
    output = x.new_zeros(n_nets, n_examples, hidden)
    memory = output
    for day in range(n_days):
        gates = (torch.bmm(x[:, :, day], into) + torch.bmm(output, from_memory)
                 + (bias_1 + bias_2)[:, None, :])
        let_in, keep, new, let_out = gates.chunk(4, 2)
        memory = torch.sigmoid(keep) * memory + torch.sigmoid(let_in) * torch.tanh(new)
        output = torch.sigmoid(let_out) * torch.tanh(memory)
    return torch.bmm(output, out).squeeze(2) + out_bias


def scale(x, centre, spread):
    """Mean 0 and spread 1. An input that does not exist yet becomes the average, as in models.py."""
    return torch.nan_to_num((x - centre) / spread, nan=0.0)


def starting_weights(n_inputs, hidden, seeds):
    """One set of weights per net, made by the ordinary LSTM. Also returns each random state."""
    parts, generators = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        net = SmallLSTM(n_inputs, hidden)
        parts.append([net.lstm.weight_ih_l0.T, net.lstm.weight_hh_l0.T, net.lstm.bias_ih_l0,
                      net.lstm.bias_hh_l0, net.output.weight.T, net.output.bias])
        generator = torch.Generator()
        generator.set_state(torch.get_rng_state())  # go on from where models.py would be
        generators.append(generator)
    return [torch.stack([p[i].detach() for p in parts]) for i in range(6)], generators


def batches(rows, epochs, generator):
    """The batches of one net, in the order in which models.py would use them."""
    for _ in range(epochs):
        for batch in torch.randperm(len(rows), generator=generator).split(BATCH):
            yield rows[batch]


def train_nets(windows, answers, centre, spread, y_centre, y_spread, train_rows, seeds, setting,
               epochs, device):
    """Train one net per entry of train_rows (row numbers into windows). Returns the weights."""
    weights, generators = starting_weights(windows.shape[2], setting["hidden"], seeds)
    weights = [w.to(device).requires_grad_() for w in weights]
    finished = [w.detach().clone() for w in weights]
    optimiser = torch.optim.Adam(weights, lr=setting["lr"])
    queues = [batches(rows, epochs, g) for rows, g in zip(train_rows, generators)]
    n_steps = [epochs * -(-len(rows) // BATCH) for rows in train_rows]
    for step in range(max(n_steps)):
        rows = torch.zeros(len(queues), BATCH, dtype=torch.long)
        share = torch.zeros(len(queues), BATCH)  # empty places in a short batch count for nothing
        for net, queue in enumerate(queues):
            batch = next(queue, None)
            if batch is not None:
                rows[net, :len(batch)] = batch
                share[net, :len(batch)] = 1 / len(batch)
        rows, share = rows.to(device), share.to(device)
        x = scale(windows[rows], centre[:, None, None, :], spread[:, None, None, :])
        y = (answers[rows] - y_centre[:, None]) / y_spread[:, None]
        loss = (share * (run_nets(weights, x) - y) ** 2).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        for net in [n for n, last in enumerate(n_steps) if last == step + 1]:
            for done, w in zip(finished, weights):  # this net is ready, keep it as it is now
                done[net] = w.detach()[net]
    return finished


def all_examples(days, extra, setting):
    """Every possible example once: its 30 days of inputs, its answer, and when it may be used."""
    windows, answers, info = [], [], []
    for start_hour, table in [(0, days)] + [(hour, t) for _, hour, t in extra]:
        inputs = lstm_table(table, setting, start_hour).ffill()
        if "every_hours" in setting:
            inputs = clock_columns(inputs, start_hour)
        values = inputs.to_numpy(np.float32)
        usable = evaluate.usable_days(table) if start_hour == 0 else table.index[table["vol"].notna()]
        usable = usable[(usable >= table.index[LOOKBACK]) | (start_hour == 0)]
        places = table.index.get_indexer(usable)
        windows.append(np.stack([values[p - LOOKBACK:p] for p in places]))
        answers.append(np.log(table["vol"]).loc[usable].to_numpy(np.float32))
        info.append(pd.DataFrame({"day": usable, "start_hour": start_hour}))
    return np.concatenate(windows), np.concatenate(answers), pd.concat(info, ignore_index=True)


def walk_forward(days, extra, setting, seeds, first_month, last_month, epochs=None, device="mps"):
    """Like evaluate.walk_forward, but every month and seed at the same time."""
    epochs = epochs or setting["epochs"]
    extra = [e for e in extra if e[1] % setting.get("every_hours", 24) == 0]
    windows, answers, info = all_examples(days, extra, setting)
    midnight = info["start_hour"] == 0
    first_day = info.loc[midnight, "day"].iloc[0]
    log_vol = np.log(days["vol"])

    nets = [(month, seed) for month in pd.period_range(first_month, last_month, freq="M") for seed in seeds]
    centre, spread, train_rows, train_midnight = [], [], [], []
    for month, _ in nets:
        before = info["day"] < month.start_time
        # Examples that start later in the day end the next day, so they must start a day earlier.
        early = info["day"] <= month.start_time - pd.Timedelta(days=2)
        chosen = (midnight & before) | (~midnight & early & (info["day"] >= first_day))
        train_rows.append(torch.from_numpy(np.flatnonzero(chosen)))
        train_midnight.append(np.flatnonzero(midnight & before))
        last = info["day"].iloc[train_midnight[-1][-1]]
        table = lstm_table(days.loc[:last], setting)
        middle, width = table.mean(), table.std()
        if "every_hours" in setting:  # the clock is not scaled
            middle, width = [pd.concat([s, pd.Series([v, v])]) for s, v in ((middle, 0.0), (width, 1.0))]
        centre.append(middle.to_numpy(np.float32))
        spread.append(width.to_numpy(np.float32))
    # The answer is scaled with the training answers, exactly as in models.py.
    answer_scale = [(log_vol.loc[info["day"].iloc[r]].mean(), log_vol.loc[info["day"].iloc[r]].std())
                    for r in train_midnight]

    move = lambda values: torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)
    windows, answers, centre, spread = move(windows), move(answers), move(centre), move(spread)
    y_centre, y_spread = move([a for a, _ in answer_scale]), move([b for _, b in answer_scale])
    weights = train_nets(windows, answers, centre, spread, y_centre, y_spread, train_rows,
                         [seed for _, seed in nets], setting, epochs, device)

    results = []
    for net, (month, seed) in enumerate(nets):
        now = np.flatnonzero(midnight & (info["day"].dt.to_period("M") == month))
        rows = np.concatenate([train_midnight[net], now])
        with torch.no_grad():
            x = scale(windows[torch.from_numpy(rows).to(device)], centre[net], spread[net])
            raw = run_nets([w[net:net + 1] for w in weights], x[None])[0].cpu().numpy().astype(float)
        forecast = pd.Series(raw * answer_scale[net][1] + answer_scale[net][0], index=info["day"].iloc[rows])
        train, new = forecast.iloc[:-len(now)], forecast.iloc[-len(now):]
        shifted, variance = evaluate.correct_bias(log_vol.loc[train.index], train, new)
        results.append(pd.DataFrame({"model": "lstm", "setting": 0, "seed": seed,
                                     "actual_log_vol": log_vol.loc[new.index], "log_vol": shifted,
                                     "variance": variance}, index=new.index))
    results = pd.concat(results)
    results["qlike"] = evaluate.qlike(np.exp(2 * results["actual_log_vol"]), results["variance"])
    return results
