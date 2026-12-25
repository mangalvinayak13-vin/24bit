"""Draw the widescreen charts for the slides from saved runs. Trains nothing.

Run:  python scripts/charts.py     (saves into docs/charts/)
"""

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btcvol import data, evaluate, experiments, target

CHARTS_DIR = data.PROJECT_DIR / "docs" / "charts"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
# Each model keeps its colour in every chart. The simple rivals are grey.
HAR, LSTM, OTHER = "#257de0", "#f47230", "#b4b4b4"
MARKET = "#00b894"  # charts about Bitcoin itself, not about a model

plt.rcParams.update({
    "font.size": 15, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True,
})


def load_run(name):
    """Forecasts from the newest run of an experiment."""
    folder = sorted((data.PROJECT_DIR / "runs").glob(f"*_{name}"))[-1]
    return pd.read_csv(folder / "forecasts.csv", index_col="day", parse_dates=["day"])


def pick(run, model, setting):
    return run[(run["model"] == model) & (run["setting"] == setting)]


def new_chart(message, left=0.08):
    """A 16:9 chart titled 24bit, with the finding written under the title."""
    figure, axis = plt.subplots(figsize=(16, 9))
    figure.subplots_adjust(left=left, right=0.95, top=0.80, bottom=0.11)
    figure.text(0.04, 0.92, "24bit", fontsize=32, fontweight="bold")
    figure.text(0.04, 0.865, message, fontsize=19, color=SOFT)
    return figure, axis


def save(figure, name):
    figure.savefig(CHARTS_DIR / name, dpi=120)
    plt.close(figure)


def history_chart(days):
    figure, axis = new_chart("Bitcoin's daily volatility comes in calm and wild spells")
    vol = days["vol"] * 100
    axis.plot(vol.index, vol, color=MARKET, linewidth=1.2)
    peak = vol.idxmax()
    axis.annotate(f"{peak:%d %b %Y}: {vol.max():.0f}%", (peak, vol.max()),
                  xytext=(12, -6), textcoords="offset points")
    axis.set_ylabel("Realised volatility (% per day)")
    axis.set_ylim(0)
    axis.grid(axis="y", color=GRID)
    save(figure, "1_history.png")


def weekday_chart(days):
    figure, axis = new_chart("Weekends are calmer, and Saturday is the calmest day")
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    typical = (days["vol"] * 100).groupby(days.index.day_name()).median()[names]
    bars = axis.bar(names, typical, width=0.4, color=[OTHER] * 5 + [MARKET] * 2)
    axis.bar_label(bars, fmt="%.2f%%", padding=5, color=INK)
    axis.set_ylabel("Median volatility (% per day)")
    axis.grid(axis="y", color=GRID)
    save(figure, "2_weekdays.png")


def score_chart(rows, message, name):
    """rows: list of (label, forecasts, colour)."""
    figure, axis = new_chart(message, left=0.24)
    names = [row[0] for row in rows]
    values = [row[1]["qlike"].mean() for row in rows]
    bars = axis.barh(names, values, height=0.4, color=[row[2] for row in rows])
    axis.bar_label(bars, fmt="%.3f", padding=6, color=INK)
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xlabel("QLIKE error (lower is better)")
    axis.grid(axis="x", color=GRID)
    save(figure, name)


def forecast_chart(lstm):
    figure, axis = new_chart("2026: the LSTM follows the level but misses the sudden spikes")
    actual = np.exp(lstm.groupby(level="day")["actual_log_vol"].first()) * 100
    forecast = np.exp(lstm.groupby(level="day")["log_vol"].mean()) * 100
    axis.plot(actual.index, actual, color=OTHER, linewidth=2, label="What happened")
    axis.plot(forecast.index, forecast, color=LSTM, linewidth=2, label="LSTM forecast, made the day before")
    axis.set_ylabel("Volatility (% per day)")
    axis.set_ylim(0)
    axis.grid(axis="y", color=GRID)
    axis.legend(frameon=False, loc="upper center")
    save(figure, "5_forecast_2026.png")


def verdict_chart(pairs):
    """pairs: list of (label, har forecasts, lstm forecasts)."""
    figure, axis = new_chart("The LSTM was ahead both times, but luck is not ruled out", left=0.24)
    for position, (_, har, lstm) in enumerate(pairs):
        difference = lstm.groupby(level="day")["qlike"].mean() - har["qlike"]
        low, high = evaluate.difference_range(difference)
        axis.plot([low, high], [position, position], color=LSTM, linewidth=3, solid_capstyle="round")
        axis.plot(difference.mean(), position, "o", color=LSTM, markersize=14,
                  markeredgecolor="white", markeredgewidth=2)
        axis.annotate(f"{difference.mean():+.3f}  (95% range {low:+.3f} to {high:+.3f})",
                      (difference.mean(), position), xytext=(0, 18),
                      textcoords="offset points", ha="center")
    axis.axvline(0, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.text(0.0008, -0.62, "0 = no difference", color=SOFT)
    axis.set_yticks(range(len(pairs)), [pair[0] for pair in pairs])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_ylim(len(pairs) - 0.4, -0.75)
    axis.set_xlabel("LSTM error minus HAR error (QLIKE, below zero means the LSTM is better)")
    axis.grid(axis="x", color=GRID)
    save(figure, "6_verdict.png")


# ---------- round 2 ----------

def steps_chart(steps):
    """How each kept idea lowered the error. steps: list of (label, QLIKE)."""
    figure, axis = new_chart("Round 2: idea by idea, HAR's error fell from 0.290 to 0.227", left=0.30)
    names, values = zip(*steps)
    bars = axis.barh(names, values, height=0.5, color=[OTHER] + [HAR] * (len(steps) - 1))
    axis.bar_label(bars, fmt="%.3f", padding=6, color=INK)
    axis.invert_yaxis()
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xlabel("QLIKE error on 2022-2025 (lower is better)")
    axis.grid(axis="x", color=GRID)
    save(figure, "8_round_2_steps.png")


def honest_chart(forecasts, days):
    """Do things said to happen 30% of the time really happen 30% of the time?"""
    figure, axis = new_chart("The model's chance of a WILD day is close to what really happens")
    wild_from = pd.Series([cut[1] for cut in evaluate.past_cutoffs(days, forecasts.index)], index=forecasts.index)
    result = evaluate.ranges_and_chances(forecasts, wild_from)
    happened = np.exp(forecasts["actual_log_vol"].loc[result.index]) > wild_from.loc[result.index]
    group = pd.cut(result["wild_chance"], [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1], include_lowest=True)
    table = pd.DataFrame({"said": result["wild_chance"], "happened": happened}).groupby(group, observed=True)
    said, real, count = table["said"].mean() * 100, table["happened"].mean() * 100, table.size()
    axis.plot([0, 100], [0, 100], color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.text(89, 84, "perfectly honest", color=SOFT)
    axis.plot(said, real, "o-", color=HAR, linewidth=2, markersize=12, markeredgecolor="white", markeredgewidth=2)
    for x, y, n in list(zip(said, real, count))[2:]:  # the first two would sit on top of each other
        axis.annotate(f"{n} days", (x, y), textcoords="offset points", color=INK,
                      xytext=(-75, 8) if y > x and x > 50 else (12, -20))
    axis.set(xlim=(0, 100), ylim=(0, 100), xlabel="Chance of a WILD day the model gave (%)",
             ylabel="How often it was WILD (%)")
    axis.grid(color=GRID)
    save(figure, "9_honest_chances.png")


def round_2_charts(days, base, har_old, lstm_old):
    settings, ideas, info = [experiments.load_run(n) for n in ("har_settings", "har_ideas", "har_information")]
    frozen = experiments.load_run("frozen_12h")
    score = lambda run, number: run.loc[run["setting"] == number, "qlike"].mean()
    steps_chart([
        ("Round 1 HAR", har_old["qlike"].mean()),
        ("Only the last 3 years", score(ideas, 0)),
        ("+ Saturday and Sunday apart", score(ideas, 1)),
        ("+ last hours of the day", score(ideas, 6)),
        ("+ less trust in odd days (HARQ)", score(ideas, 7)),
        ("+ aggressive buying", score(ideas, 9)),
        ("+ DVOL, the options market", score(info, 1)),
        ("+ open interest", score(info, 3)),
        ("+ example every 12 h, 3 parts out", frozen["qlike"].mean()),
    ])
    honest_chart(frozen, days)
    score_chart([
        ("Last value", pick(base, "last_value", 0), OTHER),
        ("DVOL + weekend switches", experiments.load_run("rival_dvol"), OTHER),
        ("Round 1: HAR + 4 features", har_old, OTHER),
        ("Round 1: LSTM + 2 features", lstm_old, LSTM),
        ("Round 2: HAR + 6 inputs", frozen, HAR),
    ], "Round 2 on 2022-2025: a better-informed simple model beats the neural net", "7_scores_round_2.png")


def main():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    days = target.daily_table(data.load_candles(include_locked=True))
    base, f3, f4, final = [load_run(name) for name in
                           ("baselines", "feature_3_negative_return", "feature_4_volume", "final")]
    har_old, lstm_old = pick(f4, "har", 0), pick(f3, "lstm", 1)
    har_new, lstm_new = pick(final, "har", 0), pick(final, "lstm", 0)

    history_chart(days)
    weekday_chart(days)
    score_chart([
        ("Last value", pick(base, "last_value", 0), OTHER),
        ("GARCH(1,1)", pick(base, "garch", 5), OTHER),
        ("EWMA", pick(base, "ewma", 2), OTHER),
        ("HAR, volatility only", pick(base, "har", 5), HAR),
        ("HAR + 4 features", har_old, HAR),
        ("LSTM + 2 features", lstm_old, LSTM),
    ], "2022-2025, the years used to make every choice", "3_scores_2022_2025.png")
    score_chart([
        ("Last value", pick(final, "last_value", 0), OTHER),
        ("GARCH(1,1)", pick(final, "garch", 0), OTHER),
        ("EWMA", pick(final, "ewma", 0), OTHER),
        ("HAR, volatility only", pick(final, "har", 1), HAR),
        ("HAR + 4 features", har_new, HAR),
        ("LSTM + 2 features", lstm_new, LSTM),
    ], "2026, locked away until every choice was made", "4_scores_2026.png")
    forecast_chart(lstm_new)
    verdict_chart([("2022-2025", har_old, lstm_old), ("2026 (locked)", har_new, lstm_new)])
    round_2_charts(days, base, har_old, lstm_old)
    print(f"Saved {len(list(CHARTS_DIR.glob('*.png')))} charts in docs/charts/")


if __name__ == "__main__":
    main()
