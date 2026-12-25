"""Information from outside the Bitcoin price: options, futures, US markets and US news dates.

Every function returns daily values where the row for day s holds only what was already
published when day s ended at 00:00 UTC. All sources are free and need no account.
"""

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from btcvol import options
from btcvol.data import COIN, DATA_DIR, PROJECT_DIR, fetch

RAW_DIR = DATA_DIR / "raw_other"
DAILY_FILE = DATA_DIR / "other_daily.csv"
DVOL_FILE = DATA_DIR / "dvol_hourly.csv"
ETH_DVOL_FILE = DATA_DIR / "dvol_hourly_ETHUSDT.csv"
ETH_INTEREST_FILE = DATA_DIR / "open_interest_ETHUSDT.csv"
EVENTS_FILE = DATA_DIR / "us_events.csv"
RATE_DATES_FILE = PROJECT_DIR / "configs" / "us_rate_dates.txt"
FUTURES_URL = "https://data.binance.vision/data/futures/um"


def fetch_once(url, name):
    """Download a file into data/raw_other, or read it from there if we already have it."""
    path = RAW_DIR / name
    if not path.exists():
        content = fetch(url)
        if content is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.rename(path)
    return path.read_bytes()


def time_stamp():
    """Goes into the name of files that change, so that an old copy is never used by mistake."""
    return f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d-%H%M}"


# ---------- options and futures ----------

def dvol(first_day, last_day, currency="BTC"):
    """Deribit's DVOL: the yearly volatility that option prices imply for the next 30 days.

    Returns hourly values, each dated at the moment it became known.
    """
    parts = []
    for month in pd.period_range(first_day, last_day, freq="M"):
        # 1000 hourly candles fit in one reply, so a month (744 hours) is safe.
        start = int(month.start_time.timestamp() * 1000)
        end = int(month.end_time.timestamp() * 1000)
        url = ("https://www.deribit.com/api/v2/public/get_volatility_index_data?"
               f"currency={currency}&start_timestamp={start}&end_timestamp={end}&resolution=3600")
        # The current month is not complete, so its file is named by the minute it was fetched.
        name = f"dvol-{month}" if currency == "BTC" else f"dvol-{currency}-{month}"
        name += ".json" if month.end_time < last_day else f"-{time_stamp()}.json"
        rows = json.loads(fetch_once(url, name))["result"]["data"]
        parts.append(pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"]))
    table = pd.concat(parts)
    # The time is when the hour starts. Its closing value is known one hour later.
    table.index = pd.to_datetime(table["time"], unit="ms") + pd.Timedelta(hours=1)
    return table["close"].rename_axis("known_at")


def funding_rate(first_day, last_day):
    """The average of the day's funding payments (about 3): positive when buyers pay sellers."""
    parts = []
    for month in pd.period_range(first_day, last_day, freq="M"):
        name = f"BTCUSDT-fundingRate-{month}.zip"
        content = fetch_once(f"{FUTURES_URL}/monthly/fundingRate/BTCUSDT/{name}", name)
        if content is not None:
            parts.append(pd.read_csv(io.BytesIO(content), compression="zip"))
    table = pd.concat(parts)
    table.index = pd.to_datetime(table["calc_time"], unit="ms")
    return table["last_funding_rate"].groupby(table.index.normalize()).mean()


def open_interest(first_day, last_day, coin=COIN):
    """Coins held in open futures contracts, at the last reading of each day.

    Binance publishes a day's file about 7 hours after the day ends, too late for a forecast made
    at midnight. So each reading is dated one day later than it was taken.
    """
    def one_day(day):
        name = f"{coin}-metrics-{day:%Y-%m-%d}.zip"
        content = fetch_once(f"{FUTURES_URL}/daily/metrics/{coin}/{name}", f"metrics/{name}")
        if content is None:
            return None
        table = pd.read_csv(io.BytesIO(content), compression="zip")
        table = table.sort_values("create_time")  # many of the files are not in time order
        times = pd.to_datetime(table["create_time"])
        table = table[times.dt.normalize() == day]  # some files end with the next midnight
        return table["sum_open_interest"].iloc[-1] if len(table) else None

    days = pd.date_range(first_day, last_day, freq="D")
    with ThreadPoolExecutor(16) as pool:
        values = pd.Series(list(pool.map(one_day, days)), index=days, dtype=float)
    return values.where(values > 0).shift(1)  # a zero is a broken reading


# ---------- US markets ----------

def vix():
    """The VIX: like DVOL, but for US shares. It closes at 21:15 UTC at the latest."""
    content = fetch_once("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
                         f"vix-{time_stamp()}.csv")
    table = pd.read_csv(io.BytesIO(content))
    return pd.Series(table["CLOSE"].to_numpy(), index=pd.to_datetime(table["DATE"]))


def dollar():
    """Strength of the US dollar (the Federal Reserve's broad index).

    The Fed publishes a whole week at once, on the Monday after it (Tuesday if Monday is a
    holiday). We date each value on the Tuesday after its week, so it is never used too early.
    """
    content = fetch_once("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTWEXBGS&cosd=2017-01-01",
                         f"dollar-{time_stamp()}.csv")
    table = pd.read_csv(io.BytesIO(content), index_col=0, parse_dates=True).iloc[:, 0].dropna()
    published = table.index + pd.to_timedelta(8 - table.index.day_of_week, unit="D")
    return table.groupby(published).last()  # the newest value of each published week


# ---------- US news dates ----------

def inflation_dates():
    """Days on which US inflation (CPI) was published, from the St. Louis Fed's archive."""
    page = fetch_once("https://alfred.stlouisfed.org/series/downloaddata?seid=CPIAUCSL",
                      f"cpi-dates-{time_stamp()}.html").decode()
    days = pd.Series(sorted(set(pd.to_datetime(re.findall(r'value="(20\d\d-\d\d-\d\d)"', page)))))
    # The archive also lists small corrections a few days before a release. Keep the release.
    return days[~(days.diff().shift(-1) < pd.Timedelta(days=12))].tolist()


def interest_rate_dates():
    """Days of planned US interest-rate decisions. The list is kept in configs/."""
    lines = RATE_DATES_FILE.read_text().splitlines()
    return [pd.Timestamp(line) for line in lines if not line.startswith("#")]


# ---------- save and load ----------

def download_other(last_day):
    """Fetch every source and save two small tables. Returns when each source starts.

    last_day should be today: yesterday's open interest is published during today, and is
    therefore dated today.
    """
    last_day = pd.Timestamp(last_day)
    hourly = dvol("2021-03-25", last_day)
    hourly.to_csv(DVOL_FILE)
    table = pd.DataFrame({
        "funding": funding_rate("2020-01", last_day),
        "open_interest": open_interest("2020-09-01", last_day),
        "vix": vix(),
        "dollar": dollar(),
    }).loc["2017-01-01":last_day]
    table.index.name = "day"
    table.to_csv(DAILY_FILE)
    events = [(day, "inflation") for day in inflation_dates()]
    events += [(day, "interest_rate") for day in interest_rate_dates()]
    pd.DataFrame(events, columns=["day", "event"]).to_csv(EVENTS_FILE, index=False)
    return table.apply(lambda column: f"{column.first_valid_index():%Y-%m-%d}, {column.count()} values")


def download_eth(last_day):
    """Ethereum's own DVOL and open interest. Both are free from the dates below."""
    last_day = pd.Timestamp(last_day)
    dvol("2021-03-25", last_day, "ETH").to_csv(ETH_DVOL_FILE)
    interest = open_interest("2021-12-01", last_day, "ETHUSDT")
    interest.rename("open_interest").rename_axis("day").to_csv(ETH_INTEREST_FILE)
    return interest


def add_other(days, start_hour=0, coin=COIN):
    """Add the outside information to a daily table.

    DVOL and open interest are Bitcoin's, or Ethereum's own if coin is ETHUSDT.

    On a day without a new value the last published one is repeated, for at most 10 days.
    Nothing is filled in before a source begins. If days start at 06:00, the daily sources are
    still those known at the midnight before, which is safe. DVOL is known by the hour.
    """
    calendar = pd.date_range("2017-01-01", days.index[-1], freq="D")
    table = pd.read_csv(DAILY_FILE, index_col="day", parse_dates=["day"]).reindex(calendar)
    if coin == "ETHUSDT":
        interest = pd.read_csv(ETH_INTEREST_FILE, index_col="day", parse_dates=["day"])
        table["open_interest"] = interest["open_interest"].reindex(calendar)
    day_ends = calendar + pd.Timedelta(days=1, hours=start_hour)
    # The newest value known when the day ends, if it is less than a day old.
    files = {"dvol": ETH_DVOL_FILE if coin == "ETHUSDT" else DVOL_FILE, "eth_dvol": ETH_DVOL_FILE}
    for name, path in files.items():
        if path.exists():
            hourly = pd.read_csv(path, index_col="known_at", parse_dates=["known_at"])["close"]
            table[name] = hourly.reindex(day_ends, method="ffill", tolerance=pd.Timedelta(hours=23)).to_numpy()
    days = days.join(table.ffill(limit=10))
    # The option clues are measured at the end of a UTC day, for Bitcoin only.
    if coin == COIN and start_hour == 0 and options.DAILY_FILE.exists():
        days = days.join(pd.read_csv(options.DAILY_FILE, index_col="day", parse_dates=["day"]))
    return days


def load_events():
    """{'inflation': dates, 'interest_rate': dates}"""
    table = pd.read_csv(EVENTS_FILE, parse_dates=["day"])
    return {name: pd.DatetimeIndex(group["day"]) for name, group in table.groupby("event")}
