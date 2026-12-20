"""Fetch only on explicit request. Historical release times are unknown."""

import json
import sys
from bisect import bisect_left
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .decline_study import PANELS, read_panel, save_json, weights
from .long_history_inputs import digest, read

PAIRS = {
    "gold": ("UUP", "TIP"),
    "crypto": ("UUP", "QQQ"),
    "stock": ("IEF", "HYG"),
    "index": ("IEF", "HYG"),
    "sector": ("IEF", "HYG"),
}
SYMBOLS = sorted(set().union(*PAIRS.values()))


def schedule():
    import exchange_calendars as cal

    if cal.__version__ != "4.13.4":
        raise ValueError("Use exchange-calendars 4.13.4")
    return cal.get_calendar("XNYS", start="1998-01-01", end="2026-12-31").schedule.close


def previous_session(sessions, day):
    i = bisect_left(sessions, day)
    if i == 0 or (day - sessions[i - 1]).days > 4:
        return None
    return sessions[i - 1]


def mature(close, first_known, cutoff, retrospective=False):
    if first_known is None:
        return (close < cutoff) & retrospective
    return (close <= first_known) & (first_known < cutoff)


def standard_shock(returns):
    x = np.asarray(returns, dtype=float)
    if x.shape != (61,) or not np.isfinite(x).all():
        return None
    sd = x[:-1].std()
    if sd <= 1e-12:
        return None
    return float(np.clip((x[-1] - x[:-1].mean()) / sd, -3, 3))


def session_dates(stamps):
    return (
        pd.to_datetime(stamps, unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )


def parse_bars(payload, symbol):
    chart = json.loads(payload)["chart"]
    if chart.get("error") or len(chart["result"]) != 1:
        raise ValueError("Invalid response")
    data = chart["result"][0]
    meta = data["meta"]
    if meta["exchangeName"] not in {"PCX", "NGM"} or meta["instrumentType"] != "ETF":
        raise ValueError("Unexpected listing")
    if (meta["symbol"], meta["currency"], meta["exchangeTimezoneName"]) != (
        symbol,
        "USD",
        "America/New_York",
    ):
        raise ValueError("Wrong instrument, basis or timezone")
    dates = session_dates(data["timestamp"])
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered bars")
    q = data["indicators"]["quote"][0]
    f = pd.DataFrame({"open": q["open"], "close": q["close"]}, index=dates, dtype=float)
    events = data.get("events", {})
    for event, name in [("splits", "split"), ("dividends", "distribution")]:
        stamps = [v["date"] for v in events.get(event, {}).values()]
        f[name] = dates.isin(session_dates(stamps))
    return f


def verify_raw(path, receipt):
    if digest(path) != receipt["sha256"]:
        raise ValueError(f"Raw data changed: {path.name}")


def acquire(folder, symbol):
    from curl_cffi import requests

    start = int(pd.Timestamp("1998-01-01", tz="UTC").timestamp())
    stop = int(pd.Timestamp("2026-11-26", tz="UTC").timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}&period2={stop}&interval=1d&events=div%2Csplits"
    path = folder / (symbol + ".json")
    receipt = folder / (symbol + ".receipt.json")
    if not receipt.exists():
        response = requests.get(url, timeout=40, impersonate="chrome")
        response.raise_for_status()
        parse_bars(response.content, symbol)
        path.write_bytes(response.content)
        save_json(
            receipt,
            dict(
                symbol=symbol,
                url=url,
                sha256=digest(path),
                retrieved=datetime.now(UTC).isoformat(),
                available=None,
                basis="same-session unadjusted quote open and close",
            ),
        )
    if read(receipt)["url"] != url:
        raise ValueError("Changed request")
    verify_raw(path, read(receipt))


def normalized(folder, clock):
    frames = []
    receipts = {}
    for symbol in SYMBOLS:
        path = folder / (symbol + ".json")
        info = read(folder / (symbol + ".receipt.json"))
        verify_raw(path, info)
        receipts[symbol] = info
        raw = parse_bars(path.read_bytes(), symbol)
        if not raw.index.isin(clock.index).all():
            raise ValueError(f"Unexpected session for {symbol}")
        f = raw.reindex(clock.index)
        f["symbol"] = symbol
        f["scheduled_close"] = clock
        f["available"] = info["available"]
        f["retrieved"] = info["retrieved"]
        f["sha256"] = info["sha256"]
        ok = np.isfinite(f.open) & np.isfinite(f.close) & (f.open > 0) & (f.close > 0)
        f["reason"] = np.select(
            [f.index < raw.index.min(), ~ok, f.split.eq(True)],
            ["before_listing", "missing_or_invalid", "split"],
            default="ok",
        )
        # Same-session open and close share the distribution basis. Exclude split dates.
        f["r"] = np.log(f.close.where(ok) / f.open.where(ok)).where(f.reason == "ok")
        frames.append(f)
    return pd.concat(frames).rename_axis("session").reset_index(), receipts


def align_pair(days, clock, legs):
    # Reindex before rolling so a missing expected session invalidates all affected histories.
    returns = legs.reindex(clock.index)

    def numeric_shock(window):
        shock = standard_shock(window)
        return np.nan if shock is None else shock

    z = returns.rolling(61).apply(numeric_shock, raw=True)
    signal = (z.iloc[:, 0] - z.iloc[:, 1]) / 2
    source = pd.DatetimeIndex([previous_session(clock.index, day) for day in days])
    return pd.DataFrame(
        dict(
            source=source,
            source_close=clock.reindex(source).array,
            x=signal.reindex(source).to_numpy(),
            stale=signal.shift(20).reindex(source).to_numpy(),
        ),
        index=days,
    )


def attach(d, signals):
    before = len(d)
    f = d.merge(signals, how="left", on=["family", "date"], sort=False, validate="many_to_one")
    if len(f) != before or f.reason.isna().any():
        raise ValueError("Unpaired signal")
    f["age_hours"] = (f.clock - f.source_close).dt.total_seconds() / 3600
    if (f.age_hours.le(0) & f.x.notna()).any():
        raise ValueError("Future signal")
    f["first_use"] = ~f.duplicated(["ticker", "h", "source"]) & f.x.notna()
    return f


def check_coverage(d):
    rows = []
    for year, end in [(2018, 2020), (2021, 2025)]:
        era = d[d.year.between(year, end)].copy()
        era["w"] = weights(era)
        for family, g in era.groupby("family"):
            for lane, mask in [("internal", g.active), ("shown", g.active & g.shown)]:
                if not mask.any():
                    continue
                rate = np.average(g.x.notna()[mask], weights=g.w[mask])
                rows.append(dict(start=year, family=family, lane=lane, availability=rate))
    return pd.DataFrame(rows)


def prepare(run, fetch):
    folder = run / "raw"
    frozen = run / "inputs.json"
    protocol = digest(run / "protocol.json")
    if fetch and not frozen.exists():
        folder.mkdir(exist_ok=True)
        for symbol in SYMBOLS:
            acquire(folder, symbol)
    clock = schedule()
    bars, receipts = normalized(folder, clock)
    if frozen.exists():
        info = read(frozen)
        if info["raw"] != receipts or info["protocol"] != protocol:
            raise ValueError("Different input manifest")
        for name, sha in info["outputs"].items():
            if digest(run / name) != sha:
                raise ValueError("Modified study inputs")
        if not info["eligible"]:
            raise ValueError("Insufficient feature coverage")
        return
    if not fetch:
        raise ValueError("No frozen inputs")
    bars.to_csv(run / "bars.csv.gz", index=False)
    daily = bars.pivot(index="session", columns="symbol", values="r")
    days = pd.date_range(clock.index.min(), clock.index.max())
    parts = []
    for family, pair in PAIRS.items():
        aligned = align_pair(days, clock, daily[list(pair)])
        source = aligned.source
        aligned["family"] = family
        aligned["date"] = days.strftime("%Y-%m-%d")
        aligned["reason"] = np.select(
            [source.isna(), source < daily[list(pair)].dropna().index.min(), aligned.x.isna()],
            ["stale", "before_pair", "incomplete_or_constant_history"],
            default="ok",
        )
        parts.append(aligned)
    signals = pd.concat(parts, ignore_index=True)
    signals.to_csv(run / "signals.csv.gz", index=False)
    summary = []
    coverage = []
    for panel in PANELS:
        f = attach(read_panel(run, panel), signals)
        if panel in ("earlier", "history"):
            summary.append(check_coverage(f))
        keys = ["panel", "ticker", "h", "year", "shown", "active", "reason"]
        coverage.append(
            f.groupby(keys)
            .agg(
                rows=("date", "size"),
                supported=("x", "count"),
                sessions=("source", "nunique"),
                mean_age=("age_hours", "mean"),
                max_age=("age_hours", "max"),
            )
            .reset_index()
        )
        if panel == "history":
            b = f.loc[f.ticker == "BTC-USD"].drop_duplicates("date")
            if (len(b), b.source.nunique(), b.age_hours.min(), b.age_hours.max()) != (
                1573,
                1081,
                27,
                103,
            ):
                raise ValueError("BTC calendar mismatch")
    pd.concat(coverage).to_csv(run / "coverage.csv", index=False)
    rates = pd.concat(summary)
    rates.to_csv(run / "availability.csv", index=False)
    print(rates.to_string(index=False))
    files = ["bars.csv.gz", "signals.csv.gz", "coverage.csv", "availability.csv"]
    ok = bool(rates.availability.ge(0.95).all())
    save_json(
        frozen,
        dict(
            protocol=protocol,
            raw=receipts,
            outputs={n: digest(run / n) for n in files},
            eligible=ok,
            point_in_time=False,
            calendar="4.13.4",
        ),
    )
    if not ok:
        raise ValueError("Insufficient feature coverage")


if __name__ == "__main__":
    dest, mode = sys.argv[1:]
    if mode not in ("--fetch", "--verify"):
        raise ValueError("Choose --fetch or --verify")
    prepare(Path(dest), mode == "--fetch")
