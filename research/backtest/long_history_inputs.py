"""Freeze the dated price-only study. Run as a module with EVIDENCE and RUN directories."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .direction_study import FIXTURES

IDENTITY = ["panel", "ticker", "h", "date", "settle", "snapshot", "prefix", "version", "y"]
HORIZONS = [1, 2, 3, 5, 7, 10, 14, 20, 30]


def available(close, first_known, clock):
    """The historical download timestamp is not evidence of availability at the old close."""
    return first_known is not None and pd.Timestamp(close) <= pd.Timestamp(
        first_known
    ) <= pd.Timestamp(clock)


def eligible_prefix(series, t, clock):
    """Only point-in-time quotes (including prior corrections) can support a live-equivalent claim."""
    known = series["firstKnown"]
    times = series["closeTimes"]
    return (
        known is not None
        and 0 <= t < len(times)
        and len(known) > t
        and all(available(times[i], known[i], clock) for i in range(t + 1))
    )


def verify_series(ticker, series, frozen, sessions):
    meta = series["provenance"]
    prices = np.asarray(series["closes"])
    crypto = ticker.endswith("-USD")
    if (
        meta["symbol"] != ticker
        or meta["currency"] != "USD"
        or meta["exchangeTimezoneName"] != ("UTC" if crypto else "America/New_York")
        or meta["exchangeName"] not in ({"CCC"} if crypto else {"PCX", "NGM", "NMS", "NYQ"})
        or series["dates"] != sessions
        or frozen["dates"] != sessions
        or not sessions
        or sessions != sorted(set(sessions))
        or len(prices) != len(sessions)
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
        or not np.array_equal(np.floor(prices * 100 + 0.5) / 100, frozen["closes"])
    ):
        raise ValueError(f"{ticker} calendar, basis or price mismatch")
    if pd.Timestamp(sessions[-1], tz="UTC") + pd.Timedelta(days=1) > pd.Timestamp(
        meta["retrieved"]
    ):
        raise ValueError("Incomplete last candle")


def prefix_keys(ticker, dates, prices):
    """Hash every known close, including starts whose forward return is still pending."""
    state = sha256(ticker.encode())
    result = []
    for day, close in zip(dates, prices, strict=True):
        state.update((day + ":" + float(close).hex() + "\n").encode())
        result.append(state.hexdigest())
    return result


def validate_pair(expected, actual):
    key = IDENTITY[:5]
    if (
        expected.duplicated(key).any()
        or actual.duplicated(key).any()
        or not expected[IDENTITY]
        .reset_index(drop=True)
        .equals(actual[IDENTITY].reset_index(drop=True))
    ):
        raise ValueError("Unpaired forecast, duplicate or changed input")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(evidence, root):
    import exchange_calendars as cal

    dest = root / "inputs"
    dest.mkdir(exist_ok=True)
    for entry in (evidence / "SHA256SUMS").read_text().splitlines():
        checksum, name = entry.split("  ", 1)
        if digest(evidence / name) != checksum:
            raise ValueError(name)
    original = read(evidence / "inputs.json")
    for path, checksum in original["repo_files"].items():
        if digest(Path(path)) != checksum:
            raise ValueError(path)
    calendar = cal.get_calendar("XNYS", start="1999-01-01", end="2025-12-31").schedule
    raw = read(evidence / "precision.json")
    frozen = {
        "main": read(evidence / "training-and-overlap.json"),
        "sector": read(evidence / "sectors.json"),
        "crypto": read(FIXTURES / "crypto-prices-2025-2026.json"),
    }
    exact = {name: read(root / (name + ".json")) for name in frozen}
    manifest = dict(
        reference=original["revision"],
        seed=42,
        bun=subprocess.check_output(["bun", "--version"], text=True).strip(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        calendar=cal.__version__,
        vintage="retrospective",
        adjustment="split-adjusted close, no dividends",
        evidence=digest(evidence / "SHA256SUMS"),
        sources={},
        inputs={},
    )
    for name, pack in exact.items():
        ref = frozen[name]
        if (
            set(pack["tickers"]) != set(ref["tickers"])
            or "source precision" not in pack["source"]
            or (pack["startDate"], pack["endDate"]) != (ref["startDate"], ref["endDate"])
        ):
            raise ValueError("Wrong universe, price basis or time span")
        manifest["sources"][name] = digest(root / (name + ".json"))
        for ticker, series in pack["tickers"].items():
            if ticker.endswith("-USD"):
                start = max(
                    pack["startDate"], "2014-09-17" if ticker == "BTC-USD" else "2017-11-09"
                )
                days = pd.date_range(start, pack["endDate"]).strftime("%Y-%m-%d").tolist()
            else:
                days = (
                    calendar.loc[pack["startDate"] : pack["endDate"]]
                    .index.strftime("%Y-%m-%d")
                    .tolist()
                )
            verify_series(ticker, series, ref["tickers"][ticker], days)
            if name == "main" and series["closes"] != raw[ticker]:
                raise ValueError("Changed source vintage")
    for panel, group, year, end in [
        ("history", "main", 2021, 2025),
        ("earlier", "main", 2016, 2020),
        ("sector", "sector", 2000, 2015),
        ("stress", "main", 2026, 2026),
        ("anchors", "main", 2026, 2026),
    ]:
        late = year == 2026
        tickers = exact["crypto" if late else group]["tickers"]
        for ticker in tickers:
            if not late and ticker == "ETH-USD":
                continue
            series = exact[group]["tickers"][ticker]
            days = series["dates"]
            n = int(np.searchsorted(days, f"{end + 1}-01-01"))
            days = days[:n]
            source = series["closes"][:n]
            fixture = frozen[group]["tickers"][ticker]["closes"][:n]
            mixed = source if group == "main" else fixture
            meta = [series["provenance"]]
            if late:
                tail = exact["crypto"]["tickers"][ticker]
                seam = tail["dates"].index("2026-01-01")
                if days[-seam:] != tail["dates"][:seam] or source[-seam:] != tail["closes"][:seam]:
                    raise ValueError("Changed crypto overlap")
                if ticker == "ETH-USD":
                    fixture = source.copy()
                days = days + tail["dates"][seam:]
                source = source + tail["closes"][seam:]
                tail_prices = frozen["crypto"]["tickers"][ticker]["closes"][seam:]
                fixture = fixture + tail_prices
                mixed = mixed + tail_prices
                meta.append(tail["provenance"])
            width = (
                252
                if ticker == "BTC-USD"
                else 120
                if ticker == "ETH-USD"
                else 174
                if ticker in {"GLD", "IAU"}
                else 83
            )
            offset = int(np.searchsorted(days, f"{year}-01-01"))
            e_start = (2024 if ticker == "ETH-USD" else 2021) if late else year
            times = (
                [(pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)).isoformat() for day in days]
                if ticker.endswith("-USD")
                else calendar.loc[days, "close"].map(lambda t: t.isoformat()).tolist()
            )
            for version, closes in [("fixture", fixture), ("source", source)]:
                data = dict(
                    panel=panel,
                    ticker=ticker,
                    version=version,
                    dates=days,
                    closes=closes,
                    closeTimes=times,
                    firstKnown=None,
                    provenance=meta,
                    seed=42,
                    start=offset if late else offset + width,
                    width=width,
                    freeze=offset,
                    expanding=int(np.searchsorted(days, f"{e_start}-01-01")),
                    horizons=[1, 2, 3, 7, 14] if late else HORIZONS,
                    prefix=prefix_keys(ticker, days, closes),
                )
                if version == "fixture":
                    data.update(mixed=mixed, mixedPrefix=prefix_keys(ticker, days, mixed))
                name = f"{version}.{panel}.{ticker}"
                path = dest / (name + ".json")
                path.write_text(json.dumps(data, separators=(",", ":")))
                manifest["inputs"][name] = digest(path)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Frozen input series", len(manifest["inputs"]))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
