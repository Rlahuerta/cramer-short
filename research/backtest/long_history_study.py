"""Long-history development replay. Arguments: EVIDENCE RUN [archive|reference|marginal]."""

import gzip
import json
import sys
from collections import deque
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .direction_study import features
from .long_history import controls, score
from .long_history_inputs import digest, eligible_prefix, prefix_keys, read, validate_pair

RIVALS = ["p", "coin", "B", "L", "E", "F1", "F3", "F5", "A", "A10", "roll", "q"]


def anniversary(day, years):
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def verify_queues(dates, prices, t, h, frame):
    """Independent settlement-time oracle. Expire starts, never endpoints."""
    days = list(map(date.fromisoformat, dates))
    queues = [deque() for _ in range(4)]
    counts = [0] * 4
    j, wins, result = h, 0, []
    for end in t:
        while j <= end:
            hit = int(prices[j] > prices[j - h])
            wins += hit
            for i, queue in enumerate(queues):
                queue.append((days[j - h], hit))
                counts[i] += hit
            j += 1
        windows = []
        for i, years in enumerate((1, 3, 5, 10)):
            cut = anniversary(days[end], years)
            while queues[i][0][0] < cut:
                counts[i] -= queues[i].popleft()[1]
            windows.append(counts[i] / len(queues[i]))
        full = wins / (end - h + 1)
        base = windows[0] + windows[1] + windows[2]
        result.append([full, *windows, (base + full) / 4, (base + windows[3]) / 4])
    if not np.array_equal(frame[["L", "F1", "F3", "F5", "F10", "A", "A10"]], result):
        raise ValueError("Rate or row mismatch")


def attach_controls(data, ref, version, audit=False):
    """Map the panel-relative schedule to absolute close dates, never reuse fixture t."""
    expected = {
        "ticker": data["ticker"],
        "panel": data["panel"],
        "version": "fixture" if version == "mixed" else version,
    }
    if any(key in ref and not ref[key].eq(value).all() for key, value in expected.items()):
        raise ValueError("Wrong panel or data version")
    dates = np.array(data["dates"])
    prices = np.array(data["closes"])
    history = np.array(data["mixed"]) if version == "mixed" else prices
    ticker = data["ticker"]
    frames = []
    offset = 0
    prefix = np.array(data["prefix"])
    for h in data["horizons"]:
        t = np.arange(data["start"], len(dates) - h)
        g = ref.iloc[offset : offset + len(t)].reset_index(drop=True)
        offset += len(t)
        if (
            not g.h.eq(h).all()
            or not np.array_equal(dates[t], g.date)
            or not np.array_equal(dates[t + h], g.settle)
            or not np.array_equal(prefix[t], g.prefix)
            or not np.array_equal(prices[t + h] > prices[t], g.y)
        ):
            raise ValueError("Unmatched price, date or horizon")
        rates = controls(dates, history, t, h, data["expanding"], data["freeze"])
        if audit:
            verify_queues(data["dates"], history, t, h, rates)
        if version == "mixed":
            g = g.assign(prefix=np.array(data["mixedPrefix"])[t])
        decay = 0.98 if ticker == "BTC-USD" and h in (7, 14) else 1.0
        short = features(prices, t, h, data["width"], decay)
        frame = pd.concat([g, rates, short[["roll", "q"]]], axis=1)
        frame["point_in_time"] = (
            False
            if data.get("firstKnown") is None
            else [eligible_prefix(data, i, data["closeTimes"][i]) for i in t]
        )
        frame["offset"] = (t - data["start"]) % h
        frame["ten_years"] = dates[t] >= str(
            date.fromisoformat(dates[0]).replace(year=int(dates[0][:4]) + 10)
        )
        frames.append(frame)
    if offset != len(ref):
        raise ValueError("Extra forecast")
    output = pd.concat(frames, ignore_index=True)
    return output.assign(
        version=version,
        panel=data["panel"],
        ticker=ticker,
        coin=0.5,
        half=(output.p + output.L) / 2,
        year=output.date.str[:4].astype(int),
    )


def load_arm(root, name, arm):
    path = root / arm / (name + ".json.gz")
    with gzip.open(path) as f:
        data = pd.DataFrame(json.load(f))
    version, panel, ticker = name.split(".")
    if (
        not data.p.between(0, 1).all()
        or not data.floor.between(0, 1).all()
        or not data.published.equals(data.emitted.ne("abstain"))
        or not data.shown.equals(data.emitted.isin(["HOLD", "BUY", "SELL"]))
    ):
        raise ValueError(f"Invalid output for {name}")
    return data.assign(panel=panel, version=version, ticker=ticker)


def archive_frame(evidence, archive, data):
    panel, ticker = data["panel"], data["ticker"]
    if panel in ("earlier", "sector"):
        ref = pd.DataFrame(
            read(evidence / ("sectors" if panel == "sector" else panel) / (ticker + ".json"))
        )
    else:
        ref = archive.loc[(archive.panel == panel) & (archive.ticker == ticker)].reset_index(
            drop=True
        )
    t = np.searchsorted(data["dates"], ref.date.to_numpy())
    return ref.assign(
        prefix=np.array(data["prefix"])[t],
        panel=panel,
        version="fixture",
        published=ref.emitted.ne("abstain"),
        shown=ref.emitted.isin(["BUY", "SELL", "HOLD"]),
    )


def check_reference(old, new):
    validate_pair(old, new)
    for col in ("rec", "emitted", "published", "shown", "rerun", "break"):
        if not old[col].equals(new[col]):
            raise ValueError(f"Reference mismatch in {col}")
    if not np.allclose(old.p, new.p, rtol=0, atol=1e-12):
        raise ValueError("Reference probabilities changed")


def load_panel(evidence, root, manifest, archive, version, panel, arm):
    parts = []
    lane = "fixture" if version == "mixed" else version
    for name, checksum in manifest["inputs"].items():
        if not name.startswith(f"{lane}.{panel}."):
            continue
        path = root / "inputs" / (name + ".json")
        if digest(path) != checksum:
            raise ValueError(f"Inputs changed for {name}")
        data = read(path)
        if name != ".".join(data[k] for k in ("version", "panel", "ticker")):
            raise ValueError("Input file does not match manifest")
        if (
            data["prefix"] != prefix_keys(data["ticker"], data["dates"], data["closes"])
            or version == "mixed"
            and data["mixedPrefix"] != prefix_keys(data["ticker"], data["dates"], data["mixed"])
        ):
            raise ValueError("Bad long-history prefix")
        old = archive_frame(evidence, archive, data)
        if arm == "archive":
            ref = old
        else:
            ref = load_arm(root, name, "reference")
            if lane == "fixture":
                check_reference(old, ref)
            else:
                if not old[["date", "h", "settle"]].equals(ref[["date", "h", "settle"]]):
                    raise ValueError("Changed source schedule")
                ref["label_changed"] = old.y != ref.y
                ref["status_changed"] = old.published != ref.published
                ref["action_changed"] = old.rec != ref.rec
        parts.append(attach_controls(data, ref, version, audit=arm != "marginal"))
    df = pd.concat(parts, ignore_index=True)
    if (
        df.duplicated(["ticker", "h", "date"]).any()
        or len(df) != read(evidence / "inputs.json")["panels"][panel]
    ):
        raise ValueError("Incomplete panel")
    return df


def study(evidence, root, arm):
    manifest = read(root / "manifest.json")
    archive = pd.read_csv(evidence / "archive.csv.gz", float_precision="round_trip")
    summary = []
    for version in ["fixture", "mixed"] if arm == "archive" else ["source", "fixture", "mixed"]:
        for panel in ["earlier", "history", "sector", "stress", "anchors"]:
            df = load_panel(evidence, root, manifest, archive, version, panel, arm)
            for pop, mask in [("all", np.ones(len(df), bool)), ("public", df.published.to_numpy())]:
                results = score(df, mask, RIVALS + ["half"])
                if results and version == "mixed":
                    original = pd.read_csv(evidence / (panel + "-sensitivity.csv"))
                    rows = original[original["subset"] == pop]
                    for key, label in [
                        ("p", "p"),
                        ("L", "long"),
                        ("A", "window_avg"),
                        ("E", "exp"),
                    ]:
                        brier = rows.loc[rows.method == label, "brier"].item()
                        if abs(results[key] - brier) > 1e-12:
                            raise ValueError(f"Historical Brier mismatch {panel} {pop} {key}")
                summary.append(
                    dict(
                        version=version,
                        panel=panel,
                        population=pop,
                        n=int(mask.sum()),
                        active=int(df.emitted[mask].isin(["BUY", "SELL"]).sum()),
                        reruns=int(df.rerun[mask].sum()),
                        **{
                            k: int(df.loc[mask, k].sum())
                            for k in ("label_changed", "status_changed", "action_changed")
                            if k in df
                        },
                        **(results or {}),
                    )
                )
            print(version, panel, len(df), int(df.published.sum()), flush=True)
    pd.DataFrame(summary).to_csv(root / (arm + "-controls.csv"), index=False)


if __name__ == "__main__":
    study(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
