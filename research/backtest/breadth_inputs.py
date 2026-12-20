"""Sector observations, support and immutable feature reconstruction."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import decline_inputs as di
from . import markov_calibration as mc
from . import switch_decision as sd
from . import switch_study as ss
from .long_history_inputs import digest, read

SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
KEYS = ["ticker", "date"]
TERMS = ["m", "a", "b"]
TRAIN = "panel ticker h snapshot date clock maturity family active sell y p L z5 xnys m a b".split()


def session_returns(bars):
    ok = (
        (bars.open > 0)
        & (bars.close > 0)
        & np.isfinite(bars.open)
        & np.isfinite(bars.close)
        & ~bars.split.eq(True)
    )
    return np.log(bars.close.where(ok) / bars.open.where(ok))


def overlap(bars, old):
    ref = pd.DataFrame(old, columns=["date", "open", "high", "low", "close", "volume"])
    ref.index = pd.to_datetime(ref.date)
    expected = ref[["open", "close"]]
    new = bars.reindex(ref.index)[["open", "close"]]
    if not np.allclose(new, expected, rtol=1e-6, atol=1e-8) or not np.array_equal(
        np.sign(new.close - new.open), np.sign(expected.close - expected.open)
    ):
        raise ValueError("Historical sector price basis mismatch")


def shock(r):
    sd = r.shift().rolling(60, min_periods=60).std(ddof=0)
    return (r / sd.where(sd > 1e-12)).clip(-3, 3)


def align(days, clock):
    sessions = pd.DatetimeIndex([di.previous_session(clock.index, d) for d in days])
    return pd.DataFrame(
        dict(xnys=sessions.strftime("%Y-%m-%d"), breadth_close=clock.reindex(sessions).array)
    )


def features(origins, clock, data):
    if set(data.columns) != set(SECTORS) or not data.columns.is_unique:
        raise ValueError("Sector membership mismatch")
    frame = origins[KEYS].drop_duplicates().reset_index(drop=True)
    dates = frame.date.drop_duplicates()
    matched = align(pd.to_datetime(dates), clock).assign(date=dates.to_numpy())
    frame = frame.merge(matched, on="date", validate="many_to_one")
    for ticker, part in frame.groupby("ticker"):
        legs = (
            data[[k for k in SECTORS if k != ticker]].reindex(pd.to_datetime(part.xnys)).to_numpy()
        )
        frame.loc[part.index, TERMS] = np.column_stack(
            [legs.mean(axis=1), np.abs(legs).mean(axis=1), np.sign(legs).mean(axis=1)]
        )
    return frame


def attach(f, signals):
    g = f.copy().merge(signals, how="left", on=KEYS, validate="many_to_one", indicator=True)
    if not g._merge.eq("both").all() or not g[KEYS].equals(f[KEYS].reset_index(drop=True)):
        raise ValueError("Missing or reordered origin")
    g["breadth_age"] = (g.clock - g.breadth_close).dt.total_seconds() / 3600
    if (g.breadth_age.le(0) | (g.b.notna() & g.breadth_close.isna())).any():
        raise ValueError("Future source clock")
    g["breadth_first"] = False
    live = g[g.active & g.b.notna()].sort_values("clock")
    g.loc[live.index, "breadth_first"] = ~live.duplicated(["ticker", "h", "xnys"])
    return g.drop(columns="_merge")


def omissions(train, q):
    """Deduplicate training masks, excluding closed outcome intervals touching each quarter."""
    seen = set()
    masks = {}
    dates = pd.factorize(train.date)[0]
    y = train.y.to_numpy()
    ready = True
    for j in range(12):
        start = q - pd.DateOffset(months=3 * (j + 1))
        keep = (
            (train.clock >= start + pd.DateOffset(months=3)) | (train.maturity < start)
        ).to_numpy()
        key = np.packbits(keep).tobytes()
        if keep.all() or key in seen:
            continue
        masks[str(start.date())] = keep
        seen.add(key)
        if (
            len(np.unique(dates[keep])) < 126
            or min(len(np.unique(dates[keep & (y == k)])) for k in (0, 1)) < 15
        ):
            ready = False
    return masks, ready and len(masks) >= 4


def folds(panel, history, f):
    """Train on complete historical rows before applying any evaluation mask."""
    for family, part in f[f.active].groupby("family"):
        pool = history[history.family.eq(family) & history.b.notna()]
        for q, test in part.groupby(ss.quarter_start(part.clock)):
            tr, ready = ss.training_window(pool, q)
            masks, stable = omissions(tr, q)
            yield family, q, tr, test, masks, ready, stable


def eligibility(panel, history, f):
    e1 = pd.Series(False, index=f.index)
    e2 = e1.copy()
    rows = []
    for family, q, tr, test, masks, ready, stable in folds(panel, history, f):
        e1.loc[test.index] = test.eligible & test.b.notna() & ready
        e2.loc[test.index] = e1.loc[test.index] & stable
        rows.append(
            dict(
                panel=panel,
                quarter=str(q),
                family=family,
                n=len(tr),
                dates=tr.date.nunique(),
                sources=tr.xnys.nunique(),
                omissions=len(masks),
                ready=ready,
                stable=stable,
                digest=ss.hash_rows(tr),
                test=ss.hash_rows(test),
                e0=int(test.eligible.sum()),
                e1=int(e1.loc[test.index].sum()),
                e2=int(e2.loc[test.index].sum()),
            )
        )
    return f.assign(e0=f.eligible, e1=e1, e2=e2, eligible=e1), rows


def status(coverage, support, bounds):
    checks = list(bounds)
    if (
        not coverage
        or not support
        or not all(np.isfinite(v) and v >= 0.95 for v in coverage)
        or not all(np.isfinite(v) and v >= 0.90 for v in support)
    ):
        checks.append("inconclusive")
    return ss.preflight_status(checks)


def raw_legs(folder, base, clock):
    files = [k + s for k in SECTORS for s in (".json", ".receipt.json")]
    if set(p.name for p in folder.iterdir()) != set(files):
        raise ValueError("Incomplete basket or receipts")
    archive = read(base / "archive/sector-bars.json")
    legs = {}
    events = []
    for symbol in SECTORS:
        path = folder / (symbol + ".json")
        receipt = read(folder / (symbol + ".receipt.json"))
        di.verify_raw(path, receipt)
        bars = di.parse_bars(path.read_bytes(), symbol)
        if receipt["symbol"] != symbol or not bars.index.isin(clock.index).all():
            raise ValueError("Wrong source sessions")
        overlap(bars, archive[symbol]["data"])
        legs[symbol] = shock(session_returns(bars.reindex(clock.index)))
        for k in ["split", "distribution"]:
            events.extend(
                dict(symbol=symbol, event=k, date=str(d.date())) for d in bars.index[bars[k]]
            )
    return pd.DataFrame(legs), events


def panels(base, switch, signals):
    full = {}
    for name, frames, f in mc.archived(base, switch):
        if name == "anchors":
            yield name, None, f
            continue
        full[name] = attach(frames[name][TRAIN[:-4]], signals)
        yield name, mc.pool(name, full, TRAIN), attach(f, signals)


def fraction(g, mask):
    return float(np.average(mask, weights=g.w)) if len(g) else np.nan


def build(base, switch, raw, folder):
    clock = di.schedule()
    data, events = raw_legs(raw, base, clock)
    origin = []
    for k in ss.START:
        part = pd.read_csv(base / "study" / f"{k}-predictions.csv.gz", usecols=KEYS)
        origin.append(part.drop_duplicates())
    signals = features(pd.concat(origin), clock, data)
    signals.to_csv(folder / "signals.csv", index=False)
    pd.DataFrame(events, columns=["symbol", "event", "date"]).to_csv(
        folder / "events.csv", index=False
    )
    windows = []
    details = []
    bounds = []
    coverage = []
    support = []
    for name, history, f in panels(base, switch, signals):
        if name == "anchors":
            continue
        print("Checking support", name, flush=True)
        g, info = eligibility(name, history, f)
        windows += info
        g[ss.ID_COLS + ["e0", "e1", "e2"]].to_csv(
            folder / f"{name}-mask.csv.gz", index=False, compression=mc.GZIP
        )
        bounds.extend(ss.preflight_bounds(g))
        for lane in sd.lanes(mc.PANEL_PERIODS[name][0]):
            t = g[sd.active(g, lane)]
            if name in ("history", "earlier"):
                for _, v in t[t.e0].groupby("family"):
                    coverage.append(fraction(v, v.b.notna()))
                support.append(fraction(t[t.e1], t.e2[t.e1]))
            for keys, v in t.groupby(["family", "year", "h"]):
                details.append(
                    dict(
                        panel=name,
                        lane=lane,
                        family=keys[0],
                        year=keys[1],
                        h=keys[2],
                        n=len(v),
                        origins=v.date.nunique(),
                        sessions=v.xnys.nunique(),
                        mean_age=v.breadth_age.mean(),
                        first_use=int(v.breadth_first.sum()),
                        no_session=int(v.xnys.isna().sum()),
                        incomplete=int((v.xnys.notna() & v.b.isna()).sum()),
                        e0=int(v.e0.sum()),
                        e1=int(v.e1.sum()),
                        e2=int(v.e2.sum()),
                        availability=fraction(v, v.b.notna()),
                    )
                )
    for key, rows in [("coverage", details), ("windows", windows), ("bounds", bounds)]:
        pd.DataFrame(rows).to_csv(folder / (key + ".csv"), index=False)
    verdict = status(coverage, support, [r["status"] for r in bounds])
    return dict(
        status=verdict,
        coverage=coverage,
        support=support,
        checks=len(bounds),
        failures=[
            {k: r[k] for k in ("panel", "population", "scope", "check", "status")}
            for r in bounds
            if r["status"] in ("stop", "inconclusive")
        ],
    )


def checked(run):
    meta = mc.stage(run, "preflight")
    if meta["status"] != "continue" or meta["parent"] != digest(run / "freeze.json"):
        raise ValueError("Unverified or stopped preflight")
    return mc.frozen(run)


def prepare(run, mode):
    raw = run / "raw"
    folder = run / "features"
    if mode == "--verify":
        roots = checked(run)
        with tempfile.TemporaryDirectory() as tmp:
            report = build(*roots, raw, Path(tmp))
            old = mc.stage(run, "preflight")
            if report != {k: old[k] for k in report} or any(
                digest(path) != old["outputs"]["features/" + path.name]
                for path in Path(tmp).iterdir()
            ):
                raise ValueError("Independent feature reconstruction failed")
        print("P1 verified")
        return
    if mode != "--fetch" or (run / "preflight.json").exists():
        raise ValueError("Expected fresh acquisition")
    roots = mc.frozen(run)
    raw.mkdir(exist_ok=True)
    for symbol in SECTORS:
        di.acquire(raw, symbol)
    folder.mkdir()
    report = build(*roots, raw, folder)
    mc.frozen(run)
    outputs = sorted(str(p.relative_to(run)) for d in (raw, folder) for p in d.iterdir())
    mc.write_stage(run, "preflight", dict(**report, parent=digest(run / "freeze.json")), outputs)
    if report["status"] != "continue":
        mc.save_json(run / "decision.json", dict(**report, retain_incumbent=True))
    print("P1", report, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
