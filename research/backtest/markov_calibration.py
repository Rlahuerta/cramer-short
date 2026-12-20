"""Frozen replay, weighted forecast diagnostics and controller feasibility checks."""

import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.special import expit, logit

from . import switch_decision as sd
from . import switch_study as ss
from .decline_study import save_json
from .long_history_inputs import digest, read

ROOT = ss.ROOT
PLAN = ROOT / "docs/markov-sell-calibration-plan.md"
SWITCH = "ab8f22b1398be91431d1e8bd2f23d5444223f90fef99bc8a1d8602997fdd419f"
PANEL_PERIODS = {
    "earlier": [sd.REPEAT],
    "history": [sd.MAIN, "2022"],
    "sector": ["2002-15", "2008"],
    "stress": ["2026"],
    "anchors": ["anchored"],
}
GZIP = dict(method="gzip", mtime=0, compresslevel=1)


def inventory(root, pin, count):
    manifest = root / "SHA256SUMS"
    if digest(manifest) != pin:
        raise ValueError("Wrong archive")
    items = list(root.rglob("*"))
    if any(p.is_symlink() for p in items):
        raise ValueError("Unexpected symlink")
    names = {p.relative_to(root).as_posix() for p in items if p.is_file()}
    files = ss.decline_study.verify_archive(root)
    if len(files) != count or names != set(files) | {"SHA256SUMS"}:
        raise ValueError("Incomplete or unexpected archive contents")


def write_stage(folder, name, record, files):
    path = folder / (name + ".json")
    seal = path.with_suffix(".sha256")
    if path.exists() or seal.exists():
        raise ValueError("Stage already exists")
    save_json(path, dict(**record, outputs={k: digest(folder / k) for k in files}))
    seal.write_text(digest(path) + "\n")


def stage(folder, name):
    path = folder / (name + ".json")
    seal = path.with_suffix(".sha256")
    if not seal.is_file() or not path.is_file() or seal.read_text().strip() != digest(path):
        raise ValueError(f"Unsealed or modified {name}")
    data = read(path)
    for k, v in data["outputs"].items():
        if not (folder / k).is_file() or digest(folder / k) != v:
            raise ValueError(f"Changed {k}")
    return data


def measures(down, prob, weight, detail=True):
    """Weighted PAV with exact ties, moment check and descriptive logit recalibration."""
    y, p, w = (np.asarray(a, float) for a in (down, prob, weight))
    if (
        not (y.shape == p.shape == w.shape)
        or not np.isin(y, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
        or not ((w > 0) & np.isfinite(w)).all()
    ):
        raise ValueError("Invalid probability, label or weight")
    if not len(w):
        return dict(n=0, bs=np.nan, auc=np.nan, slope=np.nan, miscal=np.nan)
    w = w / w.sum()
    mean = w @ p
    rate = w @ y
    var = w @ ((p - mean) ** 2)
    cov = w @ ((p - mean) * (y - rate))
    bs = w @ ((p - y) ** 2)
    unc = rate * (1 - rate)
    if abs(bs - unc - var - (mean - rate) ** 2 + 2 * cov) > 1e-12:
        raise ValueError("Brier accounting mismatch")
    out = dict(n=len(p), mean=mean, rate=rate, sd=np.sqrt(var), bs=bs, cov=cov, bias=mean - rate)
    if not detail:
        return out
    unique, idx = np.unique(p, return_inverse=True)
    wt = np.bincount(idx, weights=w)
    pos = np.bincount(idx, weights=w * y)
    neg = wt - pos
    pav = isotonic_regression(pos / wt, weights=wt).x[idx]
    proj = w @ ((pav - y) ** 2)
    auc = alpha = slope = np.nan
    if y.min() != y.max():
        auc = pos @ (np.cumsum(neg) - 0.5 * neg) / unc
        if len(unique) > 1:
            x = np.column_stack([np.ones(len(p)), logit(np.clip(p, 1e-10, 1 - 1e-10))])
            beta = np.array([logit(rate), 0.0])
            for _ in range(40):
                fit = expit(x @ beta)
                h = x.T @ ((w * fit * (1 - fit))[:, None] * x)
                if np.linalg.cond(h) > 1e13:
                    break
                delta = np.linalg.solve(h, x.T @ (w * (fit - y)))
                beta -= delta
                if max(abs(delta)) < 1e-9:
                    alpha, slope = beta
                    break
    return dict(
        **out, auc=auc, alpha=alpha, slope=slope, miscal=bs - proj, discr=unc - proj, unc=unc
    )


def best_path(incumbent, allowed, reward, limit=2):
    best = {0: 0.0}
    for old, choices, gain in zip(incumbent, allowed, reward, strict=True):
        nxt = {}
        for bal, value in best.items():
            for sell in choices:
                end = bal + sell - old
                if abs(end) <= limit:
                    nxt[end] = max(nxt.get(end, -np.inf), value + sell * gain)
        best = nxt
    return best


def envelope(inc, anchor, reward, eligible, radius):
    """Outcome upper bound with state-dependent decisions at the two probability endpoints."""
    best = {0: 0.0}
    for i, p, v, ok, r in zip(inc, anchor, reward, eligible, radius, strict=True):
        nxt = {}
        for b, total in best.items():
            choices = (
                (ss.decide(i, q, b, capped=True) for q in (max(0.0, p - r), min(1.0, p + r)))
                if ok
                else [(i, b)]
            )
            for s, end in choices:
                nxt[end] = max(nxt.get(end, -np.inf), total + s * v)
        best = nxt
    return max(best.values())


def supply(frame, prob, anchor=None, radius=None, final=None):
    """Whole active ledgers only. All reported gains are fractions of active weight."""
    t = (
        frame[[*sd.LEDGER, "clock", "active", "eligible", "sell", "y", "w"]]
        .copy()
        .assign(
            score=prob,
            center=prob if anchor is None else anchor,
            radius=0.0 if radius is None else radius,
            target=frame.sell if final is None else final,
        )
    )
    t = t[t.active].sort_values("clock")
    if t.duplicated([*sd.LEDGER, "clock"]).any():
        raise ValueError("Duplicate ledger clock")
    maximum = fixed = need = upper = actual = unlimited = sell_mass = 0.0
    low = 0
    for _, g in t.groupby(sd.LEDGER, sort=False):
        i = g.sell.tolist()
        p = g.score.tolist()
        ok = g.eligible.tolist()
        w = float(g.w.iat[0])
        if not np.all(g.w == w) or not g.score.between(0, 1).all():
            raise ValueError("Invalid ledger")
        gain = [2 * x - 1 for x in p]
        rewards = (1 - 2 * g.y).tolist()
        allow = [(0, 1) if free else (old,) for old, free in zip(i, ok, strict=True)]
        best = best_path(i, allow, gain)
        end = int(g.target.sum() - g.sell.sum())
        n = -best_path(i, allow, [-int(x <= 0.5) for x in p])[end]
        low += int(n)
        need += w * n
        sell_mass += w * g.target.sum()
        maximum += w * max(best.values())
        fixed += w * best[end]
        unlimited += w * sum(
            max(s * v for s in choices) for choices, v in zip(allow, gain, strict=True)
        )
        upper += w * envelope(i, g.center.tolist(), rewards, ok, g.radius.tolist())
        b = 0
        for old, q, v, free in zip(i, p, gain, ok, strict=True):
            s, b = ss.decide(old, q, b, capped=True) if free else (old, b)
            actual += w * s * v
    mass = t.w.sum()
    if not mass:
        raise ValueError("No active ledger")
    return dict(
        maximum=maximum / mass,
        actual=actual / mass,
        upper=upper / mass,
        unrestricted=unlimited / mass,
        fixed=0.5 + 0.5 * fixed / sell_mass if sell_mass else np.nan,
        low=low,
        low_share=need / sell_mass if sell_mass else np.nan,
    )


def anchor(f):
    return np.where(f.eligible, 1 - 0.5 * (f.p + f.L), 1 - f.p)


def sources():
    files = [PLAN]
    for k in ("markov_calibration", "breadth_inputs", "breadth_study", "breadth_decision"):
        files.extend(
            [ROOT / "research/backtest" / f"{k}.py", ROOT / "research/tests" / f"test_{k}.py"]
        )
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def verify_roots(base, switch):
    inventory(base, ss.ARCHIVE, 267)
    inventory(switch, SWITCH, 36)
    folder = switch / "study"
    ss.verify_seal(folder, ss.FROZEN)
    ss.verify_seal(folder / "first", ss.OUTPUTS)
    if (
        read(folder / "first/input.json") != {"frozen": digest(folder / "hashes.json")}
        or read(folder / "preflight.json")["status"] != "continue"
    ):
        raise ValueError("Missing prior freeze")
    old = read(folder / "protocol.json")
    # Only the historical location and pre-commit revision may differ.
    now = ss.protocol(base)
    if (
        old != dict(now, base=old["base"], revision=old["revision"])
        or ss.decline_study.code_hashes() != read(base / "study/protocol.json")["files"]
    ):
        raise ValueError("Historical protocol mismatch")
    return dict(
        revision=now["revision"],
        historical_revision=old["revision"],
        historical_base=old["base"],
        versions=old["versions"],
        python=platform.python_version(),
        curl=version("curl-cffi"),
    )


def frozen(run):
    meta = stage(run, "freeze")
    if meta["status"] != "continue" or meta["sources"] != sources():
        raise ValueError("Changed or stopped protocol")
    roots = Path(meta["base"]), Path(meta["switch"])
    if verify_roots(*roots) != meta["environment"]:
        raise ValueError("Changed environment")
    return roots


def archived(base, switch):
    """Provide complete warm-up panels and paired evaluation rows without rewriting archives."""
    frames = {}
    with pd.read_csv(
        switch / "study/first/actions.csv.gz", float_precision="round_trip", iterator=True
    ) as reader:
        for name in PANEL_PERIODS:
            frame = ss.load_predictions(base, name)
            if frame.duplicated(ss.KEYS).any():
                raise ValueError("Duplicate origin")
            frames[name] = frame
            f = ss.evaluation(name, frame)
            if name != "anchors":
                f = ss.attach_actions(f, reader.get_chunk(len(f)))
            yield name, frames, f
        if next(reader, None) is not None:
            raise ValueError("Trailing actions")


def periods(panel, f):
    for period in PANEL_PERIODS[panel]:
        part = f
        if period in ("2008", "2022"):
            part = f[f.year.eq(int(period))].reset_index(drop=True)
            part["w"] = sd.weights(part)
            dates = pd.to_datetime(part.date)
            part["block"] = (dates - dates.min()).dt.days // 90
        yield period, part


def pool(panel, frames, columns):
    # The archived fit IDs start with the target panel before its historical bridge.
    keys = [panel, *[k for k in ss.SOURCES[panel] if k != panel]]
    return pd.concat([frames[k][columns] for k in keys], ignore_index=True)


def verify_fits(panel, frames, f, logs):
    history = pool(panel, frames, ss.TRAIN_COLS + ["year"])
    records = [r for r in logs if r["panel"] == panel]
    for (q, tr, te, ok), log in zip(ss.fold_windows(panel, history), records, strict=True):
        if (
            ok != log["eligible"]
            or ss.hash_rows(tr) != log["digest"]
            or ss.hash_rows(te) != log["test_digest"]
            or str(q) != log["quarter"]
        ):
            raise ValueError("Historical fit IDs or time mismatch")
        if ok:
            c = log["fits"]["primary"]
            x = ss._switch_features(te)[c["columns"]].to_numpy(float)
            z = (x - c["mean"]) / c["scale"] @ c["coefficients"][1:] + c["coefficients"][0]
            y = f.set_index("snapshot").loc[te.snapshot, "effective_primary"]
            np.testing.assert_allclose(expit(z), y, atol=3e-14, rtol=0)


def pins(panel, f):
    rows = []
    for lane in sd.lanes(PANEL_PERIODS[panel][0]):
        g = f.loc[sd.active(f, lane)]
        shown = lane == "shown"
        p = g.effective_primary
        old = supply(g, p, final=g.cap_primary)
        a = anchor(g)
        radii = [100 * supply(g, a, radius=r)["upper"] for r in (0.0, 0.03, 0.04)]
        expected = {
            ("history", False): [-3.378562, -0.299283, 1.068383],
            ("history", True): [-3.550112, -0.768857, 0.902753],
            ("earlier", False): [-2.798221, -0.555886, 0.543247],
            ("earlier", True): [-0.828469, 0.625795, 2.214420],
        }
        np.testing.assert_allclose(radii, expected[panel, shown], atol=1e-6, rtol=0)
        sold = g.cap_primary.eq(1)
        perfect = np.average(((g.y == 0) | (g.sell == 0))[sold], weights=g.w[sold])
        loss = measures(1 - g.y, p, g.w)
        diff = loss["bs"] - measures(1 - g.y, 1 - g.p, g.w)["bs"]
        if panel == "history":
            target = (
                [0.475792, 2319, 0.497486, 0.020455, 0.023663]
                if shown
                else [0.426946, 18786, 0.476849, 0.009504, 0.014942]
            )
            np.testing.assert_allclose(
                [old["fixed"], old["low"], perfect, diff, loss["miscal"]], target, atol=1e-6, rtol=0
            )
            if old["maximum"] >= 0:
                raise ValueError("Unexpected primary forecast headroom")
        actions = ss.apply_policies(g.assign(prob_primary=a))
        for rule in sd.PRIMARY:
            s = actions[rule]
            changed = s != g.sell
            selected = s.eq(1)
            pred = np.average(a[selected], weights=g.w[selected])
            prec = np.average(1 - g.y[selected], weights=g.w[selected])
            if panel == "history":
                expected = (
                    [0, 3917, 0.515002, 0.396173] if shown else [77, 24055, 0.489864, 0.411255]
                )
                np.testing.assert_allclose(
                    [changed.sum(), selected.sum(), pred, prec], expected, atol=1e-6, rtol=0
                )
            rows.append(
                dict(
                    panel=panel,
                    lane=lane,
                    rule=rule,
                    radii=radii,
                    anchor_changes=int(changed.sum()),
                    anchor_precision=prec,
                    anchor_mean=pred,
                    primary=old,
                    brier_delta=diff,
                    perfect=perfect,
                )
            )
    return rows


def reorder_sources(stream, order):
    waiting = {}
    iterator = iter(stream)
    for name in order:
        while name not in waiting:
            k, v = next(iterator, (None, None))
            if k is None or k in waiting:
                raise ValueError("Missing or duplicate panel")
            waiting[k] = v
        yield waiting.pop(name)
    if waiting or next(iterator, None) is not None:
        raise ValueError("Extra source panel")


def reproduce(base, switch, run):
    folder = switch / "study/first"
    logs = read(folder / "fits.json")
    ss.check_eligibility(logs)
    report = sd.Report()
    checks = []
    ordered = reorder_sources(ss.verify_legacy(base), PANEL_PERIODS)
    for source, (name, frames, f) in zip(ordered, archived(base, switch), strict=True):
        print("Reproducing", name, len(f), flush=True)
        ss.validate_rows(source, frames[name])
        if name != "anchors":
            report.peaks[name] = sd.audit(f)
            verify_fits(name, frames, f, logs)
        else:
            ss.check_anchors(frames["stress"], frames["anchors"])
        if name in ("history", "earlier"):
            checks.extend(pins(name, f))
        for period, t in periods(name, f):
            for lane in sd.lanes(period):
                report.evaluate(t, period, lane)
            if period != "anchored":
                report.intervals.extend(sd.paired(t, period))
    for k in ["scores", "changes", "intervals"]:
        path = run / ("reference_" + k + ".csv")
        pd.DataFrame(getattr(report, k)).to_csv(path, index=False)
        if digest(path) != digest(folder / (k + ".csv")):
            raise ValueError(f"Legacy {k} changed")
    if report.gates != read(folder / "decision.json")["gates"]:
        raise ValueError("Changed gates or source")
    save_json(run / "pins.json", checks)
    print("P0 matched", len(report.gates), "gates", flush=True)


def freeze(base, switch, run):
    if any(run.iterdir()):
        raise ValueError("Use an empty run")
    code = sources()
    env = verify_roots(base, switch)
    reproduce(base, switch, run)
    if sources() != code:
        raise ValueError("Code changed during freeze")
    meta = dict(
        base=str(base.resolve()),
        switch=str(switch.resolve()),
        environment=env,
        sources=code,
        status="continue",
        design=PLAN.read_text(),
        archive=ss.ARCHIVE,
        switch_archive=SWITCH,
    )
    write_stage(
        run,
        "freeze",
        meta,
        ["pins.json", "reference_scores.csv", "reference_changes.csv", "reference_intervals.csv"],
    )


if __name__ == "__main__":
    _, mode, b, s, r = sys.argv
    if mode != "freeze":
        raise ValueError(mode)
    freeze(Path(b), Path(s), Path(r))
