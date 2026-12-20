"""Chronological forecasts from residual sector breadth with paired stability checks."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import breadth_inputs as bi
from . import markov_calibration as mc
from . import switch_decision as sd
from . import switch_study as ss

UNIVERSE = set(
    bi.SECTORS
    + "SPY QQQ VOO VTI DIA GLD IAU MSFT NVDA GOOGL AMZN AAPL TSLA BTC-USD ETH-USD".split()
)
MODELS = ["P", "long", "A", "G", "F", "G_full", "F_full", "effective_primary"]


def training_weights(t):
    if not set(t.ticker.unique()) <= UNIVERSE or t.duplicated(["date", "ticker", "h"]).any():
        raise ValueError("Unknown or duplicate training row")
    dates, days = pd.factorize(t.date)
    stocks, names = pd.factorize(t.ticker)
    codes = dates * len(names) + stocks
    counts = np.bincount(codes, minlength=len(days) * len(names))
    members = np.count_nonzero(counts.reshape(len(days), len(names)), axis=1)
    return 1.0 / (len(days) * members[dates] * counts[codes])


def raw_features(f):
    m, a, b, z = f[["m", "a", "b", "z5"]].to_numpy(float).T
    z = np.clip(z, -3, 3)
    v = np.column_stack([m, a, np.sign(m)])
    return np.column_stack([z, v, z[:, None] * v]), np.column_stack([b, z * b])


def design(train, test, w):
    raw, u = raw_features(train)
    target, v = raw_features(test)
    mean = w @ raw
    scale = np.sqrt(w @ ((raw - mean) ** 2))
    keep = scale > 1e-10
    x = (raw - mean)[:, keep] / scale[keep]
    xt = (target - mean)[:, keep] / scale[keep]
    basis = np.column_stack([np.ones(len(w)), x])
    future = np.column_stack([np.ones(len(target)), xt])
    root = np.sqrt(w)
    projections = []
    start = basis.shape[1]
    for a, b in zip(u.T, v.T, strict=True):
        beta = np.linalg.lstsq(basis * root[:, None], a * root, rcond=1e-10)[0]
        residual = a - basis @ beta
        rms = np.sqrt(w @ (residual**2))
        projections.append(dict(beta=beta.tolist(), rms=rms))
        if rms > 1e-10:
            basis = np.column_stack([basis, residual])
            future = np.column_stack([future, b - future @ beta])
    residual = basis[:, start:]
    if residual.size and np.max(np.abs(basis[:, :start].T @ (w[:, None] * residual))) > 1e-8:
        raise ValueError("Unstable projection")
    info = dict(mean=mean.tolist(), scale=scale.tolist(), projection=projections)
    return x, residual, xt, future[:, start:], info


def offset_loss(beta, x, offset, down, w):
    eta = offset + x @ beta
    p = expit(eta)
    loss = w @ (np.logaddexp(0.0, eta) - down * eta) + 0.005 * (beta @ beta)
    grad = x.T @ (w * (p - down)) + 0.01 * beta
    hess = x.T @ ((w * p * (1 - p))[:, None] * x) + 0.01 * np.eye(len(beta))
    return loss, grad, hess


def solve(x, offset, down, w):
    if not x.shape[1]:
        return np.zeros(0)

    # Trust-region reductions near stationarity are below one float64 ulp of
    # the uncentered loss. Subtract the fixed zero-slope loss in extended precision.
    wide = x.astype(np.longdouble)
    start = offset.astype(np.longdouble)
    baseline = np.logaddexp(0.0, start)

    def objective(beta):
        shift = wide @ beta
        loss = np.sum(w * (np.logaddexp(0.0, start + shift) - baseline - down * shift))
        grad = x.T @ (w * (expit(offset + x @ beta) - down)) + 0.01 * beta
        return loss + 0.005 * (beta.astype(np.longdouble) @ beta), grad

    def hessian(beta):
        return offset_loss(beta, x, offset, down, w)[2]

    res = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="trust-exact",
        jac=True,
        hess=hessian,
        options={"gtol": 1e-9},
    )
    error = x.T @ (w * (expit(offset + x @ res.x) - down)) + 0.01 * res.x
    if not res.success or not np.isfinite(res.x).all() or not np.max(abs(error)) < 1e-8:
        raise ValueError(f"Unverified optimum: {np.max(abs(error))}, {res}")
    return res.x


def logits(a):
    return logit(np.clip(a, 1e-6, 1 - 1e-6))


def fit(train, test):
    w = training_weights(train)
    x, u, xt, ut, info = design(train, test, w)
    down = 1.0 - train.y.to_numpy()
    offset = logits(1.0 - 0.5 * (train.p + train.L).to_numpy())
    g = solve(x, offset, down, w)
    delta = solve(u, offset + x @ g, down, w)
    info.update(base=g.tolist(), increment=delta.tolist(), n=len(train))
    return xt @ g, ut @ delta, info


def stable(shifts):
    x = np.asarray(shifts)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid shifts")
    agree = (x.min(axis=0) > 1e-6) | (x.max(axis=0) < -1e-6)
    return np.where(agree, np.median(x, axis=0), 0.0)


def combine(a, g, d):
    change, extra = stable(g), stable(d)
    eta = logits(a) + change
    base = np.where(change == 0, a, expit(eta))
    return base, np.where(extra == 0, base, expit(eta + extra))


def initial(f):
    out = f.copy()
    out["P"] = 1 - f.p
    out["long"] = 1 - f.L
    a = mc.anchor(f)
    for model in ["A", "G", "F", "G_full", "F_full"]:
        out[model] = np.where(f.active, a, np.nan)
    return out


def quarter(tr, te, masks):
    fits = []
    g = []
    d = []
    for key, train in [("full", tr), *((k, tr.loc[v]) for k, v in masks.items())]:
        base, inc, info = fit(train, te)
        fits.append(dict(**info, omitted=key, train_digest=ss.hash_rows(train)))
        g.append(base)
        d.append(inc)
    a = te.A.to_numpy()
    base, full = combine(a, g, d)
    single, plus = combine(a, [g[0]], [d[0]])
    cols = np.column_stack([base, full, single, plus])
    return cols, dict(
        fits=fits, test_digest=ss.hash_rows(te), g=np.array(g).tolist(), d=np.array(d).tolist()
    )


def forecast(panel, history, f):
    out = initial(f)
    pending = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        for family, q, tr, test, masks, ready, stable_fit in bi.folds(panel, history, out):
            used = test[test.e2]
            if not len(used):
                continue
            if not ready or not stable_fit:
                raise ValueError("Unexpected fit mask")
            future = executor.submit(
                quarter, tr, used[["snapshot", "A", "m", "a", "b", "z5"]], masks
            )
            pending.append((family, q, used.index, future))
        seen = []
        logs = []
        for family, q, idx, future in pending:
            values, log = future.result()
            out.loc[idx, ["G", "F", "G_full", "F_full"]] = values
            seen.extend(idx)
            logs.append(dict(panel=panel, quarter=str(q), family=family, **log))
        if sorted(seen) != out.index[out.e2].tolist():
            raise ValueError("Incomplete stability forecasts")
    return out, logs


def screen(gates):
    result = sd.verdict(gates)
    return "continue" if result == "eligible_for_product_replay" else result


def probability_gates(panel, lane, f, maximum):
    report = sd.Report()

    def gate(t, scope, ref, key, value, limit=0.0, op=">"):
        report.gate(
            dict(panel=panel, lane=lane, mask=scope, n=len(t), mass=float(t.w.sum())),
            "F",
            ref,
            key,
            value,
            threshold=limit,
            op=op,
        )

    def metric(t, k):
        return mc.measures(1 - t.y, t[k], t.w)

    def delta(t, ref):
        return sd.ratio(t.w @ ((t.F + t.y - 1) ** 2 - (t[ref] + t.y - 1) ** 2), t.w.sum())

    supported = f[f.e2]
    score = metric(supported, "F")
    gate(supported, "e2", "zero", "slope", score["slope"])
    gate(supported, "e2", "G", "brier_improvement", -delta(supported, "G"))
    gate(f, "full", "up", "headroom", maximum)
    if panel == "earlier":
        gate(f, "full", "P", "brier_delta", delta(f, "P"), 0.001, "<=")
    else:
        gate(supported, "e2", "A", "brier_improvement", -delta(supported, "A"))
        gate(supported, "e2", "chance", "auc", score["auc"], 0.5)
        eligible = f[f.e1]
        for scope, t in [("full", f), ("e1", eligible)]:
            gate(t, scope, "P", "brier_improvement", -delta(t, "P"))
            gate(
                t,
                scope,
                "P",
                "miscal_improvement",
                metric(t, "P")["miscal"] - metric(t, "F")["miscal"],
            )
        for key, mask in [
            ("buy", eligible.sell.eq(0)),
            ("sell", eligible.sell.eq(1)),
            ("flat5", eligible.flat5),
        ]:
            t = eligible[mask]
            gate(t, key, "P", "brier_delta", delta(t, "P"), 0.001, "<=")
        for key, mask in ss.deletions(f):
            if key.startswith(("year_2022_", "year_2024_")):
                t = f[mask]
                gate(t, key, "P", "brier_delta", delta(t, "P"), 0.001, "<=")
    return report.gates


def calibration(f):
    y = 1 - f.y
    cells = [f.ticker, f.h, ss.quarter_start(f.clock), f.sell]

    def groupmean(x):
        return (x * f.w).groupby(cells).transform("sum") / f.w.groupby(cells).transform("sum")

    resid = y - groupmean(y)
    for key, mask in [("full", f.active), ("e1", f.e1), ("e2", f.e2)]:
        t = f[mask]
        for model in MODELS:
            row = mc.measures(y[mask], t[model], t.w)
            if key == "full":
                within = np.average((t[model] - groupmean(f[model])) * resid, weights=t.w)
                row.update(within=within, between=row["cov"] - within)
            yield dict(mask=key, model=model, dates=t.date.nunique(), **row)
    groups = dict(
        side=f.sell,
        repeat=f["repeat"],
        flat5=f.flat5,
        family=f.family,
        horizon=np.select([f.h <= 3, f.h <= 10], ["1-3", "5-10"], "14-30"),
        quarter=ss.quarter_start(f.clock),
        band=np.minimum(9, np.floor(f.F * 10)),
    )
    for column, values in groups.items():
        for key, t in f.groupby(values):
            for model in MODELS:
                yield dict(
                    mask=column,
                    value=str(key),
                    model=model,
                    dates=t.date.nunique(),
                    **mc.measures(1 - t.y, t[model], t.w, detail=column != "band"),
                )


def paired_inputs(base, switch, run):
    signals = pd.read_csv(
        run / "features/signals.csv", parse_dates=["breadth_close"], float_precision="round_trip"
    )
    for panel, history, f in bi.panels(base, switch, signals):
        if panel == "anchors":
            yield panel, None, f
            continue
        masks = pd.read_csv(run / f"features/{panel}-mask.csv.gz")
        ss.require_equal(f[ss.ID_COLS], masks[ss.ID_COLS])
        if not np.array_equal(f.eligible, masks.e0):
            raise ValueError("Legacy eligibility mismatch")
        yield panel, history, f.assign(e0=masks.e0, e1=masks.e1, e2=masks.e2, eligible=masks.e1)


def score(run, trial):
    if trial not in ("first", "second"):
        raise ValueError("Invalid trial")
    base, switch = bi.checked(run)
    folder = run / trial
    folder.mkdir()
    gates = []
    fits = []
    scores = []
    supply = []
    cols = ss.ID_COLS + ["e0", "e1", "e2", *MODELS]
    path = folder / "probabilities.csv.gz"
    for panel, history, f in paired_inputs(base, switch, run):
        if panel == "anchors":
            continue
        print("Fitting", panel, flush=True)
        result, logs = forecast(panel, history, f)
        fits.extend(logs)
        first = panel == "earlier"
        result[cols].to_csv(
            path, index=False, compression=mc.GZIP, mode="x" if first else "a", header=first
        )
        for lane in sd.lanes(mc.PANEL_PERIODS[panel][0]):
            t = result[sd.active(result, lane)]
            tag = dict(panel=panel, lane=lane)
            scores.extend(dict(**tag, **row) for row in calibration(t))
            if panel in ("earlier", "history"):
                for family, g in [("overall", t), *t.groupby("family")]:
                    row = mc.supply(g, g.F, anchor=g.A, radius=abs(g.F - g.A))
                    supply.append(dict(**tag, family=family, **row))
                    if family == "overall":
                        gates.extend(probability_gates(panel, lane, g, row["maximum"]))
    mc.save_json(folder / "fits.json", fits)
    for k, data in [("calibration", scores), ("supply", supply)]:
        pd.DataFrame(data).to_csv(folder / (k + ".csv"), index=False)
    bi.checked(run)
    mc.write_stage(
        folder,
        "input",
        dict(parent=mc.digest(run / "preflight.json"), gates=gates, status=screen(gates)),
        ["fits.json", "probabilities.csv.gz", "calibration.csv", "supply.csv"],
    )
    print("P2", screen(gates), len(gates), "gates", flush=True)


if __name__ == "__main__":
    _, command, root, replay = sys.argv
    if command != "score":
        raise ValueError(command)
    score(Path(root), replay)
