"""Causal binary gain estimators and paired calendar scoring for long-history replays."""

from datetime import date
from hashlib import sha256
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .direction_study import block_draws, weights


def rates(dates, closes, origin, h):
    """Single-origin oracle. Missing settled outcomes disable the estimate."""
    if (
        isinstance(h, (bool, np.bool_))
        or not isinstance(h, Integral)
        or h < 1
        or len(dates) != len(closes)
    ):
        raise ValueError("Invalid dates or horizon")
    h = int(h)
    keys = list(dates)
    t = keys.index(origin)
    if any(date.fromisoformat(k).isoformat() != k for k in keys):
        raise ValueError("Noncanonical date")
    d = pd.DatetimeIndex(keys)
    v = np.asarray(closes[: t + 1], dtype=float)
    if (
        not d.is_unique
        or not d.is_monotonic_increasing
        or not np.isfinite(v).all()
        or (v <= 0).any()
    ):
        raise ValueError("Bad price history")
    if t < h:
        return None
    y = v[h:] > v[:-h]
    result = {"L": float(y.mean())}
    for years in (1, 3, 5, 10):
        first = d[: t + 1].searchsorted(d[t] - pd.DateOffset(years=years))
        if first >= len(y):
            return None
        result[f"F{years}"] = float(y[first:].mean())
    base = result["F1"] + result["F3"] + result["F5"]
    return dict(result, A=(base + result["L"]) / 4, A10=(base + result["F10"]) / 4)


def controls(dates, prices, t, h, expanding, freeze):
    """Vectorized on validated close indices, all signs settle at or before each origin."""
    d = pd.DatetimeIndex(dates)
    v = np.asarray(prices, dtype=float)
    totals = np.r_[0, (v[h:] > v[:-h]).cumsum()]
    stop = t - h + 1
    if freeze <= h or np.any(t < max(20, freeze)) or expanding < 0:
        raise ValueError("Missing mature training history")

    def frequency(first):
        if np.any(stop <= first):
            raise ValueError("Empty window")
        return (totals[stop] - totals[first]) / (stop - first)

    out = pd.DataFrame(
        dict(B=totals[freeze - h] / (freeze - h), L=frequency(0), E=frequency(expanding))
    )
    for years in (1, 3, 5, 10):
        first = d.searchsorted(d[t] - pd.DateOffset(years=years))
        out[f"F{years}"] = frequency(first)
    base = out.F1 + out.F3 + out.F5
    out["A"] = (base + out.L) / 4
    out["A10"] = (base + out.F10) / 4
    ss = np.r_[0, np.cumsum(np.diff(np.log(v)) ** 2)]
    out["rms_ratio_full"] = np.sqrt(
        np.maximum(1e-12, (ss[t] - ss[t - 20]) / 20) / np.maximum(1e-12, ss[t] / t)
    )
    return out


def score(frame, mask, names):
    """Freeze cell weights on the full schedule before applying the visibility mask."""
    w = weights(frame) * np.asarray(mask, dtype=bool)
    if w.sum() == 0:
        return None
    loss = (frame[names].to_numpy() - frame.y.to_numpy()[:, None]) ** 2
    return dict(zip(names, np.average(loss, axis=0, weights=w), strict=True))


def paired_interval(frame, mask, candidate, rival, length):
    """95% descriptive interval. Never discard an undefined resampled denominator."""
    w = weights(frame) * np.asarray(mask, dtype=bool)
    delta = (frame[candidate] - frame.y) ** 2 - (frame[rival] - frame.y) ** 2
    day = pd.to_datetime(frame.date)
    pos = (day - day.min()).dt.days.to_numpy()
    daily = np.zeros((pos.max() + 1, 2))
    np.add.at(daily, pos, np.column_stack([w * delta, w]))
    draws = block_draws(daily, length)
    if np.any(draws[:, 1] <= 0):
        return None
    return np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()


def fit_year(past, test, year):
    """Fit the nested corrections on a settled training panel, never on a public subset."""
    cutoff = f"{year}-01-01"
    tr = past.loc[past.settle < cutoff]
    if tr.date.str[:4].nunique() < 2 or (test.date < cutoff).any():
        raise ValueError("Invalid training or scoring dates")
    keys = ["panel", "ticker", "h", "date", "settle"]
    if tr.duplicated(keys).any() or (tr.date >= tr.settle).any():
        raise ValueError("Invalid training keys")
    w = weights(tr)
    w /= w.sum()
    s = np.sqrt(w)

    def design(d):
        return np.column_stack([d.F1 - d.L, np.log(d.rms_ratio_full), d.T0 - d.A])

    x, xt = design(tr), design(test)
    y = (tr.y - tr.A).to_numpy()

    def ridge(penalty):
        m = len(penalty)
        xx = np.vstack([s[:, None] * x[:, :m], np.diag(np.sqrt(penalty))])
        fit = lsq_linear(xx, np.r_[s * y, np.zeros(m)], bounds=(-1.0, 1.0))
        if not fit.success:
            raise ValueError("Calibration did not converge")
        return fit.x

    b = ridge([0.001, 0.001])
    u2 = w @ (x[:, 2] ** 2)
    c = ridge([0.001, 0.001, 0.001 * u2]) if u2 > 0 else np.r_[b, 0.0]

    def basis(d, features):
        return np.column_stack([np.ones(len(d)), d.A - 0.5, features])

    a = tr.affected.to_numpy(bool)
    g = basis(tr, x)
    d = (tr.p - tr.T0).to_numpy()
    gamma, rank = np.zeros(g.shape[1]), 0
    if a.any():
        gamma, _, rank, _ = np.linalg.lstsq(s[a, None] * g[a], s[a] * d[a], rcond=1e-12)
    z = a * (d - g @ gamma)
    z2 = w @ (z * z)
    beta = 0.0
    if a.any() and np.sqrt(z2 / w[a].sum()) > 1e-12:
        beta = float(np.clip((w * z) @ (y - x @ c) / (1.001 * z2), 0.0, 1.0))
    zt = test.affected.to_numpy(bool) * ((test.p - test.T0).to_numpy() - basis(test, xt) @ gamma)
    simple = test.A.to_numpy() + xt[:, :2] @ b
    base = test.A.to_numpy() + xt @ c
    raw = {"C0": simple, "C0star": base, "C1": base + beta * zt}
    scores = {k: np.clip(v, 0.001, 0.999) for k, v in raw.items()}
    diag = dict(
        n=len(tr),
        cutoff=cutoff,
        rank=int(rank),
        affected=int(a.sum()),
        keys=sha256(pd.util.hash_pandas_object(tr[keys], index=False).values.tobytes()).hexdigest(),
        labels=sha256(tr.y.to_numpy(dtype=np.int8).tobytes()).hexdigest(),
        features=sha256(np.column_stack([tr.A, x, d, a]).tobytes()).hexdigest(),
        residual_rms=float(np.sqrt(z2 / w[a].sum())) if a.any() else 0.0,
        b=b.tolist(),
        c=c.tolist(),
        projection=gamma.tolist(),
        beta=beta,
        clips=[int((scores[k] != v).sum()) for k, v in raw.items()],
    )
    return scores, diag


def apply_guards(frame):
    """P2 only. Do not infer the result of a future post-transform action check."""
    reason = np.select(
        [frame.panel.eq("anchors"), frame.rerun, ~frame.validGrid, frame.decision.ne("calibrated")],
        ["anchors", "rerun", "grid", "surface"],
        default="ok",
    )
    output = frame.copy()
    valid = {}
    for model in ["C0", "C0star", "C1"]:
        valid[model] = (reason == "ok") & frame[model].ge(frame.floor)
        output[model + "_safe"] = frame[model].where(valid[model], frame.p)
    output["reason"] = np.where((reason == "ok") & ~valid["C1"], "floor", reason)
    for model in ["C0star", "C1"]:
        output[model + "_common"] = frame[model].where(valid["C0star"] & valid["C1"], frame.p)
    return output
