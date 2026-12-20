"""Offline decline study. Freeze the incumbent schedule before collecting any proxies."""

import json
import subprocess
import sys
from bisect import bisect_left, bisect_right, insort
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .direction_study import FUNDS, GOLD, features, weights
from .long_history_inputs import digest, prefix_keys, read, validate_pair
from .long_history_study import attach_controls, load_arm

PLAN = Path(__file__).resolve().parents[2] / "docs/markov-decline-plan.md"
PANELS = {"history": 148364, "earlier": 148841, "sector": 318474, "stress": 3236, "anchors": 3236}
CELL = ["ticker", "h"]
BASE = ["p", "q", "L"]


def hurdle(sells, correct):
    if not 0 <= correct <= sells or sells == 0:
        raise ValueError("Invalid SELL support")
    gap = 2 * correct - sells
    return gap, max(0, (-gap) // 2 + 1)


def compatible_rates(rates):
    return max(rates) - min(rates) <= 0.02 + 1e-12


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def verify_archive(evidence):
    sums = {}
    for line in (evidence / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        file = (evidence / name).resolve()
        if not file.is_relative_to(evidence.resolve()) or name in sums or digest(file) != expected:
            raise ValueError(f"Bad evidence hash: {name}")
        sums[name] = expected
    return sums


def family(ticker):
    if ticker in FUNDS:
        return "index"
    if ticker in GOLD:
        return "gold"
    if ticker.endswith("-USD"):
        return "crypto"
    return "sector" if ticker.startswith("XL") else "stock"


def build_rows(data, ref, alt):
    validate_pair(ref, alt)
    if (
        not ref.rerun.equals(alt.rerun)
        or not ref.rec.isin(["BUY", "HOLD", "SELL"]).all()
        or (ref.shown & ref.rec.ne(ref.emitted)).any()
    ):
        raise ValueError("Rerun or action mismatch")
    k = data["ticker"]
    days = data["dates"]
    p = np.asarray(data["closes"], float)
    clocks = pd.to_datetime(data["closeTimes"], utc=True)
    if (
        data["prefix"] != prefix_keys(k, days, p)
        or len(clocks) != len(days)
        or not clocks.is_monotonic_increasing
        or not clocks.is_unique
        or not np.isfinite(p).all()
        or (p <= 0).any()
    ):
        raise ValueError("Bad prefix or close times")
    f = attach_controls(data, ref, "source", audit=True)
    t = np.searchsorted(days, f.date.to_numpy())
    h = f.h.to_numpy()
    f["t"] = t
    f["T0"] = alt.p.to_numpy()
    f["alt"] = alt.rec.to_numpy()
    f["altPub"] = alt.emitted.to_numpy()
    f["family"] = family(k)
    f["clock"] = clocks[t]
    f["maturity"] = clocks[t + h]
    f["spot"] = p[t]
    f["realized"] = p[t + h]
    f["width"] = data["width"]
    f["ret"] = p[t + h] / p[t] - 1
    f["active"] = f.rec.ne("HOLD")
    f["sell"] = f.rec.eq("SELL").astype(int)
    f["tie"] = [
        int.from_bytes(sha256(f"42|{k}|{a}|{b}|{s}".encode()).digest()[:8], "big") / 2**64
        for a, b, s in zip(h, f.date, f.snapshot)
    ]
    # Volatility columns are independent of the horizon.
    vol = features(p, t, 1, data["width"])
    f[["logvol", "ratio", "full"]] = vol[["logvol", "ratio", "full"]]
    rms = np.exp(f.logvol.to_numpy())
    f["flat5"] = p[t] >= p[t - 5]
    f["logh"] = np.log(h)
    f["root"] = np.sqrt(h)
    for j in (1, 5, 20):
        f[f"z{j}"] = np.log(p[t] / p[t - j]) / (np.sqrt(j) * rms)
    f["dd"] = np.log(p[t] / pd.Series(p).rolling(20).max().to_numpy()[t]) / (np.sqrt(20) * rms)
    f["neg"] = pd.Series(np.r_[False, np.diff(p) < 0]).rolling(5).mean().to_numpy()[t]
    f["vol_ratio"] = np.log(f.rms_ratio_full)
    f["loss5"] = p[t] / p[t - 5] - 1 <= -0.05
    return f.drop(
        columns=[
            "coin",
            "half",
            "A",
            "A10",
            "B",
            "E",
            "F1",
            "F3",
            "F5",
            "F10",
            "rms_ratio_full",
            "ten_years",
        ]
    )


def source_panels(evidence):
    sums = verify_archive(evidence)
    root = evidence / "data/current"
    manifest = read(root / "manifest.json")
    names = [key for key in manifest["inputs"] if key.startswith("source.")]
    if len(names) != 41 or "data/current/manifest.json" not in sums:
        raise ValueError("Unexpected source manifest")
    for panel, expected in PANELS.items():
        rows = []
        for key in names:
            if key.split(".")[1] != panel:
                continue
            for folder, suffix in [
                ("inputs", ".json"),
                ("reference", ".json.gz"),
                ("marginal", ".json.gz"),
            ]:
                if f"data/current/{folder}/{key}{suffix}" not in sums:
                    raise ValueError("Unverified source input")
            file = root / "inputs" / (key + ".json")
            data = read(file)
            if (
                digest(file) != manifest["inputs"][key]
                or data["seed"] != 42
                or key != ".".join(data[x] for x in ("version", "panel", "ticker"))
            ):
                raise ValueError("Changed source identity")
            rows.append(
                build_rows(data, load_arm(root, key, "reference"), load_arm(root, key, "marginal"))
            )
        frame = pd.concat(rows, ignore_index=True)
        if len(frame) != expected or frame.duplicated(CELL + ["date"]).any():
            raise ValueError("Incomplete or duplicate schedule")
        yield panel, frame


def prior_ends(g):
    if not (
        g.maturity.is_monotonic_increasing
        and g.clock.is_monotonic_increasing
        and g.clock.is_unique
        and (g.maturity > g.clock).all()
    ):
        raise ValueError("Invalid cell timeline")
    return g.maturity.searchsorted(g.clock, side="left")


def rolling_rank(score, sell, tie, ends):
    """Streaming equivalent of fit_cutoffs/apply_cutoffs with no HOLD in the history."""
    pred = sell.copy()
    ready = np.zeros(len(pred), bool)
    cut = np.full(len(pred), np.nan)
    share = cut.copy()
    ordered = []
    past = deque()
    count = cursor = 0
    valid = np.isfinite(score)
    for i, stop in enumerate(ends):
        while cursor < stop:
            if valid[cursor]:
                if len(past) == 252:
                    old = past.popleft()
                    ordered.pop(bisect_left(ordered, score[old]))
                    count -= sell[old]
                past.append(cursor)
                insort(ordered, score[cursor])
                count += sell[cursor]
            cursor += 1
        if not valid[i] or len(past) < 60:
            continue
        ready[i] = True
        if count == 0 or count == len(past):
            cut[i], share[i] = (-np.inf, 0.0) if count == 0 else (np.inf, 1.0)
        else:
            c = ordered[count - 1]
            left = bisect_left(ordered, c)
            cut[i] = c
            share[i] = (count - left) / (bisect_right(ordered, c) - left)
        pred[i] = int(score[i] < cut[i] or (score[i] == cut[i] and tie[i] < share[i]))
    return pred, ready, cut, share


def rank_actions(frame, names, details=False):
    """Produce one primary direction per internal call. Missing fits inherit the incumbent."""
    actions = pd.DataFrame(index=frame.index)
    for _, g in frame[frame.active].groupby(CELL, sort=False):
        ends = prior_ends(g)
        sell = g.sell.to_numpy()
        tie = g.tie.to_numpy()
        for name in names:
            pred, ok, cut, share = rolling_rank(g[name].to_numpy(), sell, tie, ends)
            actions.loc[g.index, "rank_" + name] = pred
            if details:
                actions.loc[g.index, ["ready_" + name, "cut_" + name, "tie_share_" + name]] = (
                    np.column_stack([ok, cut, share])
                )
    return actions


def guard(frame, raw):
    """Diagnostic only. Limit net changes within each disjoint visibility stratum."""
    forced = np.zeros(len(frame), bool)
    decision = raw.copy()
    base = frame.sell.to_numpy()
    for idx in frame.groupby(CELL + ["shown"], sort=False).indices.values():
        balance = 0
        for i in idx:
            after = balance + int(raw[i]) - int(base[i])
            if abs(after) > 2:
                decision[i] = base[i]
                forced[i] = True
            else:
                balance = after
    return decision, forced


def preflight(frame):
    d = frame[frame.year >= 2017].sort_values(CELL + ["date"]).reset_index(drop=True)
    ranks = rank_actions(d, BASE)
    old = rank_actions(d[d.shown], BASE)
    results = []
    for year, end in [(2018, 2020), (2021, 2025)]:
        era = d[d.year.between(year, end)].copy()
        era["w"] = weights(era)
        a = era[era.active].join(ranks)
        for key in BASE:
            a["guard_" + key], a["forced_" + key] = guard(a, a["rank_" + key].to_numpy())
        for lane in ["internal", "shown"]:
            for fam, group in [("overall", era), *era.groupby("family")]:
                r = a.loc[a.index.intersection(group.index)]
                if lane == "shown":
                    r = r[r.shown]
                if r.empty:
                    continue

                def rate(x):
                    return float(r.w @ x / group.w.sum())

                row = dict(start=year, lane=lane, family=fam, incumbent=rate(r.sell))
                for key in BASE:
                    raw = r["rank_" + key]
                    row[key] = rate(raw)
                    row["guard_" + key] = rate(r["guard_" + key])
                    row["forced_" + key] = float(np.average(r["forced_" + key], weights=r.w))
                    if lane == "shown":
                        row["conflicts_" + key] = int(
                            (raw != old.loc[r.index, "rank_" + key]).sum()
                        )
                row["compatible"] = bool(compatible_rates([row[k] for k in ["incumbent", *BASE]]))
                results.append(row)
    main, shown = [
        next(
            r
            for r in results
            if r["family"] == "overall" and r["start"] == 2021 and r["lane"] == lane
        )
        for lane in ("internal", "shown")
    ]
    rates = [main[k] for k in ("incumbent", "p", "q", "L", "guard_p", "guard_q", "guard_L")]
    if (
        not np.allclose(
            rates, [0.161696, 0.152952, 0.176841, 0.265527, 0.159879, 0.161713, 0.161975], atol=1e-6
        )
        or [shown["conflicts_" + k] for k in BASE] != [21, 411, 380]
        or main["compatible"]
    ):
        raise ValueError("Control exposure or timing mismatch")
    return results


def reference_totals(f):
    output = {}
    for key, visible, expected in [
        ("internal", np.ones(len(f), bool), [148364, 125381, 24130, 9924, 124507, 1]),
        ("shown", f.shown, [27296, 21959, 3917, 1553, 21560, 0]),
    ]:
        a = visible & f.active
        sells = a & f.sell.eq(1)
        alt = f.alt if key == "internal" else f.altPub
        both = a & alt.isin(["BUY", "SELL"])
        counts = list(
            map(
                int,
                [
                    visible.sum(),
                    a.sum(),
                    sells.sum(),
                    (sells & f.y.eq(0)).sum(),
                    both.sum(),
                    (both & f.rec.ne(alt)).sum(),
                ],
            )
        )
        if counts != expected:
            raise ValueError(f"Unexpected {key} totals {counts}")
        output[key] = dict(counts=counts, gap_and_swaps=hurdle(counts[2], counts[3]))
    return output


def code_hashes():
    files = [PLAN, *Path(__file__).parent.glob("decline_*.py")]
    return {f.name: digest(f) for f in files}


def freeze(evidence, run):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "protocol.json").exists():
        raise ValueError("Use a new run directory")
    trial = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files=code_hashes(),
        archive=digest(evidence / "SHA256SUMS"),
        panels=PANELS,
        design=PLAN.read_text(),
        reference={},
        cache={},
        ties=42,
        bootstrap=1374,
    )
    main = []
    for panel, d in source_panels(evidence):
        print("Checked", panel, len(d), flush=True)
        if panel == "history":
            trial["reference"] = reference_totals(d)
        if panel in ("earlier", "history"):
            main.append(d)
        path = run / (panel + ".csv.gz")
        d.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
        trial["cache"][panel] = digest(path)
    results = preflight(pd.concat(main, ignore_index=True))
    pd.DataFrame(results).to_csv(run / "preflight.csv", index=False)
    trial["preflight"] = digest(run / "preflight.csv")
    if trial["files"] != code_hashes():
        raise ValueError("Study changed during replay")
    save_json(run / "protocol.json", trial)


def read_panel(run, panel):
    path = run / (panel + ".csv.gz")
    if digest(path) != read(run / "protocol.json")["cache"][panel]:
        raise ValueError("Changed panel")
    return pd.read_csv(path, parse_dates=["clock", "maturity"], float_precision="round_trip")


OWN = ["logh", "L", "z1", "z5", "z20", "dd", "vol_ratio", "neg", "flat5"]
SIZE = OWN + ["size_x", "size_context"]
SIGNED = SIZE + ["x", "x_context"]
MODELS = {"C": OWN, "V": SIZE, "S": SIGNED, "R": SIGNED + ["shared"], "M": SIGNED + ["shared", "J"]}
STALE = {"Vc": SIZE, "Sc": SIGNED, "lag": SIZE + ["stale", "stale_context"]}
RULES = BASE + ["M0", *MODELS, *STALE]


def add_shocks(f):
    f["size_x"] = f.x.abs()
    f["size_context"] = f.size_x * f.flat5
    f["x_context"] = f.x * f.flat5
    f["stale_context"] = f.stale * f.flat5
    f["shared"] = 1 - f.T0
    f["J"] = f.T0 - f.p


def training(f, panel, year):
    from .decline_inputs import mature

    if panel not in ("earlier", "history", "sector", "stress"):
        raise ValueError("No fit on anchors")
    bridge = panel == "history" and year < 2023
    source = "earlier" if bridge else "history" if panel == "stress" else panel
    cutoff = pd.Timestamp(f"{2021 if bridge else year}-01-01", tz="UTC")
    return f[f.panel.eq(source) & mature(f.maturity, None, cutoff, retrospective=True)]


def fit(train, test, columns):
    """Fit D = non-rise. Return rise probabilities for the shared rank procedure."""
    from scipy.optimize import minimize
    from scipy.special import expit

    if train.y.nunique() != 2:
        return None, {"failure": "training support"}
    w = weights(train)
    w /= w.sum()
    y = 1 - train.y.to_numpy()
    a = train[columns].to_numpy(dtype=float)
    mu = w @ a
    scale = np.sqrt(w @ ((a - mu) ** 2))
    scale[scale < 1e-10] = 1
    x = np.column_stack([np.ones(len(a)), (a - mu) / scale])

    def cost(b):
        z = x @ b
        return float(w @ (np.logaddexp(0, z) - y * z) + 0.005 * (b[1:] @ b[1:])), x.T @ (
            w * (expit(z) - y)
        ) + 0.01 * np.r_[0.0, b[1:]]

    res = minimize(
        cost,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    if not res.success:
        return None, {"failure": str(res.message)}
    b = res.x
    z = b[0] + ((test[columns].to_numpy(float) - mu) / scale) @ b[1:]
    info = dict(columns=columns, mean=mu.tolist(), scale=scale.tolist(), coefficients=b.tolist())
    if "x_context" in columns:
        info["flat5_slope"] = float(
            sum((b[1:] / scale)[columns.index(c)] for c in ("x", "x_context"))
        )
    return expit(-z), info


def fit_m0(train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    cols = ["q", "root", "logvol", "ratio"]
    if train.y.nunique() != 2:
        return None, {"failure": "training support"}
    scaler = StandardScaler()
    x = scaler.fit_transform(train[cols])
    model = LogisticRegression(C=10 / len(train), max_iter=500, tol=1e-8).fit(x, train.y)
    if model.n_iter_[0] >= 500:
        return None, {"failure": "M0 convergence"}
    return model.predict_proba(scaler.transform(test[cols]))[:, 1], dict(
        columns=cols,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficients=[*model.intercept_.tolist(), *model.coef_[0].tolist()],
    )


def predict(f, log):
    """Score only active rows, never replacing a missing predictive score by a fitted label."""
    add_shocks(f)
    for k in RULES[3:]:
        f[k] = np.nan
    active = f[f.active]
    for fam, group in active.groupby("family"):
        for (panel, year), test in group.groupby(["panel", "year"], sort=False):
            if (
                panel == "anchors"
                or year < {"earlier": 2017, "sector": 2001, "history": 2021, "stress": 2026}[panel]
            ):
                continue
            train = training(group, panel, year)
            for block, models, cols in [
                ("baseline", {"M0": []}, ["q"]),
                ("current", MODELS, ["x"]),
                ("lagged", STALE, ["x", "stale"]),
            ]:
                tr = train.dropna(subset=cols)
                te = test.dropna(subset=cols)
                if block == "baseline":
                    tr = tr[tr.full]
                    te = te[te.full]
                keys = sha256("".join(tr.snapshot).encode()).hexdigest()
                entry = dict(
                    panel=panel,
                    year=int(year),
                    family=fam,
                    block=block,
                    train=len(tr),
                    score=len(te),
                    last=str(tr.maturity.max()),
                    digest=keys,
                    fits={},
                )
                log.append(entry)
                if te.empty:
                    continue
                for name, features_ in models.items():
                    prob, info = fit_m0(tr, te) if name == "M0" else fit(tr, te, features_)
                    entry["fits"][name] = info
                    if prob is not None:
                        f.loc[te.index, name] = prob
    # Keep independent support for the primary and secondary comparisons.
    for names in [["C", "V", "S"], list(STALE)]:
        f.loc[f[names].isna().any(axis=1), names] = np.nan
    f.loc[f[["S", "R", "M"]].isna().any(axis=1), ["R", "M"]] = np.nan
    return f


def policies(f):
    # The control uses earlier actions only. It never uses the current action or any labels.
    # The first fitting year has no out-of-fold predictions. Keep even price-only
    # histories on the same origin schedule as the frozen exposure preflight.
    seeded = ~((f.panel.eq("earlier") & (f.year < 2017)) | (f.panel.eq("sector") & (f.year < 2001)))
    act = f[f.active & seeded]
    groups = act.groupby(CELL, sort=False)
    n = groups.cumcount().clip(upper=252)
    total = groups.sell.transform(lambda s: s.shift().rolling(252, min_periods=0).sum())
    f.loc[act.index, "blind"] = (total + 1) / (n + 2)
    a = rank_actions(f[seeded], RULES, details=True).reindex(f.index)
    for name in RULES:
        a["rank_" + name] = a["rank_" + name].fillna(f.sell.where(f.active, -1)).astype(int)
        a["ready_" + name] = a["ready_" + name].eq(1)
    f = f.join(a).copy()
    for name in RULES:
        f["guard_" + name] = -1
        f["forced_" + name] = False
    # Pre-2018 and pre-2002 rows supply out-of-fold history, not a balance.
    eval_mask = f.active & (
        (f.panel == "earlier") & (f.year >= 2018)
        | (f.panel == "sector") & (f.year >= 2002)
        | f.panel.isin(["history", "stress"])
    )
    cols = CELL + ["shown", "sell"]
    for _, g in f.loc[eval_mask, cols + ["panel"]].groupby("panel"):
        for name in RULES:
            decision, forced = guard(g, f.loc[g.index, "rank_" + name].to_numpy())
            f.loc[g.index, "guard_" + name] = decision
            f.loc[g.index, "forced_" + name] = forced
    f["reason"] = np.select(
        [~f.active, f.x.isna(), f.S.isna(), ~f.ready_S],
        ["inactive", "missing_pair", "no_fit", "warmup"],
        default="ready",
    )
    return f


def check_run(run):
    p = read(run / "protocol.json")
    if p["files"] != code_hashes() or p["preflight"] != digest(run / "preflight.csv"):
        raise ValueError("Run a fresh freeze after changing the study")
    return p


def score(evidence, run):
    from .decline_inputs import attach, prepare

    p = check_run(run)
    if digest(evidence / "SHA256SUMS") != p["archive"]:
        raise ValueError("Different evidence")
    prepare(run, False)
    signals = pd.read_csv(
        run / "signals.csv.gz", parse_dates=["source_close"], float_precision="round_trip"
    )
    log = []
    files = {}
    for panels in [("earlier", "history", "stress"), ("sector",), ("anchors",)]:
        f = pd.concat([read_panel(run, k) for k in panels], ignore_index=True)
        f = attach(f, signals).sort_values(CELL + ["date"]).reset_index(drop=True)
        print("Scoring", panels, len(f), flush=True)
        if panels != ("anchors",):
            f = policies(predict(f, log))
        else:
            f["reason"] = "frozen_market"
        f["repeat"] = f.sell.eq(1) & f.groupby(["panel", *CELL]).sell.shift().eq(1)
        f["quiet"] = f.groupby(["panel", *CELL]).loss5.transform(
            lambda s: s.rolling(20).sum().eq(0)
        )
        for panel in panels:
            path = run / (panel + "-predictions.csv.gz")
            g = f[f.panel == panel]
            print("Writing", path.name, flush=True)
            g.to_csv(
                path, index=False, compression={"method": "gzip", "compresslevel": 1, "mtime": 0}
            )
            files[path.name] = digest(path)
        del f, g
    save_json(run / "fits.json", log)
    files["fits.json"] = digest(run / "fits.json")
    check_run(run)
    save_json(run / "predictions.json", dict(inputs=digest(run / "inputs.json"), outputs=files))


if __name__ == "__main__":
    mode, e, r = sys.argv[1:]
    {"freeze": freeze, "score": score}[mode](Path(e), Path(r))
