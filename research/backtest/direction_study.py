"""Paired offline Markov development study. Read the protocol before running."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURES = Path(__file__).resolve().parents[2] / "src/tools/finance/fixtures"
FUNDS = ("SPY", "VOO", "VTI", "QQQ", "DIA")
GOLD = ("GLD", "IAU")
ACTIONS = {"BUY", "SELL", "HOLD"}
KEY = ["ticker", "h", "date", "settle", "snapshot"]


def validate(expected, actual):
    """Both arms must agree with the independent schedule, including its order."""
    seen = set()
    for row, output in zip(expected, actual, strict=True):
        key = (row["t"], row["h"])
        if (
            key in seen
            or any(output[k] != row[k] for k in ("t", "h", "snapshot"))
            or row["y"] != int(row["realized"] > row["spot"])
            or not 0 <= output["p"] <= 1
            or output["rec"] not in ACTIONS
            or output["emitted"] not in ACTIONS | {"abstain", "context_only"}
        ):
            raise ValueError(f"Bad replay row {key}")
        seen.add(key)


def features(prices, t, h, width, decay=1.0):
    """Full-origin controls. No future labels and no policy-dependent short fits."""
    t = np.asarray(t)
    y = (prices[h:] > prices[:-h]).astype(int)
    s = np.r_[0, y.cumsum()]
    end = t - h + 1
    rolling = (s[end] - s[t - width + 1]) / (width - h) if width > h else 0.5
    mature = width - 1 - h
    if mature > 0:
        windows = np.lib.stride_tricks.sliding_window_view(y, mature)[t - width + 2]
        q = np.average(windows, weights=decay ** np.arange(mature - 1, -1, -1), axis=1)
    else:
        q = 0.5
    log = np.log(prices)
    r2 = np.r_[0.0, np.cumsum(np.diff(log) ** 2)]

    def rms(n):
        return np.sqrt(np.maximum((r2[t] - r2[np.maximum(t - n, 0)]) / n, 1e-12))

    return pd.DataFrame(
        dict(
            roll=rolling,
            q=q,
            expanding=s[np.maximum(end, 0)] / np.maximum(end, 1),
            logvol=np.log(rms(20)),
            ratio=rms(20) / rms(60),
            full=width >= 61,
            trailing=log[t] - log[np.maximum(t - 20, 0)],
        )
    )


def series(ticker, panel):
    def read(name):
        return json.loads((FIXTURES / (name + ".json")).read_text())["tickers"][ticker]

    base = read("crypto-peer-prices" if ticker == "ETH-USD" else "backtest-prices-2021-2025")
    if panel != "history":
        late = read("crypto-prices-2025-2026")
        i = late["dates"].index("2026-01-01")
        for key in ("closes", "dates"):
            base[key].extend(late[key][i:])
    return np.array(base["closes"]), np.array(base["dates"])


def validate_panels(panels):
    history = json.loads((FIXTURES / "backtest-prices-2021-2025.json").read_bytes())["tickers"]
    expected = {"history." + t for t in history}
    expected.update(f"{p}.{t}-USD" for p in ("anchors", "stress") for t in ("BTC", "ETH"))
    if len(panels) != len(expected) or {p["id"] for p in panels} != expected:
        raise ValueError("Missing or repeated replay panel")


def load(root: Path, arm: str, panel="history"):
    frames = []
    manifest = json.loads((root / "manifest.json").read_text())
    validate_panels(manifest["panels"])
    for spec in manifest["panels"]:
        group, ticker = spec["id"].split(".")
        if group != panel:
            continue
        name = spec["id"] + ".json"
        data = (root / "schedule" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["digest"]:
            raise ValueError("Changed schedule " + name)
        expected = json.loads(data)
        actual = json.loads((root / arm / name).read_bytes())
        validate(expected, actual)
        a = pd.DataFrame(expected)
        prices, dates = series(ticker, panel)
        t, h = a.t.to_numpy(), a.h.to_numpy()
        if (
            len(a) != spec["count"]
            or not np.array_equal(prices[t], a.spot)
            or not np.array_equal(prices[t + h], a.realized)
            or not np.array_equal(dates[t], a.date)
            or not np.array_equal(dates[t + h], a.settle)
        ):
            raise ValueError("Mismatched fixture " + name)
        a["ticker"] = ticker
        a["family"] = (
            "index"
            if ticker in FUNDS
            else "gold"
            if ticker in GOLD
            else "crypto"
            if ticker.endswith("-USD")
            else "stock"
        )
        for k in ("rec", "p", "emitted", "weight", "trusted", "mode"):
            a[k] = [r[k] for r in actual]
        a["break"] = [r["fits"][0]["breakDetected"] for r in actual]
        a["rerun"] = [len(r["fits"]) > 1 for r in actual]
        bands = np.array([r["intervals"] for r in actual])
        if (
            not np.all(np.isfinite(bands) & (bands > 0))
            or (np.diff(bands[:, [4, 2, 0, 1, 3, 5]], axis=1) < 0).any()
        ):
            raise ValueError("Invalid central intervals " + name)
        lo, hi = np.log(bands[:, ::2]), np.log(bands[:, 1::2])
        y = np.log(a.realized.to_numpy()[:, None])
        a["interval"] = (
            hi
            - lo
            + 2 / np.array([0.1, 0.05, 0.01]) * (np.maximum(0, lo - y) + np.maximum(0, y - hi))
        ).mean(axis=1)
        for i, level in enumerate((90, 95, 99)):
            a[f"c{level}"] = ((lo <= y) & (y <= hi))[:, i]
            a[f"below{level}"] = (y < lo)[:, i]
            a[f"above{level}"] = (y > hi)[:, i]
        a["width"] = (hi - lo).mean(axis=1)
        for horizon, g in a.groupby("h", sort=False):
            decay = 0.98 if ticker == "BTC-USD" and horizon in (7, 14) else 1.0
            x = features(prices, g.t, horizon, spec["width"], decay)
            x.index = g.index
            frames.append(pd.concat([g, x], axis=1))
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(KEY).any():
        raise ValueError("Duplicate origin")
    return result


def weights(g):
    return 1 / g.groupby(["ticker", "h"]).transform("size").to_numpy()


def metrics(g, policy="rec", equal=False):
    a, y = g[policy].to_numpy(), g.y.to_numpy().astype(bool)
    buy, sell = a == "BUY", a == "SELL"
    active = buy | sell
    correct = buy == y
    w = weights(g) if equal else np.ones(len(g))
    b = g["roll"].to_numpy() > 0.5

    def mean(x, mask=None):
        m = w if mask is None else w * mask
        return float(np.average(x, weights=m)) if m.sum() else None

    stats = dict(
        n=len(g),
        calls=int(active.sum()),
        sells=int(sell.sum()),
        coverage=mean(active),
        sell_rate=mean(sell),
        accuracy=mean(correct, active),
        up=mean(y, active),
        down=mean(~y, active),
        strict=mean(correct, active & (g.spot != g.realized).to_numpy()),
        sell_precision=mean(~y, sell),
        buy_precision=mean(y, buy),
        down_recall=mean(sell, ~y),
        up_recall=mean(buy, y),
        increment=mean(active * (correct.astype(float) - (b == y))),
    )
    recalls = [stats["up_recall"], stats["down_recall"]]
    stats["balanced_recall"] = None if None in recalls else sum(recalls) / 2
    if policy == "emitted" and "p" in g:
        available = a != "abstain"
        stats["probability_availability"] = mean(available)
        stats["public_brier"] = mean((g.p.to_numpy() - y) ** 2, available)
    if policy in ("emitted", "rec"):
        stats["large_decline_recall"] = mean(sell, (g.realized <= 0.95 * g.spot).to_numpy())
    if policy == "rec":
        for k in ("p", "q", "roll", "expanding"):
            if k in g:
                p = g[k].to_numpy()
                stats["brier" if k == "p" else k + "_brier"] = mean((p - y) ** 2)
                stats[k + "_sign"] = mean((p > 0.5) == y)
        if "expanding" in g:
            stats["expanding_blend_brier"] = mean(((g.p + g["expanding"]) / 2 - y) ** 2)
        for k in (
            "interval",
            "width",
            "c90",
            "c95",
            "c99",
            "below90",
            "below95",
            "below99",
            "above90",
            "above95",
            "above99",
        ):
            if k in g:
                stats[k] = mean(g[k])
    return stats


def matched(a, b):
    return (
        abs(a["coverage"] - b["coverage"]) <= 0.02 and abs(a["sell_rate"] - b["sell_rate"]) <= 0.01
    )


SCORES = ("q", "p", "M0", "M1", "M2")


def fit_cutoffs(scores, actions):
    """Two quantiles, with separate fractions when a boundary falls in a tie."""
    ordered = np.sort(scores)
    if not len(ordered):
        raise ValueError("No previous predictions to calibrate")

    def boundary(count):
        if count == 0:
            return -np.inf, 0.0
        if count == len(ordered):
            return np.inf, 1.0
        value = ordered[count - 1]
        left, right = np.searchsorted(ordered, value), np.searchsorted(ordered, value, side="right")
        return value, (count - left) / (right - left)

    return boundary(np.sum(actions == "SELL")), boundary(len(actions) - np.sum(actions == "BUY"))


def apply_cutoffs(scores, tie, rule):
    scores, tie = np.asarray(scores), np.asarray(tie)

    def below(cut):
        value, fraction = cut
        return (scores < value) | ((scores == value) & (tie < fraction))

    return np.where(below(rule[0]), "SELL", np.where(below(rule[1]), "HOLD", "BUY"))


def predict(data, exclude=None):
    """Fit on mature labels, calibrate only on earlier out-of-fold predictions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    d = data.copy()
    d["year"] = d.date.str[:4].astype(int)
    d["root"] = np.sqrt(d.h)
    d["residual"] = d.p - d.q
    d["interaction"] = d.residual * d.ratio
    d["tie"] = [
        int.from_bytes(hashlib.sha256(f"42|{t}|{h}|{date}|{key}".encode()).digest()[:8], "big")
        / 2**64
        for t, h, date, key in zip(d.ticker, d.h, d.date, d.snapshot)
    ]
    columns = ["q", "root", "logvol", "ratio", "residual", "interaction"]
    for k in SCORES:
        for suffix in ("_call", "_public"):
            d[k + suffix] = pd.Series(index=d.index, dtype=object)
    for year in sorted(set(d.year) - {2021}):
        train = (d.settle < f"{year}-01-01") & (d.family != exclude)
        test = d.year == year
        eligible = train & d.full
        if not eligible.any():
            continue
        for i, k in enumerate(SCORES[2:]):
            cols = columns[: 4 + i]
            scale = StandardScaler()
            x = scale.fit_transform(d.loc[eligible, cols])
            y = d.loc[eligible, "y"]
            model = LogisticRegression(C=10 / len(y), max_iter=500, tol=1e-8).fit(x, y)
            fitted = model.predict_proba(scale.transform(d.loc[test, cols]))[:, 1]
            d.loc[test, k] = np.where(d.loc[test, "full"], fitted, d.loc[test, "q"])
        if year < 2023:
            continue
        past = d.loc[train & (d.year >= 2022) & d.M2.notna()]
        by_horizon = dict(list(past.groupby("h")))
        by_cell = dict(list(past.groupby(["ticker", "h"])))
        for (ticker, h), g in d.loc[test].groupby(["ticker", "h"]):
            # Transfer and the unseen ETH stress panel have no own training cell.
            prior = by_cell.get((ticker, h), by_horizon[h])
            for lane, suffix in (("rec", "_call"), ("emitted", "_public")):
                available = prior[prior[lane].isin(ACTIONS)]
                for k in SCORES:
                    if available.empty:
                        policy = np.full(len(g), "HOLD")
                    else:
                        rule = fit_cutoffs(available[k].to_numpy(), available[lane].to_numpy())
                        policy = apply_cutoffs(g[k], g.tie, rule)
                    d.loc[g.index, k + suffix] = np.where(g[lane].isin(ACTIONS), policy, g[lane])
    return d


def require_pair(base, candidate):
    columns = KEY + ["y", "spot", "realized"]
    if not base[columns].equals(candidate[columns]):
        raise ValueError("Mismatched paired populations")


def daily_sums(data, values):
    """Weights stay attached to each row, aggregate all assets before sampling."""
    frame = pd.DataFrame(values, index=data.index).mul(weights(data), axis=0)
    daily = frame.groupby(pd.to_datetime(data.date)).sum()
    return daily.reindex(
        pd.date_range(daily.index.min(), daily.index.max()), fill_value=0.0
    ).to_numpy()


def block_draws(daily, length, reps=10000, seed=1374):
    n = len(daily)
    rng = np.random.default_rng(seed)
    sums = np.vstack([np.zeros((1, daily.shape[1])), np.tile(daily, (2, 1)).cumsum(axis=0)])
    draws = np.zeros((reps, daily.shape[1]))
    for i in range(0, n, length):
        start = rng.integers(n, size=reps)
        draws += sums[start + min(length, n - i)] - sums[start]
    return draws


def bounds(samples, alpha):
    if not np.isfinite(samples).all():
        return None
    return np.quantile(samples, [alpha, 1 - alpha]).tolist()


def contrasts(data, terms, ratios, claims=1, reps=10000):
    """Each contrast is a function of named, paired daily totals."""
    daily = daily_sums(data, terms)
    results = {}
    for length in (45, 90, 180):
        draws = np.vstack([daily.sum(axis=0), block_draws(daily, length, reps)])
        sums = dict(zip(terms, draws.T))
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, f in ratios.items():
                sample = f(sums)
                value = float(sample[0]) if np.isfinite(sample[0]) else None
                entry = results.setdefault(name, {"value": value})
                entry[str(length)] = bounds(sample[1:], 0.05 / claims)
    return results


def hits(g, policy):
    side = g[policy].to_numpy()
    y = g.y.to_numpy()
    return np.isin(side, ["BUY", "SELL"]) * (
        ((side == "BUY") == y).astype(float) - ((g["roll"].to_numpy() > 0.5) == y)
    )


def call_changes(before, after, y):
    """Unweighted counts and exact decomposition of the change in hit rate."""
    active = [a.isin(["BUY", "SELL"]) for a in (before, after)]
    shared = active[0] & active[1]

    def rates(a, use):
        sold = a == "SELL"
        return y[use].mean(), sold[use].mean(), (1 - y[sold]).mean()

    u, s, p = rates(before, active[0])
    v, t, q = rates(after, active[1])
    parts = None
    if np.isfinite([u, v, s, t, p, q]).all():
        parts = dict(up=v - u, mix=(t - s) * (p + q - 1), precision=(q - p) * (s + t))
    return dict(
        shared=int(shared.sum()),
        entries=int((active[1] & ~active[0]).sum()),
        exits=int((active[0] & ~active[1]).sum()),
        flips=int((shared & (before != after)).sum()),
        components=parts,
    )


def paired(base, candidate, claims=1):
    require_pair(base, candidate)
    low = base.p <= 0.45

    def loss(p):
        return (p - base.y) ** 2

    terms = dict(
        n=1.0,
        delta=loss(candidate.p) - loss(base.p),
        q=loss(candidate.p) - loss(base.q),
        roll=loss(candidate.p) - loss(base["roll"]),
        interval=candidate.interval,
        current=base.interval,
        hits=hits(candidate, "rec") - hits(base, "rec"),
        public=hits(candidate, "emitted") - hits(base, "emitted"),
    )
    result = contrasts(
        base,
        terms,
        {
            **{k: lambda s, k=k: s[k] / s["n"] for k in ("delta", "q", "roll", "hits", "public")},
            "interval": lambda s: s["interval"] / s["current"] - 1,
        },
        claims,
    )
    w = weights(base)

    def mean(value):
        return float(np.average(value, weights=w))

    def error(d):
        return abs(np.average((d.p - d.y)[low], weights=w[low]))

    result["downside_change"] = float(error(candidate) - error(base)) if low.any() else None
    result["coverage_change"] = {
        str(level): abs(mean(candidate[f"c{level}"]) - level / 100)
        - abs(mean(base[f"c{level}"]) - level / 100)
        for level in (90, 95, 99)
    }
    result["changed_recommendations"] = int((base.rec != candidate.rec).sum())
    # Maximum expected gain for conditional laws between these two probabilities.
    result["mixture_limit"] = mean((candidate.p - base.p) ** 2)
    result["changed_outputs"] = int((base.emitted != candidate.emitted).sum())
    result["changed_probabilities"] = int((base.p != candidate.p).sum())
    result["calls"] = {k: call_changes(base[k], candidate[k], base.y) for k in ("rec", "emitted")}
    common = (base.emitted != "abstain") & (candidate.emitted != "abstain")
    result["common_public"] = int(common.sum())
    result["public_brier_change"] = (
        float(np.average(terms["delta"][common], weights=w[common])) if common.any() else None
    )
    return result


def better_direction(g, candidate, controls):
    """Development screen, with no inference or tuning on the holdout."""
    test = metrics(g, candidate, equal=True)
    for k in controls:
        ref = metrics(g, k, equal=True)
        if (
            not matched(test, ref)
            or test["increment"] <= ref["increment"]
            or test["sell_precision"] is None
            or ref["sell_precision"] is None
            or test["sell_precision"] <= ref["sell_precision"]
            or test["buy_precision"] is None
        ):
            return False
        for _, group in g.groupby("family"):
            if not matched(metrics(group, candidate, True), metrics(group, k, True)):
                return False
    return True


def summarize(g):
    return {
        "by_row": metrics(g),
        "equal": metrics(g, equal=True),
        "public": metrics(g, "emitted", True),
        "outputs": g.emitted.value_counts().to_dict(),
        "reruns": int(g.rerun.sum()),
        "blended": int((g.weight > 0).sum()),
        "large_decreases": int((g.realized <= 0.95 * g.spot).sum()),
        "by_year": {k: metrics(group, equal=True) for k, group in g.groupby(g.date.str[:4])},
        "by_family": {k: metrics(group, equal=True) for k, group in g.groupby("family")},
        "by_horizon": {str(k): metrics(group, equal=True) for k, group in g.groupby("h")},
    }


def compare_panels(root, arms):
    report = {}
    for panel in ("history", "stress", "anchors"):
        base = load(root, "reference", panel)
        rows = {"reference": summarize(base)}
        for arm in arms:
            g = load(root, arm, panel)
            rows[arm] = {**summarize(g), "vs_reference": paired(base, g)}
            failed = price_checks(rows[arm]["vs_reference"], arm in ("pooled", "half"))
            for policy in ("rec", "emitted"):
                if not rate_match(base, g, policy):
                    failed.append(policy + " rate mismatch")
                if not all(support(d, "direction", policy) for d in (base, g)):
                    failed.append(policy + " insufficient support")
            if not support(g, "probability"):
                failed.append("insufficient probability support")
            rows[arm]["failed_checks"] = failed
            print(
                panel,
                arm,
                "equal-cell Brier",
                rows[arm]["equal"]["brier"],
                "change",
                rows[arm]["vs_reference"]["delta"],
                flush=True,
            )
        report[panel] = rows
    return report


def directions(root):
    from sklearn.metrics import roc_auc_score

    history = load(root, "reference")
    stress = load(root, "reference", "stress")
    d = predict(pd.concat([history, stress], ignore_index=True))
    d.to_csv(root / "predictions.csv.gz", index=False)
    g = d[d.year.between(2023, 2025)]
    report = {}
    policies = ["rec"] + [k + "_call" for k in SCORES]
    public = ["emitted"] + [k + "_public" for k in SCORES]

    def rows(data, cols=policies):
        return {k: metrics(data, k, True) for k in cols}

    for name, sample in [
        ("development", g),
        ("stress", d[d.year == 2026]),
        ("short", g[g.h <= 3]),
        ("long", g[g.h >= 5]),
        ("falling", g[g.trailing < 0]),
        *g.groupby("family"),
    ]:
        report[name] = dict(
            internal=rows(sample),
            public=rows(sample, public),
            by_row={k: metrics(sample, k) for k in policies},
        )
    report["nonoverlap"] = {
        f"{h}/{i}": rows(a[a.t % h == i]) for h, a in g.groupby("h") for i in range(h)
    }
    for family in ("gold", "index"):
        held = predict(history, family)
        report["transfer_" + family] = rows(held[(held.family == family) & (held.year >= 2023)])
    report["sign"] = {}
    for name, a in [("development", g), *d[d.year >= 2022].groupby("year")]:
        report["sign"][str(name)] = {}
        for k in SCORES:
            p = a[k].to_numpy()
            y = a.y.to_numpy()
            side = a[k + "_call"].to_numpy()
            report["sign"][str(name)][k] = {
                "brier": float(np.mean((p - y) ** 2)),
                "auc": float(roc_auc_score(y, p)),
                "accuracy": float(np.mean((p > 0.5) == y)),
                "against_sign": int(
                    ((side == "SELL") & (p > 0.5) | (side == "BUY") & (p <= 0.5)).sum()
                ),
                "risk_coverage": [
                    [
                        float(mask.mean()),
                        float(((p[mask] > 0.5) != y[mask]).mean()) if mask.any() else None,
                    ]
                    for mask in [np.abs(p - 0.5) >= x for x in (0, 0.025, 0.05, 0.1, 0.2)]
                ],
            }
    report["qualified"] = [
        k
        for k in ("p_call", "M1_call", "M2_call")
        if better_direction(
            g, k, ["rec", "q_call", "M0_call"] + (["M1_call"] if k == "M2_call" else [])
        )
    ]
    report["fallback_rows"] = int((~d.full).sum())
    return report


def state_loss(row, policy):
    p = np.asarray(row[policy])
    if (
        row["observed"] not in (0, 1, 2)
        or p.shape != (3,)
        or not np.isclose(p.sum(), 1.0)
        or np.any(p < 0)
    ):
        raise ValueError("Invalid state probabilities")
    return float(np.sum((p - (np.arange(3) == row["observed"])) ** 2))


def state_scores(root):
    ref = load(root, "reference")
    ref = ref[ref.h == 1]
    result = {}
    for mode in ("fixed", "matched"):
        source = json.loads((root / f"states-{mode}.json").read_bytes())
        rows = pd.DataFrame(source)
        if mode == "matched":
            cols = ["ticker", "t", "date", "settle", "break"]
            joined = ref.merge(rows, on=cols, how="outer", indicator=True, validate="one_to_one")
            if not joined._merge.eq("both").all() or len(joined) != 16614:
                raise ValueError("One-step origins or break flags disagree with price replay")
        cols = ["current", "unconditional", "frequency", "refit"]
        for col in cols:
            rows[col] = [state_loss(r, col) for r in source]
        rows["h"] = 1
        affected = rows.affected.astype(float)
        report = {
            "all": rows[cols].mean().to_dict(),
            "n": len(rows),
            "breaks": int(rows["break"].sum()),
            "affected": int(affected.sum()),
            "on_break": rows[rows.affected][cols].mean().to_dict(),
            "btc_breaks": rows[rows["break"] & ~rows.affected][cols].mean().to_dict(),
        }
        for arm in ("frequency", "refit"):
            delta = rows[arm] - rows.current
            report[arm] = contrasts(
                rows,
                dict(
                    n=1.0,
                    delta=delta,
                    hits=delta * affected,
                    affected=affected,
                    vs_freq=rows[arm] - rows.unconditional,
                ),
                {
                    "whole": lambda s: s["delta"] / s["n"],
                    "on_break": lambda s: s["hits"] / s["affected"],
                    "vs_freq": lambda s: s["vs_freq"] / s["n"],
                },
            )
            candidate = report[arm]
            candidate["qualified"] = (
                support(rows, "state")
                and candidate["whole"]["value"] <= -0.001
                and all(passes(candidate[k], -np.finfo(float).tiny) for k in ("whole", "on_break"))
            )
        result[mode] = report
    return result


def support(g, target, action="rec"):
    dates = pd.to_datetime(g.date)
    blocks = (dates - dates.min()).dt.days // 90

    def enough(mask):
        return mask.sum() >= 100 and blocks[mask].nunique() >= 10

    if target == "direction":
        return all(enough(g[action] == side) for side in ("BUY", "SELL"))
    if target == "state":
        return bool(enough(g["break"] & (g.ticker != "BTC-USD")))
    if target == "probability":
        return bool(enough(g.date.notna()))
    raise ValueError(target)


def rate_match(base, candidate, policy):
    for family in [None, *base.family.unique()]:
        mask = base.family == family if family else base.family.notna()
        if not matched(
            metrics(base.loc[mask], policy, True), metrics(candidate.loc[mask], policy, True)
        ):
            return False
    return True


def passes(contrast, limit, upper=True):
    """Require the same decision at all three block lengths."""
    return all(
        contrast[k] is not None and (contrast[k][1] <= limit if upper else contrast[k][0] >= limit)
        for k in ("45", "90", "180")
    )


def price_checks(result, probability):
    failures = []
    if probability:
        if result["delta"]["value"] > -0.0005:
            failures.append("minimum probability gain")
        for key in ("delta", "q", "roll"):
            if not passes(result[key], -np.finfo(float).tiny):
                failures.append("probability vs " + key)
    for key, limit, upper in (
        ("delta", 0.001, True),
        ("interval", 0.02, True),
        ("hits", -0.005, False),
        ("public", -0.005, False),
    ):
        if not passes(result[key], limit, upper):
            failures.append(key + " safety")
    if max(result["coverage_change"].values()) > 0.01:
        failures.append("central coverage")
    if result["downside_change"] is None or result["downside_change"] > 0.01:
        failures.append("downside calibration")
    return failures


def disposition(qualified, forward):
    if not qualified or not all(qualified):
        return "retain"
    return "eligible" if forward else "research_only"
