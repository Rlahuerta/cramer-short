"""Historical direction screen. No path in this module can change live forecasts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .decline_study import BASE, PANELS, RULES, check_run, save_json
from .direction_study import block_draws, weights
from .long_history_inputs import digest, read

RIVALS = ["current", "up", "down", "blind", *BASE, "M0", "C", "V"]
PRIMARY = ["2021-25", "2018-20"]


def matched_support(calls, sell_rate, ref_calls, ref_sell_rate):
    return abs(calls - ref_calls) <= 0.02 + 1e-12 and abs(sell_rate - ref_sell_rate) <= 0.01 + 1e-12


def supported(mask, blocks):
    return mask.sum() >= 100 and np.unique(blocks[mask]).size >= 10


def interval(x):
    return tuple(np.quantile(x, [0.025, 0.975])) if np.isfinite(x).all() else (None, None)


def validate_signs(f, decision):
    d = np.asarray(decision)
    if (
        not np.array_equal(f.active, f.rec.ne("HOLD"))
        or not np.array_equal(f.shown, f.emitted.isin(["BUY", "HOLD", "SELL"]))
        or not np.array_equal(f.sell, f.rec.eq("SELL"))
        or (f.shown & f.emitted.ne(f.rec)).any()
        or not np.array_equal(f.active, np.isin(d, [0, 1]))
        or not (d[~f.active] == -1).all()
    ):
        raise ValueError("Changed activity, publication or invalid direction")


def metrics(f, decision, visible):
    a = f.active.to_numpy().copy()
    if visible:
        a &= f.shown.to_numpy()
    y = f.y.to_numpy()
    down = y == 0
    loss = f.ret.to_numpy() <= -0.05
    large_up = f.ret.to_numpy() >= 0.05
    w = f.w.to_numpy()
    s = np.where(a, decision, 0.0)
    b = a - s
    base = f.sell.to_numpy() * a
    hit = s * down + b * y
    delta = (s - base) * (1 - 2 * y)

    def ratio(num, den):
        n = w @ den
        return float(w @ num / n) if n > 0 else np.nan

    def rate(x):
        return float((w @ x) / w.sum())

    if not np.isclose(rate(delta), rate(hit) - rate(base * down + (a - base) * y), atol=1e-12):
        raise ValueError("Signed change reconciliation failed")
    pub = f.shown.to_numpy() if visible else np.ones(len(f), bool)
    exists = f.block.to_numpy()
    changed = (s != base) & a
    s2b = base * b
    b2s = (1 - base) * s
    return dict(
        n=len(f),
        calls=int(a.sum()),
        sells=s.sum(),
        correct_sell=s @ down,
        accuracy=ratio(hit, a),
        scheduled_hits=rate(hit),
        gain=rate(delta),
        coverage=rate(a),
        sell_rate=rate(s),
        active_sell_share=ratio(s, a),
        published_rate=ratio(s, pub),
        published_coverage=ratio(a, pub),
        precision=ratio(s * down, s),
        buy_precision=ratio(b * y, b),
        recall=ratio(s * down, down),
        published_recall=ratio(s * down, pub & down),
        strict_precision=ratio(s * (f.ret.to_numpy() < 0), s),
        severe_scheduled=int(loss.sum()),
        severe_active=int((a & loss).sum()),
        severe_hits=s @ loss,
        severe_recall=ratio(s * loss, loss),
        severe_precision=ratio(s * loss, s),
        severe_rises=ratio(s * large_up, s),
        false_per100=100 * ratio(s * y, a),
        severe_false_per100=100 * ratio(s * (~loss), a),
        net_hits=delta.sum(),
        b2s_correct=b2s @ down,
        b2s_wrong=b2s @ y,
        s2b_correct=s2b @ y,
        s2b_wrong=s2b @ down,
        changed=int(changed.sum()),
        change_blocks=np.unique(exists[changed]).size,
        support=bool(supported(s == 1, exists) and supported(b == 1, exists)),
    )


def decisions(f):
    inc = f.sell.to_numpy()
    rules = {"current": inc, "up": np.zeros(len(f)), "down": np.ones(len(f))}
    if "blind" not in f:
        return rules
    rules["blind"] = f.blind.to_numpy()
    for name in RULES:
        for key, col in [(name, "rank_" + name), ("guard_" + name, "guard_" + name)]:
            rules[key] = f[col].to_numpy()
            validate_signs(f, rules[key])
        rules["free_" + name] = np.where(f[name].notna(), f[name] <= 0.5, inc)
    return rules


def subsets(f):
    yield "overall", np.ones(len(f), bool)
    yield "flat5", f.flat5
    yield "negative5", ~f.flat5
    yield "quiet5", (f.h == 5) & f.quiet
    yield "first_sell", f.sell.eq(1) & ~f.repeat
    yield "repeat_sell", f.repeat
    yield "short", f.h <= 3
    yield "medium", f.h.between(5, 10)
    yield "long", f.h >= 14
    yield "deduplicated", ~f.ticker.isin(["IAU", "VOO", "VTI", "QQQ", "DIA"])
    yield "first_use", f.first_use
    for family in f.family.unique():
        yield "family_" + family, f.family.eq(family)
    for yr in f.year.unique():
        yield "year_" + str(yr), f.year.eq(yr)
    for h in f.h.unique():
        for j in range(h):
            yield f"h{h}_offset{j}", (f.h == h) & (f.offset == j)


def compare(f, visible, rules, subset, output, period, lane):
    mask = f.active.to_numpy().copy()
    if visible:
        mask &= f.shown.to_numpy()
    w = f.w.to_numpy()
    d = 1 - f.y.to_numpy()
    results = {}
    detail = subset in ("overall", "flat5", "quiet5") or subset.startswith("family_")
    for key, sign in rules.items():
        name = key.removeprefix("guard_").removeprefix("free_")
        if not detail and key not in ("current", "up", "down", "C", "V", "S", "R", "M"):
            continue
        row = metrics(f, sign, visible)
        if name in RULES and mask.any():
            ready = f["ready_" + name].to_numpy()
            score = f[name].to_numpy()
            row["activation"] = np.average(ready[mask], weights=w[mask])
            row["brier"] = np.average((np.where(ready, score, f.p) - f.y) ** 2, weights=w * mask)
            row["opposes_score"] = int((mask & ready & ((sign == 1) != (score <= 0.5))).sum())
            row["blocked"] = (
                int((mask & f["forced_" + name].to_numpy()).sum())
                if key.startswith("guard_")
                else 0
            )
            row["inherited"] = int((mask & ~ready).sum())
        if key in ["S", "M", "guard_S", "guard_M"]:
            for rival in ["V"] if name == "S" else ["S", "R"]:
                other = ("guard_" if key.startswith("guard_") else "") + rival
                common = mask & f["ready_" + name].to_numpy() & f["ready_" + rival].to_numpy()
                diff = (sign != rules[other]) & common
                row["changes_vs_" + rival] = int(diff.sum())
                row["blocks_vs_" + rival] = f.block[diff].nunique()
                row["support_vs_" + rival] = bool(supported(diff, f.block.to_numpy()))
                row["common_gain_vs_" + rival] = float(
                    w @ ((sign - rules[other]) * (2 * d - 1) * common) / w.sum()
                )
                if common.any():
                    loss = (f[name] - f.y) ** 2 - (f[rival] - f.y) ** 2
                    row["brier_delta_vs_" + rival] = np.average(loss[common], weights=w[common])
        results[key] = row
        output.append(dict(period=period, lane=lane, subset=subset, rule=key, **row))
    return results


def paired(f, visible, rules, period, lane):
    """Ratios of paired weighted totals, including zero days, on the full schedule."""
    day = (pd.to_datetime(f.date) - pd.Timestamp(f.date.min())).dt.days.to_numpy()
    w = f.w.to_numpy()
    mask = f.active.to_numpy().copy()
    if visible:
        mask &= f.shown.to_numpy()
    down = 1 - f.y.to_numpy()
    daily = {}

    def add(key, v):
        daily[key] = np.bincount(day, weights=w * v)

    add("n", 1.0)
    add("active", mask)
    add("down", down)
    severe = f.ret.to_numpy() <= -0.05
    add("loss", severe)
    for key, sell in rules.items():
        if key.startswith("free_"):
            continue
        s = np.where(mask, sell, 0.0)
        hit = s * down + (mask - s) * (1 - down)
        add(key, hit)
        if key in ("current", "S", "M", "V", "R"):
            add(key + "sell", s)
            add(key + "correct", s * down)
            add(key + "severe", s * severe)
    for a, b in [("S", "V"), ("M", "S"), ("M", "R")]:
        common = mask & f["ready_" + a].to_numpy() & f["ready_" + b].to_numpy()
        if a == "S":
            common &= f.flat5.to_numpy()
        add(a + b + "n", common)
        add(a + b + "brier", np.where(common, (f[a] - f.y) ** 2 - (f[b] - f.y) ** 2, 0))
        add(a + b + "net", common * (rules[a] - rules[b]) * (2 * down - 1))
    matrix = np.column_stack(list(daily.values()))

    def contrasts(u):
        for name in ("current", "S", "M"):
            yield name, "accuracy", u[name] / u["active"]
            yield name, "precision", u[name + "correct"] / u[name + "sell"]
            yield (
                name,
                "buy_precision",
                (u[name] - u[name + "correct"]) / (u["active"] - u[name + "sell"]),
            )
            yield name, "recall", u[name + "correct"] / u["down"]
            yield name, "severe_recall", u[name + "severe"] / u["loss"]
            yield name, "gap_active_vs_up", (u[name] - u["up"]) / u["active"]
            if name == "current":
                continue
            yield (
                name,
                "precision_gain",
                u[name + "correct"] / u[name + "sell"] - u["currentcorrect"] / u["currentsell"],
            )
            for rival in RIVALS + (["S", "R"] if name == "M" else []):
                yield name, "gain_vs_" + rival, (u[name] - u[rival]) / u["n"]
                if rival in RULES or rival == "current":
                    c = "guard_" + rival if rival != "current" else rival
                    yield name, "guard_gain_vs_" + rival, (u["guard_" + name] - u[c]) / u["n"]
        for k in ["SV", "MS", "MR"]:
            yield k, "common_brier_delta", u[k + "brier"] / u[k + "n"]
            yield k, "common_active_gain", u[k + "net"] / u[k + "n"]

    for length in (45, 90, 180):
        if len(matrix) < length:
            continue
        draws = np.vstack([matrix.sum(axis=0), block_draws(matrix, length)])
        with np.errstate(divide="ignore", invalid="ignore"):
            for key, stat, v in contrasts(dict(zip(daily, draws.T))):
                lo, hi = interval(v[1:])
                yield dict(
                    period=period,
                    lane=lane,
                    rule=key,
                    stat=stat,
                    days=length,
                    value=v[0],
                    lo=lo,
                    hi=hi,
                )


def choose(failures):
    if failures["S"]:
        return "stop"
    return "S" if failures["M"] else "M"


def stress_status(a, ref):
    if not (a["activation"] >= 0.5 and a["changed"] >= 100 and np.isfinite(a["severe_recall"])):
        return "unsupported"
    return (
        "pass"
        if a["accuracy"] >= ref["accuracy"] and a["severe_recall"] >= ref["severe_recall"]
        else "veto"
    )


def matched_across(groups, name, rival):
    for group, rows in groups.items():
        if group == "overall" or group.startswith("family_"):
            a, b = rows[name], rows[rival]
            if not matched_support(a["coverage"], a["sell_rate"], b["coverage"], b["sell_rate"]):
                return False
    return True


def failures(groups, period, name):
    f = groups["overall"]
    a, inc = f[name], f["current"]
    problems = []
    if not matched_across(groups, name, "current"):
        problems.append("incumbent exposure")
    rivals = RIVALS + (["R", "S"] if name == "M" else [])
    for other in rivals if period == "2021-25" else RIVALS[:3]:
        if not a["scheduled_hits"] > f[other]["scheduled_hits"]:
            problems.append("hits vs " + other)
    for policy in [name, *rivals]:
        if policy not in ("up", "down", "blind") and not f[policy]["support"]:
            problems.append("support " + policy)
    if period == "2018-20":
        return problems
    checks = {
        "minimum gain": a["gain"] >= 0.005,
        "side precision": a["precision"] > 0.5 and a["buy_precision"] > 0.5,
        "SELL precision": a["precision"] > inc["precision"],
        "recall": a["recall"] >= inc["recall"],
        "severe recall": a["severe_recall"] >= inc["severe_recall"],
    }
    flat = groups["flat5"]
    checks["flat5 recall"] = flat[name]["recall"] > flat["current"]["recall"]
    guarded = "guard_" + name
    for other in ["current", *BASE, "M0", "C", "V"] + (["S", "R"] if name == "M" else []):
        rival = "guard_" + other if other != "current" else other
        checks["matched hits vs " + other] = (
            f[guarded]["scheduled_hits"] > f[rival]["scheduled_hits"]
        )
        checks["matched exposure vs " + other] = matched_across(groups, guarded, rival)
        checks["matched support vs " + other] = f[guarded]["support"] and f[rival]["support"]
    for pre in ("", "guard_"):
        for other in ["V"] if name == "S" else ["S", "R"]:
            row = f[pre + name]
            checks[pre + "common vs " + other] = row["common_gain_vs_" + other] > 0
            checks[pre + "disagreements vs " + other] = row["support_vs_" + other]
        checks[pre + "flat5 hits"] = (
            flat[pre + name]["scheduled_hits"] > flat[pre + "V"]["scheduled_hits"]
        )
        if name == "S":
            checks[pre + "flat5 support"] = flat[pre + "S"]["support_vs_V"]
    if name == "S":
        checks["flat5 Brier"] = flat["S"].get("brier_delta_vs_V", np.nan) < 0
    return problems + [k for k, v in checks.items() if not v]


def validate_outputs(run):
    meta = read(run / "predictions.json")
    expected = {k + "-predictions.csv.gz" for k in PANELS} | {"fits.json"}
    if set(meta["outputs"]) != expected or digest(run / "inputs.json") != meta["inputs"]:
        raise ValueError("Missing predictions or different inputs")
    if read(run / "inputs.json")["protocol"] != digest(run / "protocol.json"):
        raise ValueError("Predictions belong to a different study protocol")
    for file, h in meta["outputs"].items():
        if digest(run / file) != h:
            raise ValueError("Changed predictions")


def episodes(f):
    out = []
    for ticker, cell in f[f.h == 5].groupby("ticker"):
        g = cell.reset_index(drop=True)
        for i in np.flatnonzero(g.loss5 & g.quiet.shift(1, fill_value=False)):
            if i + 5 >= len(g):
                continue
            base = g.iloc[i - 5]
            if base.ret > -0.05:
                raise ValueError("Mislabeled event")
            for pos in (-5, -1, 0, 5):
                row = g.iloc[i + pos]
                out.append(
                    dict(
                        ticker=ticker,
                        episode=g.date.iat[i],
                        offset=pos,
                        active=row.active,
                        shown=row.shown,
                        incumbent=row.rec,
                        **{k: int(row["rank_" + k]) for k in ["V", "S", "R", "M"]},
                    )
                )
    return pd.DataFrame(out)


def check_rates(reference, groups, start, lane):
    """Reconcile both masks against the independently frozen control histories."""
    for row in reference[(reference.start == start) & (reference.lane == lane)].to_dict("records"):
        key = "overall" if row["family"] == "overall" else "family_" + row["family"]
        for arm in ["current", *BASE, *["guard_" + k for k in BASE]]:
            rate = row["incumbent" if arm == "current" else arm]
            if key not in groups or not np.isclose(
                groups[key][arm]["sell_rate"], rate, atol=1e-12, rtol=0
            ):
                raise ValueError(f"Preflight mismatch for {start} {lane} {key} {arm}")


def study(run):
    check_run(run)
    validate_outputs(run)
    reference = pd.read_csv(run / "preflight.csv")
    scores = []
    bands = []
    matches = []
    verdict = {"S": [], "M": []}
    status = {}
    for panel, windows in [
        ("history", [("2021-25", 2021, 2025), ("2022", 2022, 2022)]),
        ("earlier", [("2018-20", 2018, 2020)]),
        ("sector", [("2002-15", 2002, 2015), ("2008", 2008, 2008)]),
        ("stress", [("2026", 2026, 2026)]),
        ("anchors", [("anchored", 2026, 2026)]),
    ]:
        data = pd.read_csv(
            run / (panel + "-predictions.csv.gz"), float_precision="round_trip", low_memory=False
        )
        if panel == "history":
            ep = episodes(data)
            if len(ep) != 4 * 155 or len(ep.query("offset==-5 & shown & active")) != 22:
                raise ValueError("Episode mismatch")
            ep.to_csv(run / "episodes.csv", index=False)
        for period, start, end in windows:
            print("Evaluating", period, flush=True)
            f = data[data.year.between(start, end)].reset_index(drop=True).copy()
            f["w"] = weights(f)
            f["block"] = (pd.to_datetime(f.date) - pd.Timestamp(f.date.min())).dt.days // 90
            policies = decisions(f)
            for lane, visible in [("internal", False), ("shown", True)]:
                label = period + "/" + lane
                if visible and not f.shown.any():
                    status[label] = "unavailable"
                    if period in PRIMARY:
                        raise ValueError("Missing primary population")
                    continue
                groups = {}
                for subset, select in subsets(f):
                    mask = np.asarray(select)
                    if not mask.any() or (visible and not (mask & f.shown).any()):
                        continue
                    rows = compare(
                        f.loc[mask],
                        visible,
                        {k: v[mask] for k, v in policies.items()},
                        subset,
                        scores,
                        period,
                        lane,
                    )
                    if subset in ("overall", "flat5", "quiet5") or subset.startswith("family_"):
                        groups[subset] = rows
                if period == "anchored":
                    status[label] = "frozen"
                    continue
                if period in PRIMARY:
                    check_rates(reference, groups, start, lane)
                if period == "2021-25" and visible:
                    q = groups["quiet5"]["current"]
                    if [
                        q[k]
                        for k in (
                            "n",
                            "severe_scheduled",
                            "calls",
                            "severe_active",
                            "sells",
                            "severe_hits",
                        )
                    ] != [9728, 328, 1790, 43, 296, 1]:
                        raise ValueError("Quiet-window reconciliation failed")
                bands.extend(paired(f, visible, policies, period, lane))
                overall = groups["overall"]
                status[label] = {}
                for name in ["S", "M"]:
                    for other in ["current", *BASE, "M0", "C", "V", "R", "S"]:
                        if other == name:
                            continue
                        matches.append(
                            dict(
                                period=period,
                                lane=lane,
                                model=name,
                                rival=other,
                                raw=matched_across(groups, name, other),
                                guarded=matched_across(
                                    groups,
                                    "guard_" + name,
                                    other if other == "current" else "guard_" + other,
                                ),
                            )
                        )
                    if period in PRIMARY:
                        failed = failures(groups, period, name)
                        status[label][name] = failed
                        verdict[name].extend(label + " " + x for x in failed)
                    else:
                        result = stress_status(overall[name], overall["current"])
                        status[label][name] = result
                        if result == "veto":
                            verdict[name].append(label + " stress")
        del data, f
    table = pd.DataFrame(scores)
    changes = [
        "period",
        "lane",
        "subset",
        "rule",
        "s2b_correct",
        "s2b_wrong",
        "b2s_correct",
        "b2s_wrong",
        "net_hits",
        "changed",
        "change_blocks",
        "changes_vs_S",
        "changes_vs_R",
        "changes_vs_V",
    ]
    table[changes].to_csv(run / "changes.csv", index=False)
    table.to_csv(run / "scores.csv", index=False)
    pd.DataFrame(matches).to_csv(run / "matching.csv", index=False)
    pd.DataFrame(bands).to_csv(run / "intervals.csv", index=False)
    # A missing required ratio cannot qualify a primary historical comparison.
    for row in bands:
        if row["period"] in PRIMARY and row["lo"] is None:
            for name in ("S", "M"):
                if row["rule"] in ("current", name) or row["rule"].startswith(name):
                    verdict[name].append("undefined bound " + str(row))
    selection = choose(verdict)
    save_json(
        run / "decision.json",
        dict(
            historical=selection,
            production=False,
            failures=verdict,
            details=status,
            predictions=digest(run / "predictions.json"),
        ),
    )
    print("Historical screen:", selection)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
