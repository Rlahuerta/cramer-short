"""Assess historical decisions with fixed ledgers, direct ablations, and selection checks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import breadth_inputs as bi
from . import breadth_study as bs
from . import markov_calibration as mc
from . import switch_decision as sd
from . import switch_study as ss

VARIANTS = ("cap", "soft")
CONTROLS = ["state", "additive", "primary", "S"]


def apply(frame):
    # Reuse the frozen controller and its comparison machinery. Preserve original arms.
    names = [v + "_" + k for v in VARIANTS for k in CONTROLS]
    old = frame[[k for k in names if k in frame]].add_prefix("old_")
    f = frame.assign(
        prob_state=frame.A, prob_additive=frame.G, prob_primary=frame.F, effective_primary=frame.F
    )
    actions = ss.apply_policies(f)
    raw = ss.apply_policies(f.assign(prob_primary=f.F_full, prob_additive=f.G_full))
    keep = [v + "_" + m for v in VARIANTS for m in ["primary", "additive"]]
    result = pd.concat(
        [
            f.drop(columns=actions.columns, errors="ignore"),
            actions,
            old,
            raw[keep].add_prefix("full_"),
        ],
        axis=1,
    )
    audit_policy(result)
    return result


def audit_policy(f):
    for _, g in f[f.active].sort_values("clock").groupby(sd.LEDGER):
        for v in VARIANTS:
            s = g[v + "_primary"].to_numpy()
            diff = s - g.sell.to_numpy()
            lhs = diff @ (2 * g.F.to_numpy() - 1)
            if lhs + 1e-10 < 0.05 * diff.sum() ** 2 + 1e-12 * np.abs(diff).sum():
                raise ValueError("Non-telescoping policy costs")
            b = c = 0
            values = g[
                ["sell", "eligible", "F", "G", v + "_primary", v + "_additive", v + "_shared"]
            ]
            for i, ok, p, q, out, ref, shared in values.itertuples(index=False, name=None):
                cap = v == "cap"
                a, b = ss.decide(i, p, b, capped=cap) if ok else (i, b)
                h = ss.decide(i, p, c, capped=cap)[0] if ok else i
                r, c = ss.decide(i, q, c, capped=cap) if ok else (i, c)
                if (a, r, h) != (out, ref, shared):
                    raise ValueError("Mismatched policy or carried effect")


def contribution(t, left, right):
    return float(t.w @ ((left - right) * (1 - 2 * t.y)))


def change_support(t, left, right):
    mask = (left != right) & ((t.F - t.G).abs() > 1e-12) & t.e2
    return dict(distinct=int(mask.sum()), blocks=int(t.block[mask].nunique()))


def selection(t, rule):
    s = t[t[rule].eq(1)]

    def avg(x):
        return sd.ratio(s.w @ x, s.w.sum())

    row = dict(n=len(s), blocks=s.block.nunique(), rate=avg(1 - s.y), dates=s.date.nunique())
    for k in ("P", "A", "G", "F"):
        row["mean_" + k] = avg(s[k])
        row["brier_" + k] = avg((s[k] + s.y - 1) ** 2)
    row["error"] = row["mean_F"] - row["rate"]
    return row


def selected_gates(report, tag, rule, row):
    reason = "SELL support" if row["n"] < 100 or row["blocks"] < 10 else ""
    report.gate(tag, rule, "up", "predicted_surplus", 2 * row["mean_F"] - 1, missing=reason)
    report.gate(
        tag, rule, "observed", "selected_error", row["error"], 0.05, "abs<=", missing=reason
    )


def verdict(prior, gates):
    if prior != "continue":
        return prior
    return sd.verdict(gates)


def selected_rows(g, rule):
    rows = {
        "overall": g.active,
        "added": g.sell.eq(0),
        "retained": g.sell.eq(1),
        "repeated": g["repeat"],
        "blocked": g["reason_" + rule].eq("blocked"),
        "high": g.F > 0.5,
        "low": g.F <= 0.5,
        "supported": g.e2,
        "changed_vs_G": g[rule] != g[rule.replace("primary", "additive")],
    }
    for i in range(10):
        rows["band" + str(i)] = np.minimum(9, np.floor(g.F * 10)) == i
    return {k: selection(g[v], rule) for k, v in rows.items()}


def increment(report, f, ctx, v):
    rule, ref, h = [v + "_" + s for s in ("primary", "additive", "shared")]
    lane = ctx["lane"]
    a = sd.active(f, lane)
    area = f[a]
    report.gate(
        ctx,
        rule,
        ref,
        "earlier_hits" if ctx["period"] == sd.REPEAT else "total_hits",
        contribution(area, area[rule], area[ref]) / f.w.sum(),
    )
    if ctx["period"] != sd.MAIN:
        return
    for name, use in [("all", a & f.e2), ("sell", a & f.e2 & f.sell.eq(1))]:
        t = f[use]
        for k in [rule, h]:
            support = change_support(t, t[k], t[ref])
            gain = contribution(t, t[k], t[ref])
            missing = (
                "" if support["distinct"] >= 100 and support["blocks"] >= 10 else "change support"
            )
            if k == rule or name == "sell":
                report.gate(
                    dict(**ctx, mask=name),
                    k,
                    ref,
                    "increment",
                    gain / f.w.sum(),
                    missing=missing,
                    **support,
                )
        full = contribution(t, t[rule], t[ref])
        direct = contribution(t, t[h], t[ref])
        report.changes.append(
            dict(
                **ctx,
                mask=name,
                rule=rule,
                comparator=ref,
                gain=full / f.w.sum(),
                immediate=direct / f.w.sum(),
                carried=(full - direct) / f.w.sum(),
            )
        )
    masks = [("omit_" + key, ~f.family.eq(key).to_numpy()) for key in area.family.unique()]
    for label, keep in [*masks, *ss.deletions(f)]:
        t = f[a & keep]
        eligible = t[t.e2]
        n = int((t[rule] != t[ref]).sum())
        changes = int(((eligible.F - eligible.G).abs() > 1e-12).sum())
        info = dict(
            **ctx,
            mask=label,
            dates=t.date.nunique(),
            sessions=t.xnys.nunique(),
            blocks=t.block.nunique(),
            changes=n,
            score_changes=changes,
        )
        report.gate(
            info,
            rule,
            ref,
            "retained_gain",
            sd.ratio(contribution(t, t[rule], t[ref]), t.w.sum()),
            op=">=",
            missing="" if n else "no retained decisions differ",
        )
        delta = (eligible.F + eligible.y - 1) ** 2 - (eligible.G + eligible.y - 1) ** 2
        report.gate(
            info,
            rule,
            ref,
            "retained_brier",
            sd.ratio(eligible.w @ delta, eligible.w.sum()),
            op="<=",
            missing="" if changes else "no retained forecasts differ",
        )


def extra(report, f, period, lane):
    ctx = dict(period=period, lane=lane)
    g = f[sd.active(f, lane)]
    for v in VARIANTS:
        rule = v + "_primary"
        selections = selected_rows(g, rule)
        report.changes.extend(
            dict(**ctx, rule=rule, mask="selected_" + k, **row) for k, row in selections.items()
        )
        if period == sd.MAIN:
            selected_gates(report, ctx, rule, selections["overall"])
        if period in (sd.MAIN, sd.REPEAT):
            increment(report, f, ctx, v)
        for key in ["old_" + v + "_" + c for c in CONTROLS] + [
            "full_" + v + "_primary",
            "full_" + v + "_additive",
        ]:
            result = sd.metrics(f, f[key].to_numpy(), lane, "comparison")
            report.scores.append(dict(**ctx, mask="overall", rule=key, **result))
            if period == sd.MAIN and key.startswith("old_"):
                missing = "" if result["support"] else "comparator side support"
                report.gate(
                    ctx,
                    rule,
                    key,
                    "scheduled_hits",
                    contribution(g, g[rule], g[key]) / f.w.sum(),
                    missing=missing,
                )
                if v == "cap":
                    report.gate(
                        ctx,
                        rule,
                        key,
                        "exposure",
                        float(g.w @ (g[rule] - g[key]) / f.w.sum()),
                        0.01,
                        "abs<=",
                    )
    btc = f.ticker.eq("BTC-USD") & sd.active(f, lane)
    for label, mask in [
        ("first_use", f.breadth_first),
        ("age_le48", f.breadth_age <= 48),
        ("age_gt48", f.breadth_age > 48),
    ]:
        t = f[btc & mask]
        if len(t):
            for rule in ["current", "cap_additive", *sd.PRIMARY]:
                decision = t.sell if rule == "current" else t[rule]
                report.scores.append(
                    dict(
                        **ctx,
                        rule=rule,
                        mask="BTC_" + label,
                        **sd.metrics(t, decision.to_numpy(), lane, rule),
                    )
                )


def errors(f, period):
    days = pd.to_datetime(f.date)
    index = (days - days.min()).dt.days.to_numpy()
    for lane in sd.lanes(period):
        for rule in sd.PRIMARY:
            sold = sd.active(f, lane) & f[rule].eq(1)
            w = f.w.where(sold, 0.0)
            totals = [w, w * (f.F + f.y - 1).fillna(0.0), f.w * sd.active(f, lane), f.w]
            for key in ["A", "G", "P"]:
                totals.append(w * ((f.F + f.y - 1) ** 2 - (f[key] + f.y - 1) ** 2).fillna(0.0))
            daily = np.column_stack([np.bincount(index, weights=v) for v in totals])
            for length in (45, 90, 180):
                draws = np.vstack([daily.sum(axis=0), sd.block_draws(daily, length)]).T
                for metric, num, den in [
                    ("sell_error", 1, 0),
                    ("coverage", 2, 3),
                    ("sell_bs_A", 4, 0),
                    ("sell_bs_G", 5, 0),
                    ("sell_bs_P", 6, 0),
                ]:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        vec = draws[num] / draws[den]
                    sample = vec[1:][np.isfinite(vec[1:])]
                    lo, hi = np.quantile(sample, [0.025, 0.975]) if len(sample) else (None, None)
                    yield dict(
                        period=period,
                        lane=lane,
                        rule=rule,
                        comparator="selected",
                        metric=metric,
                        days=length,
                        value=vec[0],
                        lo=lo,
                        hi=hi,
                        undefined=len(vec) - len(sample) - 1,
                    )


def decide(run, trial):
    if trial not in ("first", "second"):
        raise ValueError("Invalid trial")
    folder = run / trial
    p2 = mc.stage(folder, "input")
    roots = bi.checked(run)
    if p2["parent"] != mc.digest(run / "preflight.json") or (folder / "actions.csv.gz").exists():
        raise ValueError("Different preflight or incomplete trial")
    limits = pd.read_csv(folder / "supply.csv")
    report = sd.Report()
    with pd.read_csv(
        folder / "probabilities.csv.gz", iterator=True, float_precision="round_trip"
    ) as reader:
        for name, _, f in bs.paired_inputs(*roots, run):
            print("Replaying", name, flush=True)
            if name != "anchors":
                probs = reader.get_chunk(len(f)).reset_index(drop=True)
                keys = ss.ID_COLS + ["e0", "e1", "e2", "effective_primary"]
                ss.require_equal(f[keys], probs[keys])
                f = apply(f.join(probs.drop(columns=keys)))
                report.peaks[name] = sd.audit(f)
                first = name == "earlier"
                f.to_csv(
                    folder / "actions.csv.gz",
                    index=False,
                    compression=mc.GZIP,
                    mode="x" if first else "a",
                    header=first,
                )
                for row in limits[limits.panel.eq(name)].itertuples():
                    mask = sd.active(f, row.lane)
                    if row.family != "overall":
                        mask = mask & f.family.eq(row.family).to_numpy()
                    t = f[mask]
                    actual = contribution(t, t.cap_primary, 0) / t.w.sum()
                    if actual > row.upper + 1e-12:
                        raise ValueError("Capped decisions exceed their envelope")
            for period, t in mc.periods(name, f):
                for lane in sd.lanes(period):
                    report.evaluate(t, period, lane)
                    if period != "anchored":
                        extra(report, t, period, lane)
                if period != "anchored":
                    report.intervals.extend(sd.paired(t, period))
                    report.intervals.extend(errors(t, period))
        if next(reader, None) is not None:
            raise ValueError("Unpaired forecast")
    if mc.stage(folder, "input") != p2:
        raise ValueError("Forecast evidence changed")
    bi.checked(run)
    for k in ["scores", "changes", "intervals"]:
        pd.DataFrame(getattr(report, k)).to_csv(folder / (k + ".csv"), index=False)
    outcome = verdict(p2["status"], report.gates)
    data = dict(
        status=outcome,
        retain_incumbent=True,
        p2=p2["status"],
        diagnostic=p2["status"] != "continue",
        parent=mc.digest(folder / "input.json"),
        gates=report.gates,
        max_abs_prefix=report.peaks,
        aliases=dict(primary="F", additive="G", state="A", shared="F at G balance"),
    )
    mc.write_stage(
        folder, "decision", data, ["scores.csv", "changes.csv", "intervals.csv", "actions.csv.gz"]
    )
    ss.seal(folder, sorted(p.name for p in folder.iterdir()))
    print(
        "Historical decision",
        outcome,
        "P2",
        p2["status"],
        "comparisons",
        len(report.gates),
        flush=True,
    )


if __name__ == "__main__":
    decide(Path(sys.argv[1]), sys.argv[2])
