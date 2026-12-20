"""One historical screen on verified, immutable switch decisions. No live changes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .decline_decision import metrics as archived_metrics
from .decline_decision import validate_signs
from .direction_study import block_draws, weights
from .long_history_inputs import digest

MAIN, REPEAT = "2021-25", "2018-20"
PRIMARY = ("soft_primary", "cap_primary")
BASIC = ["current", "up", "down"]
RANKS = "p q L M0 C V S R M".split()
LEDGER = ["ticker", "h", "shown"]
EPS = 1e-12


def rivals(rule):
    variant = rule.split("_")[0]
    guard = variant == "cap"
    return [
        *(variant + "_" + n for n in ["state", "additive", "S"]),
        *(("guard_" if guard else "rank_") + n for n in RANKS),
        "first" if guard else "blind",
    ]


def policies(f):
    inc = f.sell.to_numpy()
    rules = dict(current=inc, up=np.zeros(len(f)), down=np.ones(len(f)))
    if "blind" in f:
        names = ["lag1", "lag2", "direct", "positive"]
        for rule in PRIMARY:
            names.extend(
                [
                    rule,
                    *rivals(rule),
                    *(rule.replace("primary", n) for n in ["no_agree", "shared", "transition"]),
                ]
            )
        rules.update({name: f[name].to_numpy() for name in names})
    return rules


def ready(f, name):
    if name.startswith(("rank_", "guard_")):
        return f["ready_" + name.split("_")[1]]
    if name.endswith(("_S", "_transition")):
        return f.eligible & f["prob_" + name.split("_")[1]].notna()
    if name in ("lag1", "lag2"):
        return f.active
    if name.endswith("_no_agree"):
        return f.eligible & ~f.agree_S
    return f.eligible


def limit(name):
    if (
        name in ["current", "up", "down", "direct", "blind"]
        or name.startswith("rank_")
        or name.endswith("_shared")
    ):
        return None
    return 10 if name.startswith("soft_") else 2


def audit(f):
    """Check all zero-start paths before slicing any stress windows or deletion masks."""
    cells = f.groupby(LEDGER, sort=False).ngroup()
    if (f.clock.groupby(cells).diff() <= pd.Timedelta(0)).any():
        raise ValueError("Nonchronological ledger")
    validate_signs(f, np.where(f.active, f.sell, -1))
    if not f.blind[f.active].between(0, 1).all():
        raise ValueError("Invalid blind probability")
    if (f.eligible & ~f.active).any():
        raise ValueError("HOLD cannot be eligible")
    for arm in ["primary", "state", "additive"]:
        prob = f["prob_" + arm]
        if not prob[f.eligible].between(0, 1).all():
            raise ValueError(f"{arm}: invalid fitted probability")
    peaks = {}
    for name, decisions in policies(f).items():
        if name in BASIC + ["blind"]:
            continue
        if not (np.isin(decisions[f.active], [0, 1]).all() and (decisions[~f.active] == -1).all()):
            raise ValueError(f"{name}: altered active or HOLD mask")
        step = pd.Series(np.where(f.active, decisions - f.sell.to_numpy(), 0), index=f.index)
        if (step.ne(0) & ~ready(f, name)).any():
            raise ValueError(f"{name}: changed on fallback")
        cap = limit(name)
        if cap is None:
            continue
        balance = step.groupby(cells).cumsum()
        peaks[name] = int(balance.abs().max())
        if peaks[name] > cap:
            raise ValueError(f"{name}: prefix outside ±{cap}")
        if "before_" + name in f:
            for field, expected in [("before_", balance - step), ("after_", balance)]:
                if not np.array_equal(f.loc[f.active, field + name], expected[f.active]):
                    raise ValueError(f"{name}: inconsistent balance trace")
    return peaks


def certificate(f, name, lane):
    """Maximum downward and upward SELL-rate drift on this complete set of ledgers."""
    if name == "current":
        return 0.0, 0.0
    use = f.active & ready(f, name)
    if lane == "shown":
        use &= f.shown
    cells = f.groupby(LEDGER, sort=False).ngroup().to_numpy()
    w = f.w.to_numpy()
    first = np.unique(cells, return_index=True)[1]

    def bound(bit):
        counts = np.bincount(cells[use & f.sell.eq(bit)], minlength=len(first))
        return float(w[first] @ np.minimum(counts, limit(name)) / w.sum())

    return bound(1), bound(0)


def ratio(num, den):
    return float(num / den) if den > 0 else np.nan


def active(f, lane):
    return (f.active & f.shown if lane == "shown" else f.active).to_numpy()


def metrics(f, decision, lane, rule="cap_primary"):
    """Match the archived schedule, except recall now conditions on active non-rises."""
    out = archived_metrics(f, decision, lane == "shown")
    a = active(f, lane)
    w = f.w.to_numpy()
    s = np.where(a, decision, 0.0)
    d = 1 - f.y.to_numpy()
    severe = (f.ret <= -0.05).to_numpy()
    block = f.block.to_numpy()
    sell = s == 1
    buy = a & (s == 0)
    loss = sell & severe
    out.update(
        recall=ratio(w @ (s * d), w @ (a * d)),
        false_severe=s @ ~severe,
        start=f.date.min(),
        end=f.date.max(),
        dates=f.date[a].nunique(),
        sell_blocks=np.unique(block[sell]).size,
        buy_blocks=np.unique(block[buy]).size,
        severe_hit_dates=f.date[loss].nunique(),
        severe_hit_blocks=np.unique(block[loss]).size,
        W=w.sum(),
        active_weight=w @ a,
        hits=float(s @ d + (a - s) @ (1 - d)),
        net_vs_up=float(s @ (2 * d - 1)),
        nonrise_weight=w @ (a * d),
        severe_weight=w @ severe,
    )
    if rule == "blind":
        # Expected values are fractional. No side support or actual-change counts.
        for key in [
            "support",
            "changed",
            "change_blocks",
            "buy_blocks",
            "sell_blocks",
            "severe_hit_dates",
            "severe_hit_blocks",
        ]:
            out.pop(key)
    prob = "prob_" + rule.split("_")[-1]
    if prob in f:
        ok = a & f.eligible.to_numpy() & f[prob].notna().to_numpy()
        delta = np.where(ok, (f[prob] - d) ** 2 - (1 - f.p - d) ** 2, 0.0)
        out.update(
            eligible=int(ok.sum()),
            eligibility=ratio(w @ ok, w @ a),
            brier_delta=ratio(w @ delta, w @ ok),
            brier_full_delta=ratio(w @ delta, w @ a),
        )
        if prob == "prob_primary":
            delta = np.where(ok, (f[prob] - d) ** 2 - (f.prob_additive - d) ** 2, 0.0)
            out["brier_vs_additive"] = ratio(w @ delta, w @ ok)
    return out


def verdict(gates):
    if any(g["status"] == "fail" for g in gates):
        return "stop"
    if not gates or any(g["status"] == "unsupported" for g in gates):
        return "inconclusive"
    return "eligible_for_product_replay"


def sample(f, lane, use=None):
    a = active(f, lane)
    if use is not None:
        a = a & use
    dates = f.date[a]
    return dict(
        n=len(f),
        calls=int(a.sum()),
        dates=dates.nunique(),
        start=dates.min() if a.any() else None,
        end=dates.max() if a.any() else None,
    )


def changes(f, lane, left, right, use=None):
    select = active(f, lane) & f.eligible.to_numpy() & (left != right)
    if use is not None:
        select &= use
    return dict(
        changes=int(select.sum()),
        change_blocks=f.block[select].nunique(),
        change_dates=f.date[select].nunique(),
    )


def sides(row):
    return dict(
        buys=int(row["calls"] - row["sells"]),
        sells=int(row["sells"]),
        buy_blocks=int(row["buy_blocks"]),
        sell_blocks=int(row["sell_blocks"]),
    )


class Report:
    def __init__(self):
        self.gates, self.scores, self.changes, self.intervals = [], [], [], []
        self.peaks = {}

    def gate(
        self,
        context,
        rule,
        comparator,
        metric,
        value,
        threshold=0.0,
        op=">",
        *,
        missing="",
        **evidence,
    ):
        distance = {"<=": threshold - value, "abs<=": threshold - abs(value)}.get(
            op, value - threshold
        )
        if not np.isfinite(value):
            missing = "undefined denominator"
            value = distance = None
        passed = not missing and (distance > EPS if op == ">" else distance >= -EPS)
        self.gates.append(
            dict(
                **context,
                rule=rule,
                comparator=comparator,
                metric=metric,
                value=value,
                threshold=threshold,
                op=op,
                distance=distance,
                status="unsupported" if missing else "pass" if passed else "fail",
                reason=missing or ("met" if passed else "outside margin"),
                **evidence,
            )
        )

    def exposure(self, f, info, scores):
        names = ["current", *PRIMARY]
        if info["period"] == MAIN:
            names += rivals("cap_primary")
        bounds = {r: certificate(f, r, info["lane"]) for r in names}
        for r, (lo, hi) in bounds.items():
            scores[r].update(max_decrease=lo, max_increase=hi)
        for rule in PRIMARY:
            for rival in names[3:] + ["current"] if rule == "cap_primary" else ["current"]:
                delta = scores[rule]["sell_rate"] - scores[rival]["sell_rate"]
                lo, hi = bounds[rule][0] + bounds[rival][1], bounds[rule][1] + bounds[rival][0]
                if not -lo - EPS <= delta <= hi + EPS:
                    raise ValueError(f"{rule} vs {rival}: drift outside schedule certificate")
                self.gate(
                    info,
                    rule,
                    rival,
                    "exposure",
                    delta,
                    0.01,
                    "abs<=",
                    max_decrease=lo,
                    max_increase=hi,
                    certified=max(lo, hi) <= 0.01 + EPS,
                )

    def evaluate(self, f, period, lane):
        """One population. No decisions or weights change when filtering this window."""
        rules = policies(f)
        era = period in (MAIN, REPEAT)
        context = dict(period=period, lane=lane)
        core = BASIC if period == "anchored" else [*BASIC, *PRIMARY]

        def group(mask, select=None, names=None):
            data = f if select is None else f.loc[select]
            records = {}
            if data.empty or (lane == "shown" and not data.shown.any()):
                self.scores.append(dict(**context, mask=mask, rule="N/A", n=len(data)))
                return records
            for name in names or rules:
                sign = rules[name] if select is None else rules[name][select]
                row = dict(**context, mask=mask, rule=name, **metrics(data, sign, lane, name))
                self.scores.append(row)
                records[name] = row
            return records

        overall = group("overall", names=None if era else core)
        if period == "anchored":
            return
        if not overall:
            raise ValueError("Missing mandatory population")
        if "reason_cap_primary" in f:
            self.flow(f, context)
        info = dict(**context, mask="overall", **sample(f, lane))
        if not era:
            for rule in PRIMARY:
                evidence = changes(f, lane, rules[rule], rules["current"])
                pct = overall[rule]["eligibility"]
                missing = (
                    "<100 changes"
                    if evidence["changes"] < 100
                    else "eligibility <50%"
                    if not pct >= 0.5 - EPS
                    else ""
                )
                for k in ("accuracy", "severe_recall"):
                    self.gate(
                        info,
                        rule,
                        "current",
                        k,
                        overall[rule][k] - overall["current"][k],
                        op=">=",
                        missing=missing,
                        eligibility=pct if np.isfinite(pct) else None,
                        **evidence,
                    )
            if period == "2022":
                group("BTC-USD", f.ticker.eq("BTC-USD").to_numpy(), core)
            if period == "2026":
                for q in sorted(f.clock.dt.quarter.unique()):
                    group(f"utc_q{q}", f.clock.dt.quarter.eq(q).to_numpy(), core)
                    for ticker in sorted(f.ticker.unique()):
                        group(
                            f"{ticker}_utc_q{q}",
                            (f.ticker.eq(ticker) & f.clock.dt.quarter.eq(q)).to_numpy(),
                            core,
                        )
            return

        self.exposure(f, info, overall)
        for rule in PRIMARY:
            for rival in BASIC + (["lag1", "lag2", *rivals(rule)] if period == MAIN else []):
                check_side = rival not in ("lag1", "lag2", "up", "down", "blind")
                candidate, other = overall[rule], overall[rival]
                evidence = dict(sides=sides(candidate))
                missing = "" if candidate["support"] else "primary side support"
                if check_side:
                    evidence["other_sides"] = sides(other)
                    if not other["support"]:
                        missing = "comparator side support"
                if rival == "first":
                    evidence.update(changes(f, lane, rules[rule], rules[rival]))
                    if evidence["changes"] < 100 or evidence["change_blocks"] < 10:
                        missing = "first-eligible change support"
                minimum = period == MAIN and rival == "current"
                self.gate(
                    info,
                    rule,
                    rival,
                    "scheduled_hits",
                    candidate["scheduled_hits"] - other["scheduled_hits"],
                    0.005 if minimum else 0.0,
                    ">=" if minimum else ">",
                    missing=missing,
                    **evidence,
                )

        families = {}
        for family in sorted(f.family.unique()):
            select = f.family.eq(family).to_numpy()
            mask = "family_" + family
            scores = group(mask, select)
            if not scores:
                continue
            data = f.loc[select]
            sub = dict(**context, mask=mask, **sample(data, lane))
            self.exposure(data, sub, scores)
            if not sub["calls"]:
                continue
            families[family] = scores
            if period == MAIN:
                for rule in PRIMARY:
                    counts = changes(data, lane, rules[rule][select], rules["current"][select])
                    for ref in ["current", "up"]:
                        missing = "" if scores[rule]["support"] else "primary side support"
                        if ref == "current" and not scores[ref]["support"]:
                            missing = "incumbent side support"
                        if ref == "current" and (
                            counts["changes"] < 100 or counts["change_blocks"] < 10
                        ):
                            missing = "family change support"
                        self.gate(
                            sub,
                            rule,
                            ref,
                            "accuracy",
                            scores[rule]["accuracy"] - scores[ref]["accuracy"],
                            op=">=",
                            missing=missing,
                            sides=sides(scores[rule]),
                            incumbent_sides=sides(scores["current"]),
                            **counts,
                        )

        flat = group("flat5", f.flat5.to_numpy())
        group("quiet5", (f.h.eq(5) & f.quiet).to_numpy())
        for bit, side in [(0, "buy"), (1, "sell")]:
            group("current_" + side, (f.active & f.sell.eq(bit)).to_numpy(), core)
        if period == MAIN:
            for label, rows, select in [("overall", overall, None), ("flat5", flat, f.flat5)]:
                data = f if select is None else f.loc[select]
                sub = dict(**context, mask=label, **sample(data, lane))
                val = rows.get(PRIMARY[0], {}).get("brier_delta", np.nan)
                self.gate(
                    sub,
                    "prob_primary",
                    "1-p",
                    "brier_delta",
                    val,
                    0.001,
                    "<=",
                    eligible=int((active(data, lane) & data.eligible).sum()),
                )
                for rule in PRIMARY:
                    a, b = rows.get(rule, {}), rows.get("current", {})
                    self.gate(
                        sub,
                        rule,
                        "current",
                        "recall",
                        a.get("recall", np.nan) - b.get("recall", np.nan),
                        op=">" if label == "flat5" else ">=",
                    )
                    if label == "overall":
                        for k in ["precision", "buy_precision"]:
                            self.gate(
                                sub,
                                rule,
                                "absolute",
                                k,
                                a[k],
                                0.5,
                                missing="" if a["support"] else "primary side support",
                            )
                        self.gate(
                            sub,
                            rule,
                            "current",
                            "precision",
                            a["precision"] - b["precision"],
                            missing="" if a["support"] and b["support"] else "side support",
                        )
                        self.gate(
                            sub,
                            rule,
                            "current",
                            "severe_recall",
                            a["severe_recall"] - b["severe_recall"],
                            op=">=",
                        )
            self.influence(f, info, rules, families)
        self.attribution(f, context, rules)
        self.diagnostics(f, context, rules, group)

    def influence(self, f, info, rules, families):
        from .switch_study import deletions

        a = active(f, info["lane"])
        w = f.w.to_numpy()
        sign = 1 - 2 * f.y.to_numpy()
        for rule in PRIMARY:
            for ref in ["current", "up"]:
                mean = np.mean(
                    [s[rule]["accuracy"] - s[ref]["accuracy"] for s in families.values()]
                )
                self.gate(
                    {**info, "mask": "equal_family"},
                    rule,
                    ref,
                    "accuracy",
                    float(mean),
                    families=list(families),
                )

        def retained():
            for family in families:
                yield "without_" + family, f.family.ne(family).to_numpy()
            yield from deletions(f)

        for label, keep in retained():
            use = a & keep
            sample_info = {
                **info,
                **sample(f, info["lane"], keep),
                "mask": label,
                "n": int(keep.sum()),
            }
            for rule in PRIMARY:
                for ref in ["current", "up"]:
                    gains = (rules[rule] - rules[ref]) * sign
                    delta = ratio(w @ (use * gains), w @ use)
                    self.gate(sample_info, rule, ref, "accuracy", delta, W=float(w @ keep))

    def attribution(self, f, context, rules):
        lane = context["lane"]
        a = active(f, lane)
        w = f.w.to_numpy()
        sign = 1 - 2 * f.y.to_numpy()
        for rule in PRIMARY:
            for label, ref, mask in [
                ("agreement", "current", f.eligible & f.ready_S & f.rank_S.eq(f.sell)),
                ("eligible", rule.replace("primary", "additive"), f.eligible),
            ]:
                use = a & mask.to_numpy()
                delta = (rules[rule] - rules[ref]) * sign
                counts = changes(f, lane, rules[rule], rules[ref], use)
                subtotal = float(w @ (delta * use) / w.sum())
                evidence = dict(**context, mask=label, **sample(f, lane, use))
                self.changes.append(
                    {
                        **evidence,
                        **counts,
                        "rule": rule,
                        "comparator": ref,
                        "gain": subtotal,
                        "net_hits": int(delta[use].sum()),
                    }
                )
                if context["period"] == MAIN:
                    ok = counts["changes"] >= 100 and counts["change_blocks"] >= 10
                    self.gate(
                        evidence,
                        rule,
                        ref,
                        "scheduled_hits",
                        subtotal,
                        missing="" if ok else "change support",
                        **counts,
                    )

    def flow(self, f, context):
        """Reconcile realized and forgone local proposals on each policy's own path."""
        a = active(f, context["lane"])
        base = f.sell.to_numpy()
        d = 1 - 2 * f.y.to_numpy()
        gain = f.gain_primary.to_numpy()
        false = f.ret.gt(-0.05).to_numpy()
        w = f.w.to_numpy()
        for rule in [*PRIMARY, "positive", "first", "direct"]:
            decisions = f[rule].to_numpy()
            proposed = (
                f["proposal_" + rule].to_numpy()
                if rule in [*PRIMARY, "positive"]
                else f.direct.to_numpy()
            )
            changed = decisions != base
            blocked = f["reason_" + rule].eq("blocked").to_numpy()
            if (
                (a & ((proposed != base) != (changed | blocked))).any()
                or (a & changed & blocked).any()
                or (a & changed & ~f["reason_" + rule].eq("accepted").to_numpy()).any()
            ):
                raise ValueError(f"{rule}: inconsistent proposal trace")
            rows = []
            for side, direction in [(0, "BUY_to_SELL"), (1, "SELL_to_BUY")]:
                for kind, subset in [
                    ("positive", changed & (gain > EPS)),
                    ("credit", changed & (gain <= EPS)),
                    ("blocked", blocked),
                ]:
                    use = a & (base == side) & subset
                    step = decisions[use] - base[use]
                    proposal = proposed[use] - base[use]
                    rows.append(
                        dict(
                            **context,
                            mask="overall",
                            rule=rule,
                            comparator="current",
                            direction=direction,
                            kind=kind,
                            count=int(use.sum()),
                            dates=f.date[use].nunique(),
                            blocks=f.block[use].nunique(),
                            sell_delta=int(step.sum()),
                            false_severe_delta=int(step[false[use]].sum()),
                            net_hits=int((step * d[use]).sum()),
                            proposal_hits=int((proposal * d[use]).sum()),
                            gain=float(w[use] @ (step * d[use]) / w.sum()),
                            expected_gain=float(gain[use].sum()),
                        )
                    )
            total = a * (decisions - base)
            if (
                sum(r["net_hits"] for r in rows) != (total * d).sum()
                or sum(r["sell_delta"] for r in rows) != total.sum()
                or sum(r["false_severe_delta"] for r in rows) != total[false].sum()
                or sum(r["proposal_hits"] for r in rows) != (a * (proposed - base) * d).sum()
            ):
                raise ValueError(f"{rule}: unreconciled changes")
            self.changes.extend(rows)

    def diagnostics(self, f, context, rules, group):
        lane = context["lane"]
        a = active(f, lane)
        core = ["current", "up", *PRIMARY]
        for ticker in ("GLD", "IAU"):
            group(ticker, f.ticker.eq(ticker).to_numpy(), core)
            group("without_" + ticker, f.ticker.ne(ticker).to_numpy(), core)
        for (family, year), idx in f.groupby(["family", "year"]).indices.items():
            group(f"{family}_{year}", idx, core)
        for h in sorted(f.h.unique()):
            for j in range(h):
                group(f"h{h}_offset{j}", (f.h.eq(h) & f.offset.eq(j)).to_numpy(), core)

        # The hindsight diagnostics use the eventual incumbent quota within each ledger.
        pool = f.loc[f.eligible, LEDGER + ["date", "sell", "prob_primary"]]
        date = pd.to_datetime(pool.date)
        for label, unit in [("era", None), ("year", "Y"), ("quarter", "Q"), ("month", "M")]:
            keys = LEDGER if not unit else [*LEDGER, date.dt.to_period(unit)]
            groups = pool.groupby(keys, sort=False)
            k = groups.sell.transform("sum")
            rank = groups.prob_primary.rank(ascending=False, method="first")
            sign = f.sell.to_numpy().copy()
            sign[f.eligible] = rank <= k
            self.scores.append(
                dict(
                    **context,
                    mask="overall",
                    rule="hindsight_" + label,
                    **metrics(f, sign, lane, "hindsight"),
                )
            )

        # Redistribute each cell's observed SELL count uniformly across its active dates.
        g = f.loc[a, LEDGER + ["date", "y", "family", "year"]]
        groups = [g[k] for k in LEDGER] + [g.date.str[:7]]
        for name in ["current", *PRIMARY, "rank_S", "guard_S"]:
            sells = pd.Series(rules[name][a], index=g.index)
            mix = sells.groupby(groups, sort=False).transform("mean") * (1 - 2 * g.y)
            for row in self.scores:
                if row["period"] != context["period"] or row["lane"] != lane or row["rule"] != name:
                    continue
                mask = row["mask"]
                if mask == "overall":
                    month = mix.sum()
                elif mask.startswith("family_"):
                    month = mix[g.family.eq(mask[7:])].sum()
                elif mask[-4:].isdigit() and mask[:-5] in f.family.unique():
                    month = mix[g.family.eq(mask[:-5]) & g.year.eq(int(mask[-4:]))].sum()
                else:
                    continue
                row.update(month_mix=month, within_month=row["net_vs_up"] - month)

    def write(self, folder):
        files = ["scores.csv", "changes.csv", "intervals.csv"]
        if any((folder / name).exists() for name in [*files, "decision.json"]):
            raise FileExistsError("Use fresh trial outputs")
        result = dict(
            status=verdict(self.gates),
            retain_incumbent=True,
            gates=self.gates,
            max_abs_prefix=self.peaks,
            inputs=digest(folder / "hashes.json"),
        )
        for name, rows in zip(files, [self.scores, self.changes, self.intervals], strict=True):
            pd.DataFrame(rows).to_csv(folder / name, mode="x", index=False)
        result["outputs"] = {name: digest(folder / name) for name in files}
        with (folder / "decision.json").open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")


def lanes(period):
    return ["internal"] if period in ("2002-15", "2008") else ["internal", "shown"]


def paired(f, period):
    """Circular resampling of joint daily score totals, including empty calendar days."""
    dates = pd.to_datetime(f.date)
    day = (dates - dates.min()).dt.days.to_numpy()
    rules = policies(f)
    d = 1 - f.y.to_numpy()
    w = f.w.to_numpy()
    severe = (f.ret <= -0.05).to_numpy()
    flat = f.flat5.to_numpy()
    daily = {}

    def add(key, values):
        daily[lane, key] = np.bincount(day, weights=w * values)

    for lane in lanes(period):
        a = active(f, lane)
        add("schedule", 1.0)
        add("active", a)
        add("nonrise", a * d)
        add("severe", severe)
        add("flat", a * d * flat)
        ok = a & f.eligible.to_numpy()
        agree = ok & f.ready_S.to_numpy() & f.rank_S.eq(f.sell).to_numpy()
        for name, decision in rules.items():
            if period not in (MAIN, REPEAT) and name not in ("current", *PRIMARY):
                continue
            sell = np.where(a, decision, 0.0)
            add(name, sell * d + (a - sell) * (1 - d))
            if name in ["current", *PRIMARY]:
                add(name + "_sell", sell)
                add(name + "_correct", sell * d)
                add(name + "_severe", sell * severe)
                add(name + "_flat", sell * d * flat)
            if name in PRIMARY:
                add(name + "_agree", agree * (sell - rules["current"]) * (2 * d - 1))
                add(
                    name + "_increment",
                    ok * (sell - rules[name.replace("primary", "additive")]) * (2 * d - 1),
                )
        for label, select in [("eligible", ok), ("flat5", ok & flat)]:
            add(label, select)
            for ref, prob in [("1-p", 1 - f.p), ("additive", f.prob_additive)]:
                delta = (f.prob_primary - d) ** 2 - (prob - d) ** 2
                add(label + ref, np.where(select, delta, 0.0))

    def measures(u):
        for name in ("current", *PRIMARY):
            sells, correct = u[name + "_sell"], u[name + "_correct"]
            yield name, "absolute", "accuracy", u[name] / u["active"]
            yield name, "absolute", "precision", correct / sells
            yield name, "absolute", "buy_precision", (u[name] - correct) / (u["active"] - sells)
            if name == "current":
                continue
            for other in rules if period in (MAIN, REPEAT) else ["current"]:
                if other == name:
                    continue
                gap = u[name] - u[other]
                yield name, other, "scheduled_hits", gap / u["schedule"]
                yield name, other, "accuracy", gap / u["active"]
            yield (
                name,
                "current",
                "precision",
                correct / sells - u["current_correct"] / u["current_sell"],
            )
            yield name, "current", "recall", (correct - u["current_correct"]) / u["nonrise"]
            yield (
                name,
                "current",
                "flat5_recall",
                (u[name + "_flat"] - u["current_flat"]) / u["flat"],
            )
            yield (
                name,
                "current",
                "severe_recall",
                (u[name + "_severe"] - u["current_severe"]) / u["severe"],
            )
            yield name, "current", "agreement", u[name + "_agree"] / u["schedule"]
            yield (
                name,
                name.replace("primary", "additive"),
                "increment",
                u[name + "_increment"] / u["schedule"],
            )
        for label in ["eligible", "flat5"]:
            for ref in ["1-p", "additive"]:
                yield "prob_primary", ref, label + "_brier", u[label + ref] / u[label]

    matrix = np.column_stack(list(daily.values()))
    for length in (45, 90, 180):
        draws = np.vstack([matrix.sum(axis=0), block_draws(matrix, length, reps=10000, seed=1374)])
        for lane in lanes(period):
            data = {k: v for (pop, k), v in zip(daily, draws.T, strict=True) if pop == lane}
            with np.errstate(divide="ignore", invalid="ignore"):
                for name, ref, metric, vec in measures(data):
                    sample = vec[1:][np.isfinite(vec[1:])]
                    lo, hi = np.quantile(sample, [0.025, 0.975]) if len(sample) else (None, None)
                    yield dict(
                        period=period,
                        lane=lane,
                        rule=name,
                        comparator=ref,
                        metric=metric,
                        days=length,
                        value=vec[0] if np.isfinite(vec[0]) else None,
                        lo=lo,
                        hi=hi,
                        undefined=len(vec) - 1 - len(sample),
                    )


def main(run, trial):
    from .switch_study import verified_actions

    periods = dict(
        earlier=[REPEAT],
        history=[MAIN, "2022"],
        sector=["2002-15", "2008"],
        stress=["2026"],
        anchors=["anchored"],
    )
    report = Report()
    for panel, frame in verified_actions(run, trial):
        if panel != "anchors":
            report.peaks[panel] = audit(frame)
        for period in periods.pop(panel):
            print("Scoring", period, flush=True)
            data = frame
            if period in ("2008", "2022"):
                data = frame[frame.year.eq(int(period))].reset_index(drop=True)
                data["w"] = weights(data)
                dates = pd.to_datetime(data.date)
                data["block"] = (dates - dates.min()).dt.days // 90
            for lane in lanes(period):
                report.evaluate(data, period, lane)
            if period != "anchored":
                report.intervals.extend(paired(data, period))
    if periods:
        raise ValueError("Missing evaluation panels")
    report.write(run / trial)
    print("Historical decision", verdict(report.gates), len(report.gates), "gates", flush=True)


if __name__ == "__main__":
    _, root, replay = sys.argv
    main(Path(root), replay)
