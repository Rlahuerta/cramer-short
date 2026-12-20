"""Frozen offline test of conditional BUY/SELL corrections. Never writes live state."""

import platform
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd

from . import decline_decision, decline_inputs, decline_study
from .decline_study import save_json
from .direction_study import weights as cell_weights
from .long_history_inputs import digest, read

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/markov-gold-exposure-plan.md"
ARCHIVE = "c3c2197cbf48c699ab70d08b188e1c1d1a2a6f5ba0a7430ad6e3ad50142cf1fa"
PREDICTIONS = "b3584c35c70e87cc33c1de61a2d11ce13ddfabe80d92f83ace95a7336bd773ef"
START = {"earlier": 2018, "history": 2021, "sector": 2002, "stress": 2026}
SOURCES = {
    "earlier": ["earlier"],
    "history": ["earlier", "history"],
    "sector": ["sector"],
    "stress": ["history", "stress"],
}
KEYS = ["panel", "ticker", "h", "date"]
ID_COLS = [*KEYS, "settle", "snapshot"]
TRAIN_COLS = "panel ticker family h date clock maturity snapshot y active sell repeat p T0 J q L logh z1 z5 z20 dd vol_ratio neg flat5".split()


def verify_legacy(base):
    if digest(base / "SHA256SUMS") != ARCHIVE:
        raise ValueError("Unrecognized archive")
    if len(decline_study.verify_archive(base)) != 267:
        raise ValueError("Incomplete archive")
    study = base / "study"
    if digest(study / "predictions.json") != PREDICTIONS:
        raise ValueError("Wrong predictions")
    protocol = decline_study.check_run(study)
    if protocol["archive"] != digest(base / "archive/SHA256SUMS"):
        raise ValueError("Wrong upstream study")
    decline_decision.validate_outputs(study)
    decline_inputs.prepare(study, False)
    return decline_study.source_panels(base / "archive")


def load_predictions(base, panel):
    return pd.read_csv(
        base / "study" / f"{panel}-predictions.csv.gz",
        low_memory=False,
        parse_dates=["clock", "maturity"],
        float_precision="round_trip",
    )


def require_equal(expected, actual):
    try:
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True),
            actual.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            atol=1e-14,
            rtol=1e-14,
        )
    except AssertionError as err:
        raise ValueError("Unpaired archived observations") from err


def validate_rows(source, frame):
    require_equal(source.sort_values(KEYS), frame[source.columns])
    active = frame.active
    if (
        frame.duplicated(KEYS).any()
        or frame.duplicated(["panel", "snapshot"]).any()
        or not (frame.maturity > frame.clock).all()
        or not np.array_equal(frame.y, frame.realized > frame.spot)
        or not frame[["p", "T0"]].apply(lambda col: col.between(0, 1).all()).all()
    ):
        raise ValueError("Invalid origin, probability or settlement")
    previous = frame.groupby(KEYS[:-1], sort=False).sell.shift()
    if not frame["repeat"].equals(frame.sell.eq(1) & previous.eq(1)):
        raise ValueError("Incorrect previous scheduled action")
    if "J" in frame:
        observed = frame.J.notna()
        if not np.allclose(frame.J[observed], (frame.T0 - frame.p)[observed], atol=1e-14, rtol=0):
            raise ValueError("Invalid transition contrast")
    features = frame.columns.intersection("logh q L vol_ratio z1 z5 z20 dd neg flat5".split())
    if not np.isfinite(frame.loc[active, features].to_numpy(float)).all():
        raise ValueError("Missing or nonfinite price feature")
    for arm in decline_study.RULES:
        if "ready_" + arm not in frame:
            continue
        ready = frame["ready_" + arm]
        available = frame[arm].between(0, 1)
        if (
            (frame[arm].notna() & ~available).any()
            or (ready & (~active | ~available | frame["cut_" + arm].isna())).any()
            or (active & ~ready & frame["rank_" + arm].ne(frame.sell)).any()
        ):
            raise ValueError("Invalid archived control: " + arm)
    decline_decision.validate_signs(frame, np.where(active, frame.sell, -1))


def check_anchors(stress, anchors):
    common = ["ticker", "h", "date", "settle", "spot", "realized", "y", "clock", "maturity"]
    require_equal(stress[common], anchors[common])


def quarter_start(clock):
    return clock.dt.tz_localize(None).dt.to_period("Q").dt.start_time.dt.tz_localize("UTC")


def training_window(pool, q):
    left = q - pd.DateOffset(months=36)
    train = pool[pool.active & pool.clock.ge(left) & pool.clock.lt(q) & pool.maturity.lt(q)]
    counts = [train.loc[train[k].eq(v), "date"].nunique() for k in ("sell", "y") for v in (0, 1)]
    return train, train.date.nunique() >= 252 and min(counts) >= 30


def fold_windows(panel, pool):
    # Output test indices are the original panel positions, even across a history bridge.
    for _, family in pool[pool.panel.isin(SOURCES[panel])].groupby("family"):
        test = family[family.panel.eq(panel) & (family.year >= START[panel]) & family.active]
        for q, part in test.groupby(quarter_start(test.clock)):
            train, ready = training_window(family, q)
            yield q, train, part, ready


def hash_rows(frame):
    return sha256("".join(frame.snapshot).encode()).hexdigest()


def check_old_fits(pool, logs):
    """The old annual training contract differs from the new quarterly one."""
    active = pool[pool.active].sort_values(["ticker", "h", "date"])
    groups = {fam: g for fam, g in active.groupby("family")}
    for log in logs:
        f = groups[log["family"]]
        block = log["block"]
        if block == "baseline":
            f = f[f.full]
        else:
            f = f.dropna(subset=["x", "stale"] if block == "lagged" else ["x"])
        panel, year = log["panel"], log["year"]
        train = decline_study.training(f, panel, year)
        if (
            len(train) != log["train"]
            or hash_rows(train) != log["digest"]
            or ((f.panel == panel) & (f.year == year)).sum() != log["score"]
        ):
            raise ValueError("Archived training digest or coverage mismatch")


def check_reference(f):
    decline_study.reference_totals(f)
    active = f[f.active]
    shown = active[active.shown]
    d = 1 - 2 * shown.y
    gold = shown[(shown.family == "gold") & (shown.year == 2023)]
    spring = gold[gold.date.between("2023-04-01", "2023-05-31")]
    group = ["ticker", "h"]
    prior = shown[(shown.family == "gold") & (shown.date < "2023-04-01")]
    balance = (prior.guard_S - prior.sell).groupby([prior.ticker, prior.h]).sum()
    expected = gold.rank_S.groupby([gold[k] for k in group] + [gold.date.str[:7]]).transform("mean")
    within = (gold.rank_S - expected) @ (1 - 2 * gold.y)
    counts = (
        shown.rank_S.sum(),
        shown.forced_S.sum(),
        shown.rank_S @ d,
        shown.guard_S @ d,
        gold.rank_S @ (1 - 2 * gold.y),
        len(balance),
        spring.sell.sum() + (2 - balance).sum(),
        spring.guard_S.sum(),
        spring.rank_S.sum(),
    )
    if counts != (4555, 5638, 165, -871, 430, 18, 3, 0, 490) or not np.isclose(
        within, 262.511564, atol=1e-6, rtol=0
    ):
        raise ValueError("Reference decomposition mismatch")
    decision, forced = decline_study.guard(active, active.rank_S.to_numpy())
    if not np.array_equal(decision, active.guard_S) or not np.array_equal(forced, active.forced_S):
        raise ValueError("Reference guard mismatch")
    return dict(within_month=within, shown_hits=165, guard_hits=-871, gold_2023_hits=430)


def evaluation(panel, frame):
    f = frame[frame.year >= START.get(panel, 2026)].reset_index(drop=True).copy()
    f["w"] = cell_weights(f)
    days = pd.to_datetime(f.date)
    f["block"] = (days - days.min()).dt.days // 90
    return f


def prepare_panel(panel, frame, history, score):
    """Train and evaluate on separate masks. Keep the current panel's original index first."""
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Expected positional panel index")
    cols = TRAIN_COLS + ["year"]
    pool = pd.concat(
        [frame[cols], *[history[k][cols] for k in SOURCES[panel] if k != panel]], ignore_index=True
    )
    pool["position"] = pool.groupby("panel", sort=False).cumcount()
    ready = np.zeros(len(frame), bool)
    probabilities = pd.DataFrame(
        np.nan, index=frame.index, columns=["prob_" + k for k in SWITCH_MODELS]
    )
    logs = []
    for q, train, test, eligible in fold_windows(panel, pool):
        cells = train.groupby(["ticker", "h"])
        log = dict(
            panel=panel,
            quarter=str(q),
            family=test.family.iat[0],
            train=len(train),
            dates=train.date.nunique(),
            sell_dates=train.loc[train.sell == 1, "date"].nunique(),
            buy_dates=train.loc[train.sell == 0, "date"].nunique(),
            down_dates=train.loc[train.y == 0, "date"].nunique(),
            rise_dates=train.loc[train.y == 1, "date"].nunique(),
            n=len(test),
            shown=int(frame.loc[test.index, "shown"].sum()) if "shown" in frame else 0,
            last=str(train.maturity.max()),
            digest=hash_rows(train),
            test_digest=hash_rows(test),
            eligible=bool(eligible),
        )
        logs.append(log)
        ready[test.index] = eligible
        if score:
            log["train_ids"] = {
                k: g.position.tolist() for k, g in train.groupby("panel", sort=False)
            }
            log["cells"] = [
                dict(ticker=k, h=int(h), n=len(g), dates=g.date.nunique(), mass=1 / len(cells))
                for (k, h), g in cells
            ]
            if eligible:
                pred, log["fits"] = fit_quarter(train, test)
                probabilities.loc[test.index] = pred
            else:
                log["fallback"] = "training support"
    if sum(row["n"] for row in logs) != int((frame.active & (frame.year >= START[panel])).sum()):
        raise ValueError("Incomplete quarterly coverage")
    f = frame.join(pd.Series(ready, name="eligible"))
    if score:
        probabilities["effective_primary"] = probabilities.prob_primary.where(
            ready, 1 - frame.p
        ).where(frame.active)
        f = f.join(probabilities)
    return evaluation(panel, f), logs


def check_eligibility(rows):
    failed = [
        (
            r["panel"],
            r["family"],
            r["quarter"][:10],
            r["dates"],
            r["sell_dates"],
            r["n"],
            r["shown"],
        )
        for r in rows
        if not r["eligible"]
    ]
    if failed != [
        ("earlier", "crypto", "2018-01-01", 477, 2, 762, 497),
        ("earlier", "crypto", "2018-04-01", 566, 5, 644, 483),
    ]:
        raise ValueError("Unexpected fallback coverage")


def seal(folder, names):
    save_json(folder / "hashes.json", {name: digest(folder / name) for name in names})


def verify_seal(folder, names):
    if read(folder / "hashes.json") != {name: digest(folder / name) for name in names}:
        raise ValueError("Changed evidence or protocol")


def preflight_status(statuses):
    seen = set(statuses)
    if not seen - {"diagnostic"} or seen - {"pass", "stop", "inconclusive", "diagnostic"}:
        raise ValueError("Missing or unknown preflight checks")
    return "stop" if "stop" in seen else "inconclusive" if "inconclusive" in seen else "continue"


def attach_actions(f, actions):
    require_equal(f[ID_COLS], actions[ID_COLS])
    added = actions.drop(columns=ID_COLS).reset_index(drop=True)
    for rule in ("soft_primary", "cap_primary"):
        if rule in added:
            decline_decision.validate_signs(f, added[rule].to_numpy())
    return f.join(added)


def ceiling(base, down, allowed, reward, limit=2):
    """Hindsight maximum on one active ledger. Reward columns optimize independently."""
    reward = np.asarray(reward, float)
    best = np.full((2 * limit + 1, *reward.shape[1:]), -np.inf)
    best[limit] = 0
    for i, d, choices, w in zip(base, down, allowed, reward, strict=True):
        gain = w if d else -w
        # Switching a SELL to a BUY moves left. Switching a BUY to a SELL moves right.
        switch = best[1:].copy() if i else best[:-1] + gain
        if i not in choices:
            best.fill(-np.inf)
        elif i:
            best += gain
        if 1 - i in choices:
            target = best[:-1] if i else best[1:]
            np.maximum(target, switch, out=target)
    return best.max(axis=0)


def deletions(f):
    """Retained origin and closed-interval masks, aligned on the full schedule."""
    start = pd.to_datetime(f.date)
    end = pd.to_datetime(f.settle)
    windows = [
        (f"year_{y}", pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31))
        for y in sorted(f.year.unique())
    ]
    windows.append(("gold_2023", pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")))
    for j, t in enumerate(pd.date_range(start.min(), start.max(), freq="90D")):
        windows.append((f"block_{j}", t, t + pd.Timedelta(days=89)))
    for label, left, right in windows:
        scope = start <= right
        if label == "gold_2023":
            scope &= f.family.eq("gold")
        yield label + "_origin", ~(scope & start.ge(left)).to_numpy()
        yield label + "_overlap", ~(scope & end.ge(left)).to_numpy()


def _ledger_ceilings(f, masks, replicate):
    """Reuse independent ledger maxima across populations, cell weights and family masks."""
    lags = {f"delay{n}": np.zeros(len(f), int) for n in (1, 2)}
    ledgers = f.loc[f.active, ["clock", "ticker", "h", "shown"]].sort_values("clock")
    rewards = np.column_stack(list(masks.values()))
    sell, down, eligible = f.sell.to_numpy(), f.y.eq(0).to_numpy(), f.eligible.to_numpy()
    rank = f.rank_S.to_numpy()
    rows = []
    for group in ledgers.groupby(["ticker", "h", "shown"], sort=False).groups.values():
        idx = group.to_numpy()
        i, d, ok = sell[idx], down[idx], eligible[idx]
        for n in (1, 2):
            lags[f"delay{n}"][idx[n:]] = i[:-n]
        either = [(0, 1)] * len(i)
        allowed = [(0, 1) if free else (a,) for a, free in zip(i, ok)]
        for k in (2, 10):
            best = ceiling(i, d, allowed, rewards[idx], k)
            row = dict(
                first=idx[0],
                k=k,
                increase=min(k, (ok & (i == 0)).sum()),
                decrease=min(k, (ok & (i == 1)).sum()),
                **dict(zip(masks, best)),
            )
            if k == 2 and replicate:
                old = list(zip(i, rank[idx]))
                unit = np.ones(len(i))
                row["old_s"] = ceiling(i, d, old, unit)
                row["either"] = ceiling(i, d, either, unit) if not ok.all() else best[0]
            rows.append(row)
    return pd.DataFrame(rows), lags


def preflight_bounds(f):
    """Independent necessary conditions only. No fitted decisions or optimized paths escape."""
    panel = f.panel.iat[0]
    main, repeat = panel == "history", panel == "earlier"
    full, down = np.ones(len(f), bool), f.y.eq(0).to_numpy()
    severe, flat = f.ret.le(-0.05).to_numpy(), f.flat5.to_numpy()
    sell, eligible, shown = f.sell.to_numpy(), f.eligible.to_numpy(), f.shown.to_numpy()
    w, blocks = f.w.to_numpy(), f.block.to_numpy()
    sign = 2 * down.astype(int) - 1
    pools = {"internal": full}
    if panel != "sector" and shown.any():
        pools["shown"] = shown
    time_masks = dict(deletions(f)) if main else {}
    masks = dict(overall=full, **time_masks)
    if main:
        agreement = eligible & f.ready_S.to_numpy() & (sell == f.rank_S.to_numpy())
        masks.update(agreement=agreement, recall=down, flat5=down & flat, severe=severe)
        # Transform each strict precision threshold into a linear surplus. A positive
        # maximum requires at least one decision of that sign. Include tolerance once.
        masks["buy_margin"] = np.where(down, 0.5 + 1e-12, 0.5 - 1e-12)
        for pop, visible in pools.items():
            side = visible & (sell == 1)
            precision = (w * side * down).sum() / (w * side).sum() if side.any() else 0
            hurdle = max(0.5, precision) + 1e-12
            masks["precision_" + pop] = np.where(down, 1 - hurdle, hurdle)
    stress_years = {"history": [2022], "sector": [None, 2008], "stress": [None]}
    stress = {}
    for year in stress_years.get(panel, []):
        key = str(year or ("2002-15" if panel == "sector" else "2026"))
        keep = full if year is None else f.year.eq(year).to_numpy()
        counts = pd.Series(keep).groupby([f.ticker, f.h]).transform("sum").to_numpy()
        # Even ledger starts outside a stress slice need that slice's cell weight.
        stress[key] = (keep, 1 / np.maximum(1, counts))
        masks[key], masks[key + "_loss"] = keep, keep & severe
    ledger, lags = _ledger_ceilings(f, masks, main or repeat)
    records = []
    for pop, visible in pools.items():
        active = visible & f.active.to_numpy()
        base = {"incumbent": sell, "up": np.zeros(len(f)), "down": full}
        legacy = {}
        if main:
            for prefix in ("rank_", "guard_"):
                for key in ("p", "q", "L", "M0", "C", "V", "S", "R", "M"):
                    legacy[prefix + key] = f[prefix + key].to_numpy()

        def log(check, variant, rival, scope, status, **data):
            records.append(
                dict(
                    panel=panel,
                    population=pop,
                    scope=scope,
                    variant=variant,
                    check=check,
                    rival=rival,
                    status=status,
                    **data,
                )
            )

        def support(scope, rival, mask, *, side=False, required=True, period=None):
            parts = [mask] if not side else [mask & (rival[1] == j) for j in (0, 1)]
            counts = [int(m.sum()) for m in parts]
            aligned = blocks
            if period is not None:
                day = pd.to_datetime(f.date)
                aligned = (day - day[period].min()).dt.days.to_numpy() // 90
            spans = [np.unique(aligned[m]).size for m in parts]
            ok = min(counts) >= 100 and (period is not None or min(spans) >= 10)
            status = ("pass" if ok else "inconclusive") if required else "diagnostic"
            data = (
                dict(buys=counts[0], sells=counts[1], buy_blocks=spans[0], sell_blocks=spans[1])
                if side
                else dict(calls=counts[0], blocks=spans[0])
            )
            log(
                "side_support" if side else "possible_changes",
                "fixed",
                rival[0] if side else rival,
                scope,
                status,
                **data,
            )

        families = {s: f.family.eq(s).to_numpy() for s in sorted(f.family.unique())}
        families = {s: m for s, m in families.items() if (visible & m).any()}
        if main or repeat:
            for policy in {"incumbent": sell, **legacy}.items():
                support("overall", policy, active, side=True)
            for family, keep in families.items():
                support(family, ("incumbent", sell), active & keep, side=True, required=main)
                if main:
                    support(family, "incumbent", active & eligible & keep)
            if "gold" in families:
                for key in ("rank_L", "rank_M0"):
                    support(
                        "gold",
                        (key, f[key].to_numpy()),
                        active & families["gold"],
                        side=True,
                        required=False,
                    )
            if repeat:
                support(
                    "overall", ("rank_M0", f.rank_M0.to_numpy()), active, side=True, required=False
                )
        if main:
            support("agreement", "incumbent", active & agreement)
            support("overall", "additive", active & eligible)
            support("overall", "first_eligible", active & eligible)
            for scope, mask in [("overall", full), ("flat5", flat)]:
                mass = (w * active * eligible * mask).sum()
                log(
                    "brier_weight",
                    "fixed",
                    "incumbent",
                    scope,
                    "pass" if mass else "inconclusive",
                    denominator=mass,
                )
        for scope, (keep, weights) in stress.items():
            support(scope, "incumbent", active & eligible & keep, period=keep)
            mass = weights * active * keep
            share = (mass * eligible).sum() / mass.sum() if mass.sum() else 0
            log(
                "eligible_share",
                "fixed",
                "incumbent",
                scope,
                "pass" if share >= 0.5 - 1e-12 else "inconclusive",
                share=share,
                denominator=mass.sum(),
            )

        for k, variant in [(2, "capped"), (10, "penalty")]:
            table = ledger[(ledger.k == k) & visible[ledger["first"]]]
            idx = table["first"].to_numpy()

            def score(
                scope,
                rival,
                best,
                reference,
                den,
                *,
                check="hits",
                strict=True,
                minimum=0,
                tolerance=1e-12,
                **detail,
            ):
                upper = (best - reference) / den if den else None
                if upper is None:
                    status = "inconclusive"
                else:
                    ok = upper > minimum + tolerance if strict else upper >= minimum - tolerance
                    status = "pass" if ok else "stop"
                log(
                    check,
                    variant,
                    rival,
                    scope,
                    status,
                    best=best,
                    reference=reference,
                    denominator=den,
                    upper=upper,
                    minimum=minimum,
                    strict=strict,
                    tolerance=tolerance,
                    **detail,
                )

            for scope, (keep, weights) in stress.items():
                for check, key, den_mask in [
                    ("accuracy", scope, active),
                    ("severe_recall", scope + "_loss", severe),
                ]:
                    score(
                        scope,
                        "incumbent",
                        weights[idx] @ table[key],
                        (weights * active * sell * sign * masks[key]).sum(),
                        (weights * keep * den_mask).sum(),
                        check=check,
                        strict=False,
                    )
            if not (main or repeat):
                continue
            if k == 2:
                for rule in ("old_s", "either", "overall"):
                    log(
                        "ceiling",
                        variant,
                        rule,
                        "overall",
                        "diagnostic",
                        count=int(table[rule].sum()),
                        active_pp=100 * (w[idx] @ table[rule]) / w[active].sum(),
                    )
            rivals = dict(base)
            if main:
                prefix = "guard_" if k == 2 else "rank_"
                rivals.update({name: a for name, a in legacy.items() if name.startswith(prefix)})
                rivals.update(lags)
                if k == 10:
                    rivals["blind"] = f.blind.fillna(0).to_numpy()
            maximum = w[idx] @ table.overall
            for name, action in rivals.items():
                rival_net = (w * active * sign * action).sum()
                score("overall", name, maximum, rival_net, w.sum())
                if name == "incumbent" and main:
                    score(
                        "overall",
                        name,
                        maximum,
                        rival_net,
                        w.sum(),
                        check="scheduled_minimum",
                        minimum=0.005,
                        strict=False,
                    )
            for scope, keep in {"overall": full, **families}.items():
                mass = w * keep
                inc = mass[idx] @ table.increase / mass.sum()
                dec = mass[idx] @ table.decrease / mass.sum()
                for name, action in rivals.items():
                    if name != "incumbent" and not name.startswith("guard_"):
                        continue
                    drift = (mass * active * (action - sell)).sum() / mass.sum()
                    # A loose certificate is diagnostic. Only a disjoint interval is impossible.
                    low, high = -dec - drift, inc - drift
                    status = (
                        "stop"
                        if low > 0.01 + 1e-12 or high < -0.01 - 1e-12
                        else "pass"
                        if max(abs(low), abs(high)) <= 0.01 + 1e-12
                        else "diagnostic"
                    )
                    log(
                        "exposure",
                        variant,
                        name,
                        scope,
                        status,
                        increase=inc,
                        decrease=dec,
                        drift=drift,
                        denominator=mass.sum(),
                        lower=low,
                        upper=high,
                    )
                if main and scope == "overall" and k == 10:
                    share = ((mass * active * sell).sum() + inc * mass.sum()) / mass[active].sum()
                    gain = (mass * active * sign * rivals["rank_S"]).sum() / mass[active].sum()
                    log(
                        "precision_hurdle",
                        variant,
                        "rank_S",
                        scope,
                        "diagnostic",
                        share=share,
                        gain=gain,
                        precision=0.5 * (1 + gain / share) if share else None,
                    )
            if not main:
                continue
            score(
                "agreement",
                "incumbent",
                w[idx] @ table.agreement,
                (w * active * sign * sell * agreement).sum(),
                w.sum(),
            )
            score(
                "overall",
                "incumbent",
                w[idx] @ table["precision_" + pop],
                0,
                w[active].sum(),
                check="sell_precision_margin",
                tolerance=0,
            )
            score(
                "overall",
                "absolute",
                w[idx] @ table.buy_margin,
                (w * active * sign * masks["buy_margin"]).sum(),
                w[active].sum(),
                check="buy_precision_margin",
                tolerance=0,
            )
            for key, den in [
                ("recall", active & down),
                ("flat5", active & down & flat),
                ("severe", severe),
            ]:
                score(
                    "flat5" if key == "flat5" else "overall",
                    "incumbent",
                    w[idx] @ table[key],
                    (w * active * sell * masks[key]).sum(),
                    w[den].sum(),
                    check="severe_recall" if key == "severe" else "recall",
                    strict=key == "flat5",
                )
            for name in ("incumbent", "up"):
                net = w * active * sign * rivals[name]
                balanced = []
                for family, keep in families.items():
                    best = (w[idx] * keep[idx]) @ table.overall
                    ref = net[keep].sum()
                    mass = w[active & keep].sum()
                    score(family, name, best, ref, mass, strict=False)
                    if mass:
                        balanced.append((best - ref) / mass)
                    score(
                        "without_" + family,
                        name,
                        maximum - best,
                        net.sum() - ref,
                        w[active & ~keep].sum(),
                        scheduled_weight=w[~keep].sum(),
                    )
                score(
                    "equal_family",
                    name,
                    sum(balanced),
                    0,
                    len(families) if len(balanced) == len(families) else 0,
                )
                for label, keep in time_masks.items():
                    score(
                        label,
                        name,
                        w[idx] @ table[label],
                        net[keep].sum(),
                        w[active & keep].sum(),
                        scheduled_weight=w[keep].sum(),
                    )
    return records


def verify_bound_pins(rows):
    counts = {
        ("earlier", "internal"): (-99, 4602, 4550, 5.30034),
        ("earlier", "shown"): (158, 1071, 1027, 6.12698),
        ("history", "internal"): (482, 9330, 9330, 7.34681),
        ("history", "shown"): (215, 1839, 1839, 7.96277),
    }
    for (panel, pop), expected in counts.items():
        data = {
            r["rival"]: r
            for r in rows
            if r["check"] == "ceiling" and r["panel"] == panel and r["population"] == pop
        }
        if (
            set(data) != {"old_s", "either", "overall"}
            or tuple(data[key]["count"] for key in ("old_s", "either", "overall")) != expected[:3]
            or round(data["overall"]["active_pp"], 5) != expected[3]
        ):
            raise ValueError(f"ceiling replication failed for {panel} {pop}")
    data = {
        (r["variant"], r["scope"], r["rival"]): r
        for r in rows
        if r["panel"] == "history"
        and r["population"] == "shown"
        and r["check"] in ("exposure", "precision_hurdle")
    }
    gold = data["capped", "gold", "guard_S"]
    threshold = data["penalty", "overall", "rank_S"]
    if (
        round(100 * gold["increase"], 6) != 0.186794
        or abs(gold["drift"] - gold["increase"]) > 1e-12
        or round(100 * data["capped", "overall", "incumbent"]["increase"], 4) != 0.0338
        or round(100 * data["penalty", "overall", "incumbent"]["increase"], 4) != 0.1689
        or round(100 * threshold["share"], 5) != 18.23653
        or round(100 * threshold["gain"], 6) != 0.990137
        or round(100 * threshold["precision"], 4) != 52.7147
    ):
        raise ValueError("ceiling exposure or precision regression failed")


_STATE = ["logh", "q", "L", "sell", "repeat", "vol_ratio", "shared"]
_ADDITIVE = _STATE + ["z1", "z5", "z20", "dd", "neg", "flat5"]
_PRIMARY = _ADDITIVE + ["sell_z5", "sell_z20", "sell_dd"]
SWITCH_MODELS = dict(
    state=_STATE, additive=_ADDITIVE, primary=_PRIMARY, transition=_PRIMARY + ["J"]
)


def _switch_features(f):
    features = f[[c for c in _ADDITIVE if c != "shared"] + ["J"]].copy()
    features["shared"] = 1 - f.T0
    for col in ("z5", "z20", "dd"):
        features["sell_" + col] = f.sell * f[col]
    return features


def _certified_refit(train, test, columns, failure):
    """Solve the same ridge objective from zero after L-BFGS line-search roundoff."""
    from scipy.optimize import minimize
    from scipy.special import expit

    w = cell_weights(train)
    w /= w.sum()
    down = 1 - train.y.to_numpy()
    raw = train[columns].to_numpy(float)
    mean = w @ raw
    scale = np.sqrt(w @ ((raw - mean) ** 2))
    scale[scale < 1e-10] = 1
    x = np.column_stack([np.ones(len(raw)), (raw - mean) / scale])
    ridge = np.diag([0.0] + [0.01] * len(columns))

    def objective(b):
        z = x @ b
        loss = w @ (np.logaddexp(0, z) - down * z) + 0.005 * (b[1:] @ b[1:])
        return loss, x.T @ (w * (expit(z) - down)) + ridge @ b

    def hessian(b):
        p = expit(x @ b)
        return x.T @ ((w * p * (1 - p))[:, None] * x) + ridge

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="trust-exact",
        jac=True,
        hess=hessian,
        options={"gtol": 1e-9},
    )
    b = result.x
    residual = float(np.max(np.abs(objective(b)[1])))
    if not result.success or not residual < 1e-9:
        raise ValueError(f"Unverified ridge stationarity: {residual}")
    info = dict(
        columns=columns,
        mean=mean.tolist(),
        scale=scale.tolist(),
        coefficients=b.tolist(),
        solver="trust-exact",
        initial_failure=failure,
        max_gradient=residual,
    )
    z = b[0] + ((test[columns].to_numpy(float) - mean) / scale) @ b[1:]
    return expit(-z), info


def fit_quarter(train, test):
    """Fit the four nested arms on one supported family window. All outputs are P(non-rise)."""
    tr, te = _switch_features(train), _switch_features(test)
    tr[["ticker", "h", "y"]] = train[["ticker", "h", "y"]]
    log = {}
    scores = pd.DataFrame(index=test.index)
    for name, columns in SWITCH_MODELS.items():
        key = "prob_" + name
        scores[key] = np.nan
        rows = te
        if name == "transition":
            # Never change the nested training sample to rescue a missing diagnostic.
            if not np.isfinite(tr.J).all():
                log[name] = {"failure": "missing training J"}
                continue
            rows = te[np.isfinite(te.J)]
        up, log[name] = decline_study.fit(tr, rows, columns)
        if up is None and log[name]["failure"].strip() == "ABNORMAL:":
            up, log[name] = _certified_refit(tr, rows, columns, log[name]["failure"])
        if up is None:
            raise ValueError(f"{name} forecast failed: {log[name]['failure']}")
        if not np.isfinite(up).all():
            raise ValueError(f"nonfinite {name} forecast")
        scores.loc[rows.index, key] = 1 - up
    return scores, log


def decide(i, p_down, b, *, capped, positive_only=False):
    step = 1 - 2 * int(i)
    after = b + step
    if capped and abs(after) > 2:
        return int(i), b
    gain = step * (2 * p_down - 1)
    cost = 0.05 * (after**2 - b**2)
    if (positive_only and gain <= 1e-12) or gain - cost <= 1e-12:
        return int(i), b
    return 1 - int(i), after


def _prefix_balances(groups, base, signs, limit):
    after = np.zeros(len(base), dtype=np.int8)
    for idx in groups:
        path = np.cumsum(signs[idx] - base[idx])
        if (np.abs(path) > limit).any():
            raise ValueError("switch balance exceeded its bound")
        after[idx] = path
    return after - signs + base, after


def _switch_reason(base, eligible, signs, blocked, nonpositive, agreement=False):
    return pd.Categorical(
        np.select(
            [base == -1, agreement, ~eligible, blocked, signs != base, nonpositive],
            ["hold", "agreement", "fallback", "blocked", "accepted", "nonpositive"],
            default="threshold",
        )
    )


def _switch_path(groups, base, down, allowed, gain, capped, positive, shared=None):
    signs = base.copy()
    for idx in groups:
        b = 0
        for j in idx[allowed[idx]].tolist():
            if shared is not None:
                b = int(shared[j])
            signs[j], b = decide(base[j], down[j], b, capped=capped, positive_only=positive)

    # Rebuild every prefix from the recorded signs, then check the local uncapped proposal.
    if shared is None:
        before, after = _prefix_balances(groups, base, signs, 2 if capped else 10)
    else:
        before, after = shared, shared + signs - base
    step = 1 - 2 * base
    cost = np.where(allowed, 0.05 * (2 * before * step + 1), np.nan)
    propose = allowed & (gain - cost > 1e-12)
    if positive:
        propose &= gain > 1e-12
    blocked = capped & propose & (np.abs(before + step) > 2)
    if not np.array_equal(signs != base, propose & ~blocked):
        raise ValueError("unreconciled switch")
    return signs, before, after, cost, np.where(propose, 1 - base, base), blocked


def apply_policies(f):
    """Replay one evaluation panel, including HOLD. No labels or returns enter a decision."""
    keys = ["ticker", "h", "shown"]
    schedule = f[keys + ["clock", "sell", "active"]].reset_index(drop=True).sort_values("clock")
    groups = [g.to_numpy() for g in schedule.groupby(keys, sort=False).groups.values()]
    active = f.active.to_numpy(bool)
    base = np.where(active, f.sell.to_numpy(np.int8), -1)
    eligible = active & f.eligible.to_numpy(bool)
    scores = {name: f["prob_" + name].to_numpy(float) for name in SWITCH_MODELS}
    scores["S"] = 1 - f.S.to_numpy(float)
    agree = (
        eligible
        & np.isfinite(scores["S"])
        & f.ready_S.to_numpy(bool)
        & (f.rank_S.to_numpy() == base)
    )
    out = dict(agree_S=agree, prob_S=np.where(eligible, scores["S"], np.nan))
    for arm, down in scores.items():
        required = (
            eligible if arm in ("state", "additive", "primary") else eligible & ~np.isnan(down)
        )
        if (required & ~((down >= 0) & (down <= 1))).any():
            raise ValueError(f"invalid {arm} probability")
        out["gain_" + arm] = np.where(eligible, (1 - 2 * base) * (2 * down - 1), np.nan)

    for version, capped in (("soft", False), ("cap", True)):
        additive_before = None
        arms = [*scores, "no_agree", "shared"] + (["positive"] if capped else [])
        for arm in arms:
            positive = arm == "positive"
            name = "positive" if positive else version + "_" + arm
            source = arm if arm in scores else "primary"
            down, gain = scores[source], out["gain_" + source]
            allowed = eligible & np.isfinite(down)
            if arm == "no_agree":
                allowed &= ~agree
            shared = additive_before if arm == "shared" else None
            signs, before, after, cost, proposal, blocked = _switch_path(
                groups, base, down, allowed, gain, capped, positive, shared
            )
            out[name] = signs
            if arm == "additive":
                additive_before = before
            out["before_" + name] = before
            out["after_" + name] = after
            out["cost_" + name] = cost
            out["credit_" + name] = np.maximum(0, -cost)
            out["proposal_" + name] = proposal
            out["reason_" + name] = _switch_reason(
                base,
                allowed,
                signs,
                blocked,
                positive & (gain <= 1e-12),
                (arm == "no_agree") & agree,
            )

    gain = out["gain_primary"]
    direct = np.where(eligible & (gain > 1e-12), 1 - base, base)
    calls = schedule[schedule.active]
    idx = calls.index.to_numpy()
    first, blocked = base.copy(), np.zeros(len(base), bool)
    first[idx], blocked[idx] = decline_study.guard(calls, direct[idx])
    out["before_first"], out["after_first"] = _prefix_balances(groups, base, first, 2)
    out["direct"], out["first"] = direct, first
    out["reason_direct"] = _switch_reason(base, eligible, direct, False, gain <= 1e-12)
    out["reason_first"] = _switch_reason(base, eligible, first, blocked, gain <= 1e-12)
    for n in (1, 2):
        lag = base.copy()
        lag[idx] = calls.groupby(keys, sort=False).sell.shift(n, fill_value=0)
        out[f"lag{n}"] = lag
    return pd.DataFrame(out, index=f.index)


FROZEN = ["protocol.json", "preflight.json", "bounds.csv", "eligibility.csv"]
OUTPUTS = ["fits.json", "actions.csv.gz", "input.json"]


def protocol(base):
    modules = [
        Path(__file__).with_name(k + ".py")
        for k in (
            "switch_study",
            "switch_decision",
            "decline_study",
            "decline_decision",
            "decline_inputs",
            "direction_study",
            "long_history",
            "long_history_study",
            "long_history_inputs",
        )
    ]
    tests = [ROOT / "research/tests" / ("test_switch_" + k + ".py") for k in ("study", "decision")]
    return dict(
        base=str(base.resolve()),
        archive=ARCHIVE,
        predictions=PREDICTIONS,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(path.relative_to(ROOT)): digest(path) for path in [PLAN, *modules, *tests]},
        design=PLAN.read_text(),
        python=platform.python_version(),
        versions={
            k: package_version(k) for k in ("numpy", "pandas", "scipy", "exchange-calendars")
        },
        start=START,
        sources_per_panel=SOURCES,
        window_months=36,
        models=SWITCH_MODELS,
        limits=[10, 2],
        penalty=0.05,
        bootstrap=dict(blocks=[45, 90, 180], seed=1374, reps=10000),
        outputs=[*OUTPUTS, "scores.csv", "changes.csv", "intervals.csv", "decision.json"],
    )


def check_run(run, trial, base=None):
    if trial not in ("first", "second"):
        raise ValueError("Invalid trial name")
    verify_seal(run, FROZEN)
    frozen = read(run / "protocol.json")
    if base is None:
        base = Path(frozen["base"])
    if frozen != protocol(base) or read(run / "preflight.json")["status"] != "continue":
        raise ValueError("Changed protocol or failed preflight")
    # Revalidate the hash chain without reconstructing the unchanged source panels.
    verify_legacy(base)
    return base


def freeze(base, run):
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise ValueError("Use an empty evidence directory")
    initial = protocol(base)
    save_json(run / "protocol.json", initial)
    frames = {}
    for panel, source in verify_legacy(base):
        print("Checking", panel, len(source), flush=True)
        f = load_predictions(base, panel)
        validate_rows(source, f)
        frames[panel] = f
    check_anchors(frames["stress"], frames["anchors"])
    reference = check_reference(frames["history"])
    old_cols = "ticker h date snapshot panel family active full maturity year x stale".split()
    pool = pd.concat([frames[k][old_cols] for k in START], ignore_index=True)
    check_old_fits(pool, read(base / "study/fits.json"))
    del pool
    eligibility, bounds = [], []
    for name in START:
        print("Checking eligibility and bounds", name, flush=True)
        frame, logs = prepare_panel(name, frames[name], frames, False)
        eligibility.extend(logs)
        bounds.extend(preflight_bounds(frame))
    check_eligibility(eligibility)
    verify_bound_pins(bounds)
    status = preflight_status([row["status"] for row in bounds])
    pd.DataFrame(eligibility).to_csv(run / "eligibility.csv", index=False)
    pd.DataFrame(bounds).to_csv(run / "bounds.csv", index=False)
    report = dict(
        status=status,
        reference=reference,
        checks=len(bounds),
        failures=[
            {
                k: row[k]
                for k in ("panel", "population", "scope", "variant", "check", "rival", "status")
            }
            for row in bounds
            if row["status"] in ("stop", "inconclusive")
        ],
    )
    if protocol(base) != initial:
        raise ValueError("Code changed during freeze")
    save_json(run / "preflight.json", report)
    seal(run, FROZEN)
    if status != "continue":
        save_json(run / "decision.json", report)
    print("Preflight", status, len(bounds), flush=True)


def score(base, run, trial):
    import gzip
    import io

    check_run(run, trial, base)
    folder = run / trial
    folder.mkdir()
    history = {}
    models = []
    # One ordered action stream. Only row IDs bind it to outcomes.
    with (
        gzip.GzipFile(folder / "actions.csv.gz", "wb", compresslevel=1, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8") as out,
    ):
        for name in START:
            print("Forecasting", name, flush=True)
            data = load_predictions(base, name)
            frame, logs = prepare_panel(name, data, history, True)
            if name in ("earlier", "history"):
                history[name] = data[TRAIN_COLS + ["year"]]
            models.extend(logs)
            columns = ["eligible", *["prob_" + k for k in SWITCH_MODELS]]
            inputs = [
                "clock",
                "ticker",
                "h",
                "shown",
                "sell",
                "active",
                "ready_S",
                "rank_S",
                "S",
                *columns,
            ]
            actions = apply_policies(frame[inputs])
            frame[ID_COLS + columns + ["effective_primary"]].join(actions).to_csv(
                out, index=False, header=name == "earlier"
            )
    check_eligibility(models)
    check_run(run, trial, base)
    save_json(folder / "fits.json", models)
    save_json(folder / "input.json", dict(frozen=digest(run / "hashes.json")))
    seal(folder, OUTPUTS)


def verified_actions(run, trial):
    base = check_run(run, trial)
    folder = run / trial
    verify_seal(folder, OUTPUTS)
    if read(folder / "input.json") != {"frozen": digest(run / "hashes.json")}:
        raise ValueError("Scores belong to another freeze")
    with pd.read_csv(
        folder / "actions.csv.gz", float_precision="round_trip", iterator=True
    ) as reader:
        for panel in [*START, "anchors"]:
            f = evaluation(panel, load_predictions(base, panel))
            if panel != "anchors":
                actions = reader.get_chunk(len(f))
                f = attach_actions(f, actions)
            yield panel, f
        if next(reader, None) is not None:
            raise ValueError("Unexpected extra actions")


if __name__ == "__main__":
    mode, base, run, *trial = sys.argv[1:]
    {"freeze": freeze, "score": score}[mode](Path(base), Path(run), *trial)
