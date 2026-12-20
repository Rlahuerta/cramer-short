"""Historical P2 screens. No production action, selection on the holdout or trading simulation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .direction_study import FUNDS, GOLD, weights
from .long_history import apply_guards, fit_year, paired_interval, score
from .long_history_inputs import read, validate_pair
from .long_history_study import RIVALS, load_arm, load_panel

MODELS = ["C0", "C0star", "C1"]
GUARDED = [name + "_safe" for name in MODELS] + ["C0star_common", "C1_common"]


def family(ticker):
    if ticker in GOLD:
        return "gold"
    if ticker in FUNDS:
        return "index"
    if ticker.endswith("-USD"):
        return "crypto"
    return "sector" if ticker.startswith("XL") else "stock"


def annual(panel, previous=None):
    """Use exactly two warm-up years unless a frozen earlier training panel is available."""
    parts, logs = [], []
    name = panel.panel.iloc[0]
    for year, test in panel.groupby("year"):
        historical = (name == "history" and year < 2023) or name in ("stress", "anchors")
        if not historical and year < panel.year.min() + 2:
            continue
        train = previous if historical else panel
        cutoff = 2021 if historical and name == "history" else int(year)
        if train is None:
            raise ValueError("Missing transfer panel")
        train = train[train.settle < f"{cutoff}-01-01"]
        scores, diag = fit_year(train, test, cutoff)
        logs.append(dict(panel=name, year=int(year), **diag))
        part = test.assign(**scores, transfer=np.nan)
        for group, target in test.groupby("family"):
            other = train[train.family != group]
            if other.date.str[:4].nunique() >= 2:
                pred, _ = fit_year(other, target, cutoff)
                part.loc[target.index, "transfer"] = pred["C1"]
        parts.append(part)
    return pd.concat(parts, ignore_index=True), logs


def failure_reasons(scores, role):
    """Negative loss differences favor the challenger. All required comparisons must pass."""
    if scores is None or not np.isfinite(list(scores.values())).all():
        return ["unavailable"]
    if role == "anchors":
        return [k for k in GUARDED if scores[k] != scores["p"]]
    failures = []
    for model, suffix in [("C1", ""), ("C1_safe", "_safe")]:
        if role == "stress":
            if scores[model] > scores["p"] + 0.001:
                failures.append(model + " stress loss")
            continue
        if scores[model] > scores["p"] - 0.0005:
            failures.append(model + " P margin")
        for control in RIVALS + ["T0", "C0" + suffix, "C0star" + suffix]:
            if scores[model] >= scores[control]:
                failures.append(model + " vs " + control)
    if role == "primary" and scores["C1_common"] >= scores["C0star_common"]:
        failures.append("common eligibility")
    return failures


def paired_panel(root, manifest, df):
    """Hold the P opportunity set fixed regardless of changes to counterfactual emission."""
    name = df.panel.iloc[0]
    arms = [
        load_arm(root, k, "marginal") for k in manifest["inputs"] if k.startswith(f"source.{name}.")
    ]
    alt = pd.concat(arms, ignore_index=True)
    validate_pair(df, alt)
    if not alt.rerun.equals(df.rerun) or not alt["break"].equals(df["break"]):
        raise ValueError("Changed break or rerun")
    if name == "anchors":
        if not alt.p.equals(df.p) or not alt.emitted.equals(df.emitted):
            raise ValueError("Market fallback changed")
        alt = alt.assign(affected=False, branch="anchors", splitChanges=0)
    if (
        alt.affected.isna().any()
        or (alt.loc[~alt.affected, "p"] - df.loc[~alt.affected, "p"]).abs().gt(1e-12).any()
    ):
        raise ValueError("Unexpected change outside selected matrix intervention")
    return df.assign(
        T0=alt.p,
        affected=alt.affected,
        branch=alt.branch,
        splitChanges=alt.splitChanges,
        alt_emitted=alt.emitted,
        alt_public=alt.published,
        family=df.ticker.map(family),
    )


def schedules(name, frame):
    if name == "earlier":
        yield "2018-20", frame, "primary"
    elif name == "history":
        yield "2021-25", frame, "primary"
        yield "2023-25", frame[frame.year >= 2023], "primary"
        yield "2022", frame[frame.year == 2022], "stress"
    elif name == "sector":
        yield "2002-15", frame, "stress"
        for year in (2002, 2008):
            yield str(year), frame[frame.year == year], "stress"
    else:
        yield name, frame, "anchors" if name == "anchors" else "stress"


def diagnostics(frame, mask, names):
    """Fixed .05 probability bins for descriptive reliability and resolution."""
    w = weights(frame) * mask
    pos = w > 0
    w = w[pos] / w.sum()
    y = frame.y.to_numpy()[pos]
    records = []
    for model in names:
        p = frame[model].to_numpy()[pos]
        if not np.isfinite(p).all():
            continue
        clipped = np.clip(p, 0.001, 0.999)
        bins = np.minimum((p * 20).astype(int), 19)
        mass = np.bincount(bins, w)
        residual = np.bincount(bins, w * (p - y))
        centered = np.bincount(bins, w * (y - w @ y))
        use = mass > 0
        down = p <= 0.5
        records.append(
            dict(
                model=model,
                mean_up=w @ p,
                realized=w @ y,
                log_loss=-w @ (y * np.log(clipped) + (1 - y) * np.log1p(-clipped)),
                reliability=(residual[use] ** 2 / mass[use]).sum(),
                resolution=(centered[use] ** 2 / mass[use]).sum(),
                accuracy=w @ ((p > 0.5) == y),
                down=w @ down,
                down_precision=w @ (down * (1 - y)) / (w @ down) if down.any() else None,
            )
        )
    return records


def evaluate(label, frame, role):
    """Screen the raw and feasible corrections. Retain every failed comparison."""
    results, details, intervals = [], [], []
    models = RIVALS + ["T0", "half"] + MODELS + GUARDED
    w = weights(frame)
    dates = pd.to_datetime(frame.date)
    block = ((dates - dates.min()).dt.days // 90).to_numpy()
    fields = frame[models].to_numpy()
    losses = (fields - frame.y.to_numpy()[:, None]) ** 2
    for population, mask in [
        ("all", np.ones(len(frame), bool)),
        ("public", frame.published.to_numpy()),
    ]:
        info = dict(schedule=label, population=population)
        scores = score(frame, mask, models)
        if scores is None:
            results.append(
                dict(
                    **info,
                    subset="overall",
                    n=0,
                    status="unavailable"
                    if role == "stress" and frame.panel.eq("sector").all()
                    else "fail",
                    reasons="no opportunities",
                )
            )
            continue

        def report(subset, keep, rule):
            rows = mask & np.asarray(keep)
            if not rows.any():
                return
            blocks = len(np.unique(block[rows]))
            values = np.average(losses[rows], weights=w[rows], axis=0)
            metrics = dict(zip(models, values, strict=True))
            failures = failure_reasons(metrics, rule) if rule else []
            if rule == "primary" and (blocks < 10 or rows.sum() < 100):
                failures.append("insufficient support")
            if rule == "anchors" and not frame.reason[rows].eq("anchors").all():
                failures.append("market activation")
            status = "fail" if failures else "pass" if rule else "diagnostic"
            rec = dict(
                **info,
                subset=subset,
                n=int(rows.sum()),
                blocks=blocks,
                status=status,
                reasons=" | ".join(failures),
                **metrics,
            )
            target = frame.transfer[rows].to_numpy()
            if np.isfinite(target).all():
                rec["transfer"] = np.average(
                    (target - frame.y.to_numpy()[rows]) ** 2, weights=w[rows]
                )
            results.append(rec)

        report("overall", mask, role)
        details.extend(dict(**info, **row) for row in diagnostics(frame, mask, models))
        if role == "primary":
            for a, b in [
                ("p", "T0"),
                ("C1", "C0star"),
                ("C1_safe", "C0star_safe"),
                ("C1_common", "C0star_common"),
                ("C1_safe", "p"),
                ("C1_safe", "A"),
                ("C1_safe", "L"),
            ]:
                for length in (45, 90, 180):
                    ci = paired_interval(frame, mask, a, b, length)
                    intervals.append(
                        dict(
                            **info,
                            contrast=a + " minus " + b,
                            length=length,
                            delta=scores[a] - scores[b],
                            low=ci[0] if ci else None,
                            high=ci[1] if ci else None,
                        )
                    )
            groups = {"deduplicated": ~frame.ticker.isin(["IAU", "VOO", "VTI", "QQQ", "DIA"])}
            groups.update({f"family {f}": frame.family == f for f in frame.family.unique()})
            for name, keep in groups.items():
                rows = mask & keep
                supported = rows.sum() >= 100 and len(np.unique(block[rows])) >= 10
                report(name, keep, "stress" if supported else None)
        for col in ("ticker", "h", "rec", "emitted", "branch", "reason"):
            for value in frame[col].unique():
                report(f"{col} {value}", frame[col] == value, None)
        for k in range(30):
            report(f"offset {k}", frame.offset == k % frame.h, None)
        for name, keep in {
            "low P": frame.p <= 0.45,
            "break": frame["break"],
            "rerun": frame.rerun,
            "hidden": ~frame.published,
            "ten years": frame.ten_years,
            "shorter": ~frame.ten_years,
            "affected": frame.affected,
        }.items():
            report(name, keep, None)
    return results, details, intervals


def decide(evidence, root):
    manifest = read(root / "manifest.json")
    archive = pd.read_csv(evidence / "archive.csv.gz", float_precision="round_trip")
    results, details, intervals, logs, audit = [], [], [], [], []
    previous = None
    for panel in ["earlier", "history", "stress", "anchors", "sector"]:
        data = load_panel(evidence, root, manifest, archive, "source", panel, "marginal")
        frame = paired_panel(root, manifest, data)
        predictions, fits = annual(frame, previous)
        if panel in ("earlier", "history"):
            previous = frame
        logs.extend(fits)
        df = apply_guards(predictions)
        audit.append(
            dict(
                panel=panel,
                total=len(frame),
                scored=len(df),
                published=int(df.published.sum()),
                verified_vintage=int(df.point_in_time.sum()),
                affected=int(df.affected.sum()),
                splits=int(df.splitChanges.sum()),
                status_changes=int((df.published != df.alt_public).sum()),
                action_changes=int((df.emitted != df.alt_emitted).sum()),
                fallback=df.reason.value_counts().to_dict(),
                branches=df.branch.value_counts().to_dict(),
                changed=int(df.C1_safe.ne(df.p).sum()),
                incremental=int(df.C1_common.ne(df.C0star_common).sum()),
            )
        )
        df.to_csv(
            root / (panel + "-predictions.csv.gz"),
            index=False,
            compression={"method": "gzip", "compresslevel": 1},
        )
        for label, sample, role in schedules(panel, df):
            scores, metrics, ci = evaluate(label, sample, role)
            results.extend(scores)
            details.extend(metrics)
            intervals.extend(ci)
        print(panel, audit[-1], flush=True)
    table = pd.DataFrame(results)
    table.to_csv(root / "scores.csv", index=False)
    pd.DataFrame(details).to_csv(root / "diagnostics.csv", index=False)
    pd.DataFrame(intervals).to_csv(root / "intervals.csv", index=False)
    failures = table.loc[
        table.status == "fail", ["schedule", "population", "subset", "reasons"]
    ].to_dict("records")
    result = dict(
        decision="stop" if failures else "eligible for P3 replay only",
        failures=failures,
        audit=audit,
        fits=logs,
    )
    (root / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["decision"], len(failures), "failed screens")


if __name__ == "__main__":
    decide(Path(sys.argv[1]), Path(sys.argv[2]))
