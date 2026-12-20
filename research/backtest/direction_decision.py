"""Preflight checks for the Markov study. Simulated gates cannot authorize a rollout."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .direction_study import contrasts, hits, matched, metrics, passes, support


def verify_forward(panel, frozen, as_of):
    """No development overlap or pending settlements in a forward assessment."""
    if (
        panel.empty
        or panel.date.min() <= frozen
        or panel.settle.max() > as_of
        or (panel.date >= panel.settle).any()
    ):
        raise ValueError("Use only later origins with fully settled outcomes")


def screen(d, candidate, controls=("incumbent", "frequency", "simple"), reps=10000, claims=1):
    """Conjunction of the direction gates. The first comparison is the incumbent."""
    c = metrics(d, candidate, True)
    if not support(d, "direction", candidate):
        return False
    for k in controls:
        if not support(d, "direction", k) or not matched(c, metrics(d, k, True)):
            return False
        for _, g in d.groupby("family"):
            if not matched(metrics(g, candidate, True), metrics(g, k, True)):
                return False
    incumbent = controls[0]
    if c["down_recall"] < metrics(d, incumbent, True)["down_recall"]:
        return False
    sell, buy, old = d[candidate] == "SELL", d[candidate] == "BUY", d[incumbent] == "SELL"
    values = dict(
        n=1.0,
        sell=sell,
        buy=buy,
        old=old,
        right_sell=sell * (1 - d.y),
        right_buy=buy * d.y,
        right_old=old * (1 - d.y),
    )
    ratios = {
        "buy": lambda s: s["right_buy"] / s["buy"] - 0.5,
        "sell": lambda s: s["right_sell"] / s["sell"] - 0.5,
        "precision": lambda s: s["right_sell"] / s["sell"] - s["right_old"] / s["old"],
    }
    for k in controls:
        values[k] = hits(d, candidate) - hits(d, k)
        ratios[k] = lambda s, k=k: s[k] / s["n"]
    result = contrasts(d, values, ratios, claims, reps)
    return result[incumbent]["value"] >= 0.005 and all(
        passes(r, np.finfo(float).tiny, upper=False) for r in result.values()
    )


def simulation(kind, seed, blocks):
    """Controlled gate fixtures, with a known signal available at the preceding close.

    Two assets share shocks. The second skips weekends. All comparison rules use
    lagged versions of the same predictor to avoid retrospective volume matching.
    The live classifier is evaluated separately on the actual development data.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=blocks * 90 + 180)
    common = rng.normal(size=len(dates))
    frames = []
    for ticker, calendar in (("A", dates), ("B", dates[dates.weekday < 5])):
        n = len(calendar)
        noise = (common[dates.get_indexer(calendar)] + rng.normal(size=n)) / np.sqrt(2)
        # Exogenous predictor observed at the origin. It has no effect under either null.
        x = rng.normal(size=n)
        r = noise.copy()
        if kind == "signal":
            r[1:] += 1.8 * x[:-1]
        elif kind == "volatility":
            r[1:] *= np.exp(0.5 * np.abs(noise[:-1]))
        elif kind != "iid":
            raise ValueError(kind)
        log_price = np.cumsum(r * 0.01)
        for h in (1, 5, 14):
            t = np.arange(140, n - 40)
            y = (log_price[t + h] > log_price[t]).astype(int)
            labels = np.r_[0, (log_price[h:] > log_price[:-h]).cumsum()]
            roll = (labels[t - h + 1] - labels[t - 82]) / (83 - h)
            a = pd.DataFrame(
                dict(
                    ticker=ticker,
                    family=ticker,
                    h=h,
                    date=calendar[t].strftime("%Y-%m-%d"),
                    settle=calendar[t + h].strftime("%Y-%m-%d"),
                    y=y,
                    roll=roll,
                    spot=log_price[t],
                    realized=log_price[t + h],
                )
            )
            for k, lag in (("signal", 0), ("incumbent", 19), ("frequency", 37), ("simple", 68)):
                # Causal negative controls matched in distribution, not tuned to evaluation labels.
                a[k] = np.where(
                    x[t - lag] > 0.1, "BUY", np.where(x[t - lag] < -0.25, "SELL", "HOLD")
                )
            a["inverted"] = a.signal.replace({"BUY": "SELL", "SELL": "BUY"})
            a["always_buy"], a["always_sell"], a["hold"] = "BUY", "SELL", "HOLD"
            frames.append(a)
    return pd.concat(frames, ignore_index=True)


def mixture(current, challenger, weights, gain):
    """Known conditional binary or state law with the requested Brier advantage."""
    squared = (current - challenger) ** 2
    distance = np.average(squared if squared.ndim == 1 else squared.sum(axis=1), weights=weights)
    if distance <= 0 or abs(gain) > distance:
        raise ValueError("Infeasible gain on this set of forecast differences")
    fraction = 0.5 + gain / (2 * distance)
    return (1 - fraction) * current + fraction * challenger


def choose(state, prices):
    """A stress failure cannot be evaded by reselecting a less accurate state fit."""
    winner = min(("frequency", "refit"), key=lambda k: state[k]["whole"]["value"])
    violations = {k: panel[winner]["failed_checks"] for k, panel in prices.items()}
    material = [x for failures in violations.values() for x in failures if "insufficient" not in x]
    failed = bool(violations["history"] or material or not state[winner]["qualified"])
    return {
        "selected": winner,
        "violations": violations,
        "decision": "retain" if failed else "research_only",
    }


def state_power(rows, blocks, gain, trials=100, seed=527):
    """Conditional state-gate power only. Retain the joint calendar of features.

    Replay empirical 90-day blocks of forecast vectors with one common uniform
    innovation per day and independent ticker noise (Gaussian copula). Freeze the
    selected refit beforehand. No altered state labels enter later fitted vectors.
    """
    from scipy.special import ndtr
    from scipy.stats import binomtest

    from .direction_study import block_draws, weights

    d = pd.DataFrame(rows)
    d["h"] = 1
    w = weights(d)
    current, refit = (np.stack(d[col]) for col in ("current", "refit"))
    truth = mixture(current, refit, w, gain)
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(d.date)
    days = (dates - dates.min()).dt.days.to_numpy()
    n = days.max() + 1
    affected = d.affected.to_numpy()
    indices = np.flatnonzero(affected)
    mass = np.bincount(days, w, minlength=n)
    count = np.bincount(days[affected], minlength=n)
    passed = 0
    for _ in range(trials):
        draw = ((rng.integers(n, size=(blocks, 1)) + np.arange(90)) % n).ravel()
        if (
            count[draw].sum() < 100
            or np.count_nonzero(count[draw].reshape(-1, 90).sum(axis=1)) < 10
        ):
            continue
        # Each repeat of an origin gets an independent set of innovations.
        idx = np.searchsorted(np.sort(days[indices]), draw)
        occurrences = np.repeat(np.arange(len(draw)), count[draw])
        offset = np.arange(len(occurrences)) - np.repeat(
            np.cumsum(count[draw]) - count[draw], count[draw]
        )
        which = indices[np.argsort(days[indices])[idx[occurrences] + offset]]
        shock = (rng.normal(size=len(draw))[occurrences] + rng.normal(size=len(which))) / np.sqrt(2)
        y = (ndtr(shock)[:, None] > truth[which].cumsum(axis=1)[:, :2]).sum(axis=1)
        outcome = np.eye(3)[y]
        delta = ((refit[which] - outcome) ** 2 - (current[which] - outcome) ** 2).sum(axis=1)
        losses = np.bincount(occurrences, w[which] * delta, minlength=len(draw))
        if losses.sum() / mass[draw].sum() > -0.001:
            continue
        # Only affected rows can change. Both mean gains have the same sign in every resample.
        daily = np.column_stack([losses, count[draw]])
        for length in (45, 90, 180):
            sample = block_draws(daily, length)
            if np.any(sample[:, 1] == 0) or np.quantile(sample[:, 0], 0.95) >= 0:
                break
        else:
            passed += 1
    interval = binomtest(passed, trials).proportion_ci()
    return {
        "gain": gain,
        "blocks": blocks,
        "trials": trials,
        "passed": passed,
        "ci": list(interval),
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from .direction_study import compare_panels, directions, state_scores

    parser = argparse.ArgumentParser(description="Score the frozen development panels")
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (args.output / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False))
        return value

    gains = save("p1_scores", compare_panels(args.panels, ["pooled", "half", "share"]))
    sign = save("p2", directions(args.panels))
    state = save("state_scorecard", state_scores(args.panels))
    prices = save("p3_scores", compare_panels(args.panels, ["frequency", "refit"]))
    decision = choose(state["matched"], prices)
    gain = min(("pooled", "half"), key=lambda k: gains["history"][k]["equal"]["brier"])
    decision["probability"] = {
        "selected": gain,
        "checks": {k: v[gain]["failed_checks"] for k, v in gains.items()},
    }
    decision["direction"] = sign["qualified"]
    print(save("development", decision))
