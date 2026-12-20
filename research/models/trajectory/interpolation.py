"""Survival interpolation and distribution point generation.

Mirrors TS logic from src/tools/finance/markov-distribution.ts:
  - Linear survival interpolation from anchored tables
  - Anchor blending with trust scores and mixing weights
  - Monte Carlo confidence interval widening
"""

from __future__ import annotations


def interpolate_survival(
    distribution: list[dict],
    target_price: float,
) -> float:
    if not distribution:
        return 0.5
    prices = [d["price"] for d in distribution]
    probs = [d["probability"] for d in distribution]

    if target_price <= prices[0]:
        return 1.0
    if target_price >= prices[-1]:
        return 0.0

    for i in range(len(prices) - 1):
        lo_price = prices[i]
        hi_price = prices[i + 1]
        if lo_price <= target_price <= hi_price:
            t = (target_price - lo_price) / (hi_price - lo_price)
            return probs[i] + t * (probs[i + 1] - probs[i])

    return 0.0


# Pooling weight of a fully anchor-driven point against a model point (weight 1): large
# enough to outweigh the few grid points that can border it, so a conflict moves the
# neighbours, not the anchor. Mirrors ANCHOR_POOL_WEIGHT in confidence-intervals.ts.
ANCHOR_POOL_WEIGHT = 100.0


def enforce_non_increasing(values: list[float], weights: list[float] | None = None) -> list[float]:
    """Weighted least-squares non-increasing fit (pool adjacent violators).

    Where neighbours contradict monotonicity they are averaged by weight, so neither
    side silently wins. Mirrors ``enforceNonIncreasing`` in confidence-intervals.ts.
    """
    blocks: list[list[float]] = []  # [weighted sum, weight, count]
    for i, v in enumerate(values):
        w = 1.0 if weights is None else weights[i]
        blocks.append([v * w, w, 1])
        while len(blocks) > 1:
            b, a = blocks[-1], blocks[-2]
            if b[0] / b[1] <= a[0] / a[1]:
                break
            a[0] += b[0]
            a[1] += b[1]
            a[2] += b[2]
            blocks.pop()
    out: list[float] = []
    for total, weight, count in blocks:
        out.extend([total / weight] * int(count))
    return out


def interpolate_distribution(
    current_price: float,
    horizon: int,
    P,
    regime_stats: dict,
    initial_state,
    anchors: list[dict],
    second_eigenvalue: float,
    num_levels: int = 20,
    monte_carlo_samples: int = 1000,
    ci_width_multiplier: float = 1.0,
    momentum_adjustment: float = 0.0,
    hmm_override: dict[str, float] | None = None,
    daily_vol: float | None = None,
    start_mixture: dict | None = None,
    nu: int = 5,
    regime_specific_sigma: bool = False,
    regime_specific_sigma_threshold: float | None = None,
    sample_size: int | None = None,
    garch_scales: list[float] | None = None,
    terminal_state_weights: list[float] | None = None,
    random_state: int | None = None,
    forecast_drift_scale: float = 1.0,
) -> list[dict]:
    import math

    import numpy as np

    from research.models.trajectory.distributions import student_t_survival
    from research.models.trajectory.driftvol import compute_horizon_drift_vol, compute_mixing_weight

    horizon_stats = compute_horizon_drift_vol(
        horizon,
        P,
        regime_stats,
        initial_state,
        momentum_adjustment,
        start_mixture,
        hmm_override,
        regime_specific_sigma,
        regime_specific_sigma_threshold,
        garch_scales,
        terminal_state_weights,
        forecast_drift_scale,
    )
    mu_n = float(horizon_stats["mu_n"])
    sigma_n = float(horizon_stats["sigma_n"])
    # The grid must span the distribution it carries (see interpolateDistribution).
    vol = max(daily_vol or 0.015, sigma_n / math.sqrt(horizon))
    vol_range = 3.5 * vol * math.sqrt(horizon)
    half_range = max(0.15, min(0.90, vol_range))
    min_price = current_price * (1 - half_range)
    max_price = current_price * (1 + half_range)

    for anchor in anchors:
        price = float(anchor["price"])
        if price < min_price:
            min_price = price * 0.95
        if price > max_price:
            max_price = price * 1.05

    prices = [
        min_price * math.pow(max_price / min_price, step / num_levels)
        for step in range(num_levels + 1)
    ]

    # Put every anchor strike on the grid verbatim: an anchor is P(price > its strike), so
    # find_anchor matches strikes exactly and a nearby grid point keeps the model's value.
    for anchor in anchors:
        price = float(anchor["price"])
        if price not in prices:
            prices.append(price)
    # The geometric grid straddles current_price. Put it on the grid so P(up) is read
    # exactly instead of interpolated across the steepest part of the curve.
    if current_price not in prices:
        prices.append(current_price)
    prices.sort()

    mix_weight = compute_mixing_weight(second_eigenvalue, horizon)

    def find_anchor(price: float) -> dict | None:
        raw = next((anchor for anchor in anchors if float(anchor["price"]) == price), None)
        if raw is None:
            return None
        dist_from_current = abs(float(raw["price"]) - current_price) / current_price
        distance_weight = math.exp(-5.0 * dist_from_current * dist_from_current)
        return {**raw, "distanceWeight": distance_weight}

    sample_n = sample_size if sample_size and sample_size > 0 else None
    drift_scale = min(0.20, 1 / math.sqrt(sample_n)) if sample_n else 0.20
    vol_lower_scale = max(0.85, 1 - drift_scale * 0.5) if sample_n else 0.90
    vol_upper_scale = min(1.15, 1 + drift_scale * 0.5) if sample_n else 1.10
    ci_samples: dict[float, list[float]] = {price: [] for price in prices}

    # A seed makes the bands reproducible; without one the global np.random state is used.
    draw = np.random.random if random_state is None else np.random.default_rng(random_state).random

    for _ in range(monte_carlo_samples):
        perturbed_mu = mu_n + (float(draw()) - 0.5) * sigma_n * drift_scale
        perturbed_vol = sigma_n * (
            vol_lower_scale + float(draw()) * (vol_upper_scale - vol_lower_scale)
        )
        for price in prices:
            probability = student_t_survival(price, current_price, perturbed_mu, perturbed_vol, nu)
            ci_samples[price].append(probability)

    raw_points: list[dict] = []
    anchor_weights: list[float] = []
    for price in prices:
        anchor = find_anchor(price)
        markov_est = student_t_survival(price, current_price, mu_n, sigma_n, nu)
        anchor_weight = 0.0

        if anchor is not None and anchor.get("trustScore") == "high":
            anchor_weight = (1 - mix_weight) * float(anchor["distanceWeight"])
            probability = (1 - anchor_weight) * markov_est + anchor_weight * float(anchor["probability"])
            source = "markov" if anchor_weight < 0.05 else "polymarket" if anchor_weight > 0.5 else "blend"
        elif anchor is not None and anchor.get("trustScore") == "low" and anchor.get("trustWeight") != 0:
            # A zero-volume anchor (trustWeight 0) does not blend; an ungraded one keeps the half weight.
            anchor_weight = (1 - mix_weight) * 0.5 * float(anchor["distanceWeight"])
            probability = (1 - anchor_weight) * markov_est + anchor_weight * float(anchor["probability"])
            source = "blend"
        else:
            probability = markov_est
            source = "markov"

        samples = sorted(ci_samples[price])
        lo = hi = probability
        if samples:
            lo += (1 - anchor_weight) * (samples[math.floor(.05 * len(samples))] - markov_est)
            hi += (1 - anchor_weight) * (samples[math.floor(.95 * len(samples))] - markov_est)
        half_width = (hi - lo) / 2
        center = (hi + lo) / 2
        widened_lo = max(0.0, center - half_width * ci_width_multiplier)
        widened_hi = min(1.0, center + half_width * ci_width_multiplier)

        anchor_weights.append(anchor_weight)
        raw_points.append(
            {
                "price": price,
                "probability": probability,
                "lowerBound": widened_lo,
                "upperBound": widened_hi,
                "source": source,
            }
        )

    # Enforce monotonicity. Anchor points carry more weight than model points, so a
    # conflict adjusts the model around the anchor.
    pooled = enforce_non_increasing(
        [point["probability"] for point in raw_points],
        [1.0 + ANCHOR_POOL_WEIGHT * w for w in anchor_weights],
    )
    for point, value in zip(raw_points, pooled):
        # A model point that pooling moved is no longer pure Markov: label it blend so
        # calibration shifts it (keeping the pooled value) instead of recomputing it.
        if point["source"] == "markov" and abs(value - point["probability"]) > 1e-9:
            point["source"] = "blend"
        # Move the sensitivity band with the pooled estimate at this strike.
        below = max(0., point["probability"] - point["lowerBound"])
        above = max(0., point["upperBound"] - point["probability"])
        point["lowerBound"] = max(0., value - below)
        point["upperBound"] = min(1., value + above)
        point["probability"] = value

    return raw_points
