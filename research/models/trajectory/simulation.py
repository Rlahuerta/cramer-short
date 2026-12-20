"""Monte Carlo trajectory simulation engine.

Mirrors TS logic from src/tools/finance/markov-distribution.ts:
  - Shared MC paths with per-day mixture drift/vol
  - Student-t innovations with jump-diffusion support
  - Monotonically widening confidence intervals
"""

from __future__ import annotations

import math

import numpy as np

from research.models.markov import NUM_STATES, RegimeState, REGIME_STATES, STATE_INDEX
from research.models.markov.core import FORECAST_VOL_SCALE
from research.models.jump_diffusion import JumpEventSpec, jump_drift_compensator
from research.models.trajectory.driftvol import _normalize_state_weight_vector
from research.models.trajectory.types import RegimeStats, TrajectoryPoint


def widen_band_to_width(lower_cents: int, upper_cents: int, min_width_cents: int) -> tuple[int, int]:
    """Widen a band given in whole cents to at least ``min_width_cents`` about its own midpoint,
    keeping the lower bound at >= 1 cent. The width ends exactly at ``min_width_cents``: an odd
    cent goes to the upper bound rather than to both, because an overshoot becomes the next day's
    floor and compounds. Mirrors ``widenBandToWidth`` in
    src/tools/finance/markov-distribution/confidence-intervals.ts."""
    gap = min_width_cents - (upper_cents - lower_cents)
    if gap <= 0:
        return lower_cents, upper_cents
    down = gap // 2
    lower_shortfall = max(0, 1 - (lower_cents - down))
    return lower_cents - down + lower_shortfall, upper_cents + gap - down + lower_shortfall


def compute_trajectory(
    current_price: float,
    days: int,
    P: np.ndarray,
    regime_stats: dict[RegimeState, RegimeStats],
    initial_state: RegimeState,
    momentum_adjustment: float = 0.0,
    n_samples: int = 1000,
    nu: int = 5,
    empirical_daily_vol: float | None = None,
    start_mixture: dict[RegimeState, float] | None = None,
    hmm_override: dict[str, float] | None = None,
    jump_spec: list[JumpEventSpec] | None = None,
    garch_scales: list[float] | None = None,
    uncertainty_ci_scale: float = 1.0,
    random_state: int | None = None,
    drift_scale: float = 1.0,
) -> list[TrajectoryPoint]:
    trajectory: list[TrajectoryPoint] = []
    rng = np.random.default_rng(random_state) if random_state is not None else np.random
    means = np.array([regime_stats[s].mean_return for s in REGIME_STATES])
    stds = np.array([regime_stats[s].std_return for s in REGIME_STATES])
    p = _normalize_state_weight_vector(
        [start_mixture.get(s, 0) for s in REGIME_STATES]
        if start_mixture else np.eye(NUM_STATES)[STATE_INDEX[initial_state]]
    )
    regimes = rng.choice(NUM_STATES, size=n_samples, p=p)
    transition_cdf = np.cumsum(P, axis=1)
    regime_weights_per_day = []
    paths = np.zeros((n_samples, days))
    compensation = jump_drift_compensator(jump_spec or [])
    for d in range(days):
        p = p @ P
        regime_weights_per_day.append(p)
        regimes = (rng.random((n_samples, 1)) >= transition_cdf[regimes, :-1]).sum(axis=1)
        mean = float(p @ means)
        vol = math.sqrt(float(p @ (stds**2 + (means - mean)**2)))
        drift, sigma = mean + momentum_adjustment, vol
        if hmm_override:
            w = hmm_override.get("weight", 0.0)
            drift = w * hmm_override.get("drift", drift) + (1 - w) * drift
            sigma = w * hmm_override.get("vol", sigma) + (1 - w) * sigma
        sigma = max(sigma, empirical_daily_vol or 0) * FORECAST_VOL_SCALE
        if garch_scales and d < len(garch_scales):
            k = garch_scales[d]
            if math.isfinite(k) and k > 0:
                sigma *= k
        # Match the TS inverse-CDF bounds. An unbounded log Student-t
        # innovation has no finite arithmetic price mean.
        z = np.clip(rng.standard_t(nu, n_samples), -50., 50.)
        if nu > 2:
            z *= math.sqrt((nu - 2) / nu)
        residual = (means[regimes] - mean + stds[regimes] * z) / vol if vol > 0 else z
        paths[:, d] = drift * drift_scale - compensation + sigma * residual
        for event in jump_spec or []:
            jump = rng.random(n_samples) < event.daily_intensity
            paths[jump, d] += rng.normal(event.mean_log_jump, event.std_log_jump, int(jump.sum()))
    np.cumsum(paths, axis=1, out=paths)

    prev_width_cents = 0
    for d in range(1, days + 1):
        day_idx = d - 1
        state_weights = regime_weights_per_day[day_idx]

        sigma_n = float(np.std(paths[:, day_idx]))
        prices = current_price * np.exp(paths[:, day_idx])
        prices_sorted = np.sort(prices)

        p5_idx = max(0, int(n_samples * 0.05))
        p95_idx = min(n_samples - 1, int(np.ceil(n_samples * 0.95)) - 1)

        lower_bound = float(prices_sorted[p5_idx])
        upper_bound = float(prices_sorted[p95_idx])

        expected_price = float(prices.mean())

        # Apply uncertainty CI scale by symmetrically widening around the
        # empirical CI midpoint. Scaling from expected_price can shrink one
        # side of a skewed lognormal interval even when widening is requested.
        if abs(uncertainty_ci_scale - 1.0) > 1e-9:
            ci_mid = (lower_bound + upper_bound) / 2.0
            half_width = (upper_bound - lower_bound) / 2.0
            scaled_half = half_width * uncertainty_ci_scale
            lower_bound = max(0.01, ci_mid - scaled_half)
            upper_bound = ci_mid + scaled_half

        # Sample percentiles of the shared paths can narrow day-over-day by sampling noise.
        # Where that happens, widen the band about its own midpoint to the previous day's
        # final width, in whole cents so the rounded output is exactly non-decreasing.
        lower_cents, upper_cents = widen_band_to_width(
            round(lower_bound * 100), round(upper_bound * 100), prev_width_cents
        )
        prev_width_cents = upper_cents - lower_cents

        p_up = float(np.mean(prices > current_price))

        ret = (expected_price - current_price) / current_price
        cumulative_return = f"{(ret * 100):+.1f}%"

        max_weight = -1.0
        regime: RegimeState = initial_state
        for i, state in enumerate(REGIME_STATES):
            if state_weights[i] > max_weight:
                max_weight = float(state_weights[i])
                regime = state

        trajectory.append(
            TrajectoryPoint(
                day=d,
                expected_price=round(expected_price, 2),
                lower_bound=lower_cents / 100,
                upper_bound=upper_cents / 100,
                p_up=round(p_up, 3),
                cumulative_return=cumulative_return,
                regime=regime,
                sigma_n=sigma_n,
                median_price=float(np.median(prices)),
                terminal_prices=tuple(prices.tolist()) if d == days else (),
            )
        )

    return trajectory
