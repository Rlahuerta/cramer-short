"""Markov horizon forecasts and drift/volatility computations.

Mirrors TS logic:
  - Matrix exponentiation for regime probabilities at horizon
  - Regime-weighted drift and volatility
"""

from __future__ import annotations

import math
import numpy as np
from research.models.markov.core import FORECAST_VOL_SCALE, NUM_STATES, RegimeState, REGIME_STATES, STATE_INDEX
from research.models.soft_regime import blend_regime_mixtures


def compute_markov_forecast(
    transition_matrix: np.ndarray,
    current_regime: RegimeState,
    horizon: int,
    *,
    start_mixture: dict[RegimeState, float] | None = None,
    forecast_mixture: dict[RegimeState, float] | None = None,
    soft_transition_blend_weight: float = 0.0,
) -> dict[RegimeState, float]:
    """Compute regime probabilities at a given horizon via matrix exponentiation."""

    P_n = np.linalg.matrix_power(transition_matrix, horizon)

    if start_mixture is None:
        idx = STATE_INDEX[current_regime]
        probs = np.array(P_n[idx], dtype=float)

    else:
        probs = np.zeros(NUM_STATES, dtype=float)
        for state, weight in start_mixture.items():
            probs += float(weight) * P_n[STATE_INDEX[state]]

    if forecast_mixture is not None:
        weight = min(1.0, max(0.0, float(soft_transition_blend_weight)))
        blended = blend_regime_mixtures(
            {
                "bull": float(probs[0]),
                "bear": float(probs[1]),
                "sideways": float(probs[2]),
            },
            forecast_mixture,
            weight,
        )
        probs = np.array([blended["bull"], blended["bear"], blended["sideways"]], dtype=float)

    total = float(np.sum(probs))
    if total > 0:
        probs = probs / total

    return {"bull": float(probs[0]), "bear": float(probs[1]), "sideways": float(probs[2]),}


def _compute_terminal_state_weights(
    horizon: int,
    P: np.ndarray,
    initial_state: RegimeState,
    start_mixture: dict[RegimeState, float] | None = None,
) -> np.ndarray:
    """Compute regime-state probability weights at a horizon via matrix power."""
    P_n = np.linalg.matrix_power(P, horizon)

    if start_mixture is None:
        idx = STATE_INDEX[initial_state]
        return np.array(P_n[idx], dtype=float)

    weights = np.zeros(NUM_STATES, dtype=float)

    for state, w in start_mixture.items():
        weights += float(w) * P_n[STATE_INDEX[state]]

    return weights


def compute_path_integrated_drift(
    horizon: int,
    P: np.ndarray,
    regime_stats: dict[RegimeState, dict[str, float]],
    initial_state: RegimeState,
    start_mixture: dict[RegimeState, float] | None = None,
) -> float:
    """Compute cumulative drift by summing each day's regime-weighted drift."""
    if horizon < 0:
        raise ValueError(f"horizon must be non-negative, got {horizon}")

    total = 0.0
    for d in range(1, horizon + 1):
        weights = _compute_terminal_state_weights(d, P, initial_state, start_mixture)
        total += sum(
            weights[i] * regime_stats[state]["meanReturn"]
            for i, state in enumerate(REGIME_STATES)
        )

    return float(total)


def _path_moments(
    horizon: int, P: np.ndarray, start: np.ndarray, means: np.ndarray,
    stds: np.ndarray, scales: list[float] | None = None,
) -> tuple[float, float, float]:
    """Drift and variance of cumulative emissions, plus the squared scale sum."""
    p = start
    first = np.zeros(NUM_STATES)
    second = np.zeros(NUM_STATES)
    drift = variance_scale = 0.0
    for d in range(horizon):
        p = p @ P
        mean = float(p @ means)
        drift += mean
        scale = scales[d] if scales is not None and d < len(scales) else 1.0
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        variance_scale += scale**2
        delta = (means - mean) * scale
        first = first @ P
        second = second @ P + 2 * first * delta + p * (delta**2 + (stds * scale)**2)
        first += p * delta
    return drift, max(0.0, float(second.sum())), variance_scale


def _compute_horizon_drift_vol(
    horizon: int,
    P: np.ndarray,
    regime_stats: dict[RegimeState, dict[str, float]],
    initial_state: RegimeState,
    start_mixture: dict[RegimeState, float] | None = None,
) -> dict[str, float]:
    """Compute horizon-ahead drift and volatility from regime-weighted stats."""
    start = _compute_terminal_state_weights(0, P, initial_state, start_mixture)
    mu_n, variance, _ = _path_moments(
        horizon, P, start, np.array([regime_stats[s]["meanReturn"] for s in REGIME_STATES]),
        np.array([regime_stats[s]["stdReturn"] for s in REGIME_STATES]),
    )
    return {"mu_n": mu_n, "sigma_n": math.sqrt(variance) * FORECAST_VOL_SCALE}
