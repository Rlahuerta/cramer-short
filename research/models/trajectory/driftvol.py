"""Horizon drift, volatility and state-weight computation.

Mirrors TS logic from src/tools/finance/markov-distribution.ts:
  - Regime-weighted drift/vol via Markov matrix powers
  - Momentum adjustment, HMM override, GARCH scaling
  - Mixture variance with dominant-state sigma option
"""

from __future__ import annotations

import math

import numpy as np

from research.models.markov import NUM_STATES, RegimeState, REGIME_STATES, STATE_INDEX
from research.models.markov.core import FORECAST_VOL_SCALE
from research.models.markov.forecast import _path_moments
from research.models.trajectory.types import RegimeStats


def _mat_pow(P: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return np.eye(P.shape[0])
    return np.linalg.matrix_power(P, n)


def _normalize_state_weight_vector(weights: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(weights, dtype=float)
    if arr.size != NUM_STATES:
        return np.full(NUM_STATES, 1 / NUM_STATES, dtype=float)
    sanitized = np.where(np.isfinite(arr) & (arr >= 0), arr, 0.0)
    total = float(np.sum(sanitized))
    if total <= 0:
        return np.full(NUM_STATES, 1 / NUM_STATES, dtype=float)
    return sanitized / total


def compute_mixing_weight(second_eigenvalue: float, horizon: int) -> float:
    """Compute the mixing-time weight ρ^horizon where ρ = |λ₂|.

    The exponential-decay formulation exp(-ρ·h) is numerically unstable for
    negative eigenvalues (which can occur in oscillatory Markov chains),
    where it grows unbounded instead of decaying.  Using the power formulation
    guarantees the result stays in [0, 1] for any valid second eigenvalue.
    """
    rho = max(1e-15, float(abs(second_eigenvalue)))
    return math.pow(rho, horizon)


def compute_horizon_drift_vol(
    horizon: int,
    P: np.ndarray,
    regime_stats: dict[RegimeState, RegimeStats],
    initial_state: RegimeState,
    momentum_adjustment: float = 0.0,
    start_mixture: dict[RegimeState, float] | None = None,
    hmm_override: dict[str, float] | None = None,
    regime_specific_sigma: bool = False,
    regime_specific_sigma_threshold: float | None = None,
    garch_scales: list[float] | None = None,
    terminal_state_weights: list[float] | np.ndarray | None = None,
    drift_scale: float = 1.0,
) -> dict[str, float]:
    Pn = _mat_pow(P, horizon)
    if start_mixture:
        chain_weights = np.zeros(NUM_STATES)
        for state, w in start_mixture.items():
            idx = STATE_INDEX[state]
            chain_weights += w * Pn[idx]
        chain_weights = _normalize_state_weight_vector(chain_weights)
    else:
        chain_weights = _normalize_state_weight_vector(Pn[STATE_INDEX[initial_state]])

    if terminal_state_weights is not None:
        state_weights = _normalize_state_weight_vector(terminal_state_weights)
    else:
        state_weights = chain_weights

    mu_obs = sum(
        state_weights[i] * regime_stats[state].mean_return
        for i, state in enumerate(REGIME_STATES)
    )

    start = _normalize_state_weight_vector(
        [start_mixture.get(s, 0) for s in REGIME_STATES]
        if start_mixture else np.eye(NUM_STATES)[STATE_INDEX[initial_state]]
    )
    path_drift, variance, variance_scale = _path_moments(
        horizon, P, start, np.array([regime_stats[s].mean_return for s in REGIME_STATES]),
        np.array([regime_stats[s].std_return for s in REGIME_STATES]), garch_scales,
    )
    dominant_idx = int(np.argmax(state_weights))
    threshold = 0.60 if regime_specific_sigma_threshold is None else regime_specific_sigma_threshold
    if regime_specific_sigma and state_weights[dominant_idx] > threshold:
        variance = variance_scale * regime_stats[REGIME_STATES[dominant_idx]].std_return**2

    # A terminal-weight override (soft regime blend) shifts every day's mean by its
    # deviation from the P-implied terminal mix.
    override_shift = 0.0
    if terminal_state_weights is not None:
        override_shift = mu_obs - sum(
            chain_weights[i] * regime_stats[state].mean_return for i, state in enumerate(REGIME_STATES)
        )

    mu_n = path_drift + horizon * (override_shift + momentum_adjustment)
    sigma_n = math.sqrt(variance)
    if hmm_override:
        w = hmm_override.get("weight", 0.0)
        mu_n = w * horizon * hmm_override.get("drift", mu_obs) + (1 - w) * mu_n
        hmm_sigma = hmm_override["vol"] * math.sqrt(variance_scale) if "vol" in hmm_override else sigma_n
        sigma_n = w * hmm_sigma + (1 - w) * sigma_n

    return {
        "mu_n": mu_n * drift_scale,
        "sigma_n": sigma_n * FORECAST_VOL_SCALE,
    }
