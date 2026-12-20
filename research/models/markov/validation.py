"""Out-of-sample R² and validation gates.

Mirrors TS logic:
  - Benchmark-relative walk-forward R²
  - Asset-specific validation thresholds
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from research.models.markov.core import FORECAST_DRIFT_SHRINK, REGIME_STATES, RegimeState
from research.models.markov.forecast import _compute_horizon_drift_vol, _compute_terminal_state_weights
from research.models.markov.regime import classify_regime_series, compute_start_state_mixture, estimate_regime_stats
from research.models.markov.transition import (
    break_matrix, detect_structural_break, estimate_forecast_transition_matrix,
    estimate_conditional_transition_matrices,
)
from research.models.meta_regime import MetaRegimeDetector


def compute_r2_os(
    actual_returns: np.ndarray,
    predicted_returns: np.ndarray,
    baseline: np.ndarray | None = None,
) -> float | None:
    """Compare errors with a causal benchmark, or compute descriptive sample R² when omitted."""
    actuals = np.asarray(actual_returns, dtype=float)
    if len(actuals) < 2:
        return None if baseline is not None else 0.0
    reference = np.mean(actuals) if baseline is None else baseline
    sse = float(np.sum((actuals - predicted_returns)**2))
    denom = float(np.sum((actuals - reference)**2))
    if denom < 1e-14 or not math.isfinite(sse + denom):
        return None if baseline is not None else 0.0
    return 1 - sse / denom


def compute_validation_r2_os(
    asset_type: str,
    horizon: int,
    regime_seq: list[RegimeState],
    log_returns: np.ndarray,
    max_daily_drift: float | None = None,
    transition_decay_override: float | None = None,
    return_threshold_multiplier: float = 0.5,
    estimate_train_matrix: Callable[[list[RegimeState]], np.ndarray] | None = None,
    use_conditional_transitions: bool = False,
    use_start_mixture: bool = False,
    break_threshold: float = 0.05,
    break_policy: str | None = None,
) -> dict:
    """Benchmark-relative R² of the price-only Markov arm on training-only fits."""
    decay = transition_decay_override if transition_decay_override is not None else 0.97

    def fit(states, log_history):
        if estimate_train_matrix is not None:
            return estimate_train_matrix(states)
        if detect_structural_break(states, break_threshold, decay_rate=decay)["detected"]:
            return break_matrix(states, break_policy)
        if use_conditional_transitions:
            env = MetaRegimeDetector().fit(np.expm1(log_history))
            return estimate_conditional_transition_matrices(
                states, env["environment_sequence"], decay_rate=decay,
            )[env["current_environment"]]
        return estimate_forecast_transition_matrix(states)

    def start_mixture(states):
        if not use_start_mixture:
            return None
        return compute_start_state_mixture(states)

    returns = np.asarray(log_returns, dtype=float)
    use_horizon_validator = horizon > 1 and len(returns) >= max(50, 30 + 6 * horizon)
    if use_horizon_validator:
        heldout_days = min(len(returns) - 30, max(12 * horizon, 84))
        if len(returns) >= 30 + heldout_days:
            actuals: list[float] = []
            predicted: list[float] = []
            baseline_preds: list[float] = []
            start_idx = len(returns) - heldout_days
            step = max(1, horizon)

            for start in range(start_idx, len(returns) - horizon + 1, step):
                train_states = classify_regime_series(np.expm1(returns[:start]), return_threshold_multiplier)
                train_returns = returns[:start]
                if len(train_states) < 20 or len(train_returns) < 20:
                    continue

                train_P = fit(train_states, train_returns)
                train_stats = estimate_regime_stats(train_returns, train_states, max_daily_drift)
                last_state = train_states[-1]
                train_mean = float(np.mean(train_returns))
                realized = float(np.sum(returns[start:start + horizon]))

                hv = _compute_horizon_drift_vol(horizon, train_P, train_stats, last_state, start_mixture(train_states))
                actuals.append(realized)
                predicted.append(FORECAST_DRIFT_SHRINK * hv["mu_n"])
                baseline_preds.append(horizon * train_mean)

            if len(actuals) >= 6:
                return {
                    "r2os": compute_r2_os(np.array(actuals), np.array(predicted), np.array(baseline_preds)),
                    "validation_metric": "horizon_return",
                }

    # Daily-return validator (default)
    min_held_out = 20
    if len(regime_seq) >= min_held_out + 30:
        # Thresholds from the training slice only (mirrors markov-distribution.ts).
        train_states = classify_regime_series(np.expm1(returns[:-min_held_out]), return_threshold_multiplier)
        train_returns = returns[:-min_held_out]
        test_returns = returns[-min_held_out:]

        train_P = fit(train_states, train_returns)
        train_stats = estimate_regime_stats(train_returns, train_states, max_daily_drift)
        train_mean = float(np.mean(train_returns))
        last_train_state = train_states[-1]

        preds = []
        for i in range(len(test_returns)):
            weights = _compute_terminal_state_weights(i + 1, train_P, last_train_state, start_mixture(train_states))
            p = sum(
                weights[j] * train_stats[state]["meanReturn"]
                for j, state in enumerate({"bull": 0, "bear": 1, "sideways": 2})
            )
            preds.append(FORECAST_DRIFT_SHRINK * p)

        baseline = [train_mean] * min_held_out
        return {
            "r2os": compute_r2_os(test_returns, np.array(preds), np.array(baseline)),
            "validation_metric": "daily_return",
        }

    return {"r2os": None, "validation_metric": "daily_return"}


def evaluate_validation_acceptability(
    out_of_sample_r2: float | None,
    asset_type: str,
    horizon: int,
    validation_metric: str,
    anchor_quality: str,
    trusted_anchors: int,
) -> bool:
    """Check whether Markov forecast passes out-of-sample validation."""
    has_r2 = out_of_sample_r2 is not None and math.isfinite(out_of_sample_r2)
    # Mirrors markov-distribution.ts: outside crypto, R² alone does not reject a forecast.
    if asset_type != "crypto":
        return has_r2
    has_positive_r2 = has_r2 and out_of_sample_r2 >= -0.01  # type: ignore[operator]

    crypto_short = asset_type == "crypto" and 1 <= horizon <= 14
    r2_neutral_crypto = (
        crypto_short
        and validation_metric == "horizon_return"
        and anchor_quality == "good"
        and trusted_anchors >= 2
        and has_r2
        and out_of_sample_r2 >= -0.04  # type: ignore[operator]
    )
    sparse_crypto_allowed = (
        crypto_short
        and validation_metric == "horizon_return"
        and anchor_quality == "sparse"
        and trusted_anchors >= 1
        and has_r2
        and out_of_sample_r2 >= -0.05  # type: ignore[operator]
    )
    return has_positive_r2 or r2_neutral_crypto or sparse_crypto_allowed


def is_composite_validation_acceptable(
    out_of_sample_r2: float | None,
    asset_type: str,
    horizon: int,
    validation_metric: str,
    anchor_quality: str,
    trusted_anchors: int,
    goodness_of_fit_passes: bool | None = None,
) -> bool:
    """Full composite validation gate."""
    has_r2 = out_of_sample_r2 is not None and math.isfinite(out_of_sample_r2)
    # Mirrors markov-distribution.ts: outside crypto, R² alone does not reject a forecast.
    if asset_type != "crypto":
        return has_r2
    has_positive_r2 = has_r2 and out_of_sample_r2 >= -0.01  # type: ignore[operator]
    if has_positive_r2:
        return True

    crypto_short = asset_type == "crypto" and 1 <= horizon <= 14
    r2_neutral_crypto = (
        crypto_short
        and validation_metric == "horizon_return"
        and anchor_quality == "good"
        and trusted_anchors >= 2
        and has_r2
        and out_of_sample_r2 >= -0.04  # type: ignore[operator]
    )
    if r2_neutral_crypto:
        return True

    sparse_crypto_allowed = (
        crypto_short
        and validation_metric == "horizon_return"
        and anchor_quality == "sparse"
        and trusted_anchors >= 1
        and has_r2
        and out_of_sample_r2 >= -0.05  # type: ignore[operator]
    )
    if sparse_crypto_allowed:
        return True

    composite_crypto_validation = (
        crypto_short
        and validation_metric == "horizon_return"
        and anchor_quality in ("good", "sparse")
        and trusted_anchors >= 1
        and has_r2
        and out_of_sample_r2 >= -0.06  # type: ignore[operator]
    )
    return composite_crypto_validation


def evaluate_model_only_bypass(
    asset_type: str,
    horizon: int,
    trusted_anchors: int,
    out_of_sample_r2: float | None,
    prediction_confidence: float,
) -> dict[str, bool]:
    """Determine whether commodity or crypto model-only emission bypass applies."""
    from research.models.markov.core import (
        COMMODITY_MODEL_ONLY_MIN_CONFIDENCE,
        CRYPTO_MODEL_ONLY_MIN_R2,
    )

    has_r2 = out_of_sample_r2 is not None and math.isfinite(out_of_sample_r2)

    commodity_model_only = (
        asset_type == "commodity"
        and trusted_anchors == 0
        and has_r2  # no R² floor (mirrors markov-distribution.ts)
        and prediction_confidence >= COMMODITY_MODEL_ONLY_MIN_CONFIDENCE
    )

    crypto_model_only = (
        asset_type == "crypto"
        and 1 <= horizon <= 14
        and trusted_anchors == 0
        and has_r2
        and out_of_sample_r2 >= CRYPTO_MODEL_ONLY_MIN_R2  # type: ignore[operator]
    )  # no confidence floor: the score did not rank forecast accuracy (mirrors markov-distribution.ts)

    return {"commodity_model_only": commodity_model_only, "crypto_model_only": crypto_model_only}
