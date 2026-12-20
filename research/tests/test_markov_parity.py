"""Parity tests for Markov module — Python outputs vs TypeScript fixtures."""

import numpy as np
import pytest

from research.models.markov import (
    BtcShortHorizonLivePolicy,
    classify_regime,
    classify_regime_series,
    estimate_transition_matrix,
    detect_structural_break,
    compute_markov_forecast,
    get_btc_short_horizon_live_policy,
    _default_matrix,
    NUM_STATES,
    STATE_INDEX,
    compute_regime_up_rates,
)
from research.models.markov.transition import estimate_conditional_transition_matrices
from research.models.markov.forecast import _compute_horizon_drift_vol, compute_path_integrated_drift
from research.models.soft_regime import one_hot_regime_mixture


@pytest.mark.parametrize("direction", [0, 1, -1])
def test_gain_uses_price_endpoints(direction):
    spot = 439.66
    prices = np.array([440, spot, 438.55, spot + direction * np.spacing(spot)])
    logs = np.log(1 + np.diff(prices) / prices[:-1])
    rates = compute_regime_up_rates(["bear", "bear", "bull"], logs, 2, prices=prices)
    assert rates == {"bear": float(direction > 0), "bull": 0.5, "sideways": 0.5}


# ---------------------------------------------------------------------------
# classify_regime
# ---------------------------------------------------------------------------

def test_classify_regime_bull():
    assert classify_regime(0.015, 0.01) == "bull"


def test_classify_regime_bear():
    assert classify_regime(-0.015, 0.01) == "bear"


def test_classify_regime_sideways_positive():
    assert classify_regime(0.005, 0.01) == "sideways"


def test_classify_regime_sideways_negative():
    assert classify_regime(-0.005, 0.01) == "sideways"


def test_classify_regime_bull_high_vol():
    # 3-state model: high vol ignored, positive return → bull
    assert classify_regime(0.03, 0.025) == "bull"


def test_classify_regime_bear_high_vol():
    assert classify_regime(-0.04, 0.025) == "bear"


def test_classify_regime_boundary_sideways():
    # exactly 1% return with low vol → sideways (strict > threshold)
    assert classify_regime(0.01, 0.01) == "sideways"


# ---------------------------------------------------------------------------
# classify_regime_series / adaptive thresholds
# ---------------------------------------------------------------------------

def test_classify_regime_series_half_median():
    returns = [0.01, -0.02, 0.03, -0.04, 0.05]
    regimes = classify_regime_series(returns)
    # median(|returns|) = 0.03; threshold = 0.5 * 0.03 = 0.015
    assert regimes == ["sideways", "bear", "bull", "bear", "bull"]


def test_classify_regime_series_custom_multiplier():
    returns = [0.01, -0.02, 0.03, -0.04, 0.05]
    baseline = classify_regime_series(returns)
    widened = classify_regime_series(returns, return_threshold_multiplier=1.0)
    # baseline threshold = 0.015; widened = 0.03
    assert widened.count("bull") <= baseline.count("bull")
    assert widened.count("bear") <= baseline.count("bear")


def test_classify_regime_series_minimum_floor():
    returns = [0.0004, -0.0004, 0.0002]
    regimes = classify_regime_series(returns)
    # threshold would be 0.5 * 0.0004 = 0.0002, but floor is 0.001
    assert all(r == "sideways" for r in regimes)


# ---------------------------------------------------------------------------
# estimate_transition_matrix
# ---------------------------------------------------------------------------

def test_estimate_transition_matrix_short_sequence():
    states = ["bull", "bear"] * 5
    m = estimate_transition_matrix(states, alpha=0.1, min_observations=30)
    np.testing.assert_allclose(m, _default_matrix(), atol=1e-10)


def test_estimate_transition_matrix_rows_sum_to_one():
    states = ["bull", "sideways", "bear"] * 20
    m = estimate_transition_matrix(states)
    for row in m:
        assert sum(row) == pytest.approx(1.0, abs=1e-10)


def test_estimate_transition_matrix_dirichlet_smoothing():
    # Only bull→bear transitions, all other pairs never observed
    states = ["bull", "bear"] * 30
    m = estimate_transition_matrix(states, alpha=0.1)
    # Every cell must be > 0 (Dirichlet prior prevents zeros)
    for row in m:
        for v in row:
            assert v > 0


def test_estimate_transition_matrix_self_persistence():
    states = ["bull"] * 60
    m = estimate_transition_matrix(states, alpha=0.1)
    bull_idx = STATE_INDEX["bull"]
    # bull→bull should be > 0.8
    assert m[bull_idx][bull_idx] > 0.8


def test_estimate_forecast_transition_matrix_is_symmetric_dirichlet_posterior():
    # Mirrors transition.ts estimateForecastTransitionMatrix: undecayed counts plus K/3 per cell.
    from research.models.markov.transition import (
        FORECAST_TRANSITION_PRIOR_STRENGTH,
        _default_matrix,
        estimate_forecast_transition_matrix,
    )
    pattern = ["bull", "bull", "bear", "sideways"]
    states = [pattern[i % 4] for i in range(40)]
    counts = np.zeros((NUM_STATES, NUM_STATES))
    for a, b in zip(states, states[1:]):
        counts[STATE_INDEX[a]][STATE_INDEX[b]] += 1
    k = FORECAST_TRANSITION_PRIOR_STRENGTH
    expected = (counts + k / NUM_STATES) / (counts.sum(axis=1, keepdims=True) + k)
    np.testing.assert_allclose(estimate_forecast_transition_matrix(states), expected, atol=1e-12)
    np.testing.assert_allclose(estimate_forecast_transition_matrix(states[:20]), _default_matrix())


def test_estimate_transition_matrix_decay_weights_match_hand_count():
    states = ["bull", "bear", "bull", "sideways"]
    alpha = 0.1
    decay_rate = 0.5
    m = estimate_transition_matrix(
        states,
        alpha=alpha,
        min_observations=0,
        decay_rate=decay_rate,
    )

    expected_counts = np.full((NUM_STATES, NUM_STATES), alpha, dtype=float)
    expected_counts[STATE_INDEX["bull"]][STATE_INDEX["bear"]] += decay_rate**2
    expected_counts[STATE_INDEX["bear"]][STATE_INDEX["bull"]] += decay_rate
    expected_counts[STATE_INDEX["bull"]][STATE_INDEX["sideways"]] += 1.0
    expected = expected_counts / expected_counts.sum(axis=1, keepdims=True)

    np.testing.assert_allclose(m, expected, atol=1e-12)


def test_estimate_transition_matrix_stickiness_shrinkage_opt_in():
    states = ["bull"] * 60
    m = estimate_transition_matrix(
        states,
        alpha=0.1,
        min_observations=0,
        decay_rate=1.0,
        stickiness_shrinkage=True,
    )
    default = _default_matrix()
    bull_idx = STATE_INDEX["bull"]
    raw_bull_count = len(states) - 1
    unsmoothed_bull_diag = (raw_bull_count + 0.1) / (raw_bull_count + NUM_STATES * 0.1)
    stickiness = ((unsmoothed_bull_diag - 0.8) / (1.0 - 0.8)) ** 2
    prior_strength = 10.0 * (1.0 + 9.0 * stickiness)
    lambda_i = raw_bull_count / (raw_bull_count + prior_strength)
    expected_bull_diag = lambda_i * unsmoothed_bull_diag + (1.0 - lambda_i) * default[bull_idx][bull_idx]

    assert m[bull_idx][bull_idx] == pytest.approx(expected_bull_diag, abs=1e-12)
    assert m[bull_idx][bull_idx] < unsmoothed_bull_diag
    assert m[STATE_INDEX["bear"]][STATE_INDEX["bear"]] == pytest.approx(
        default[STATE_INDEX["bear"]][STATE_INDEX["bear"]],
        abs=1e-12,
    )


def test_estimate_transition_matrix_stickiness_uses_base_prior_below_threshold():
    states = ["bull", "bear"] * 30
    m = estimate_transition_matrix(
        states,
        alpha=0.1,
        min_observations=0,
        decay_rate=1.0,
        stickiness_shrinkage=True,
    )
    default = _default_matrix()
    bull_idx = STATE_INDEX["bull"]
    bear_idx = STATE_INDEX["bear"]
    raw_bull_count = 30
    unsmoothed_bull_to_bear = (raw_bull_count + 0.1) / (raw_bull_count + NUM_STATES * 0.1)
    lambda_i = raw_bull_count / (raw_bull_count + 10.0)
    expected_bull_to_bear = (
        lambda_i * unsmoothed_bull_to_bear + (1.0 - lambda_i) * default[bull_idx][bear_idx]
    )

    assert m[bull_idx][bear_idx] == pytest.approx(expected_bull_to_bear, abs=1e-12)


# ---------------------------------------------------------------------------
# estimate_conditional_transition_matrices
# ---------------------------------------------------------------------------

def test_conditional_transition_matrices_raise_on_length_mismatch():
    with pytest.raises(ValueError, match="Length mismatch"):
        estimate_conditional_transition_matrices(["bull", "bear"], ["low_volume"], alpha=0.1, decay_rate=1.0)


def test_conditional_transition_matrices_sparse_environment_falls_back_to_pooled_matrix():
    states = ["bull", "bear"] * 20
    environments = ["thin"] + ["pooled"] * (len(states) - 1)

    matrices = estimate_conditional_transition_matrices(states, environments, alpha=0.1, decay_rate=1.0)
    pooled = estimate_transition_matrix(states, alpha=0.1, decay_rate=1.0)

    np.testing.assert_allclose(matrices["thin"], pooled, atol=1e-12)


def test_conditional_transition_matrices_distinct_environments_with_enough_data_are_distinct():
    states = ["bull"] * 20 + ["bear"] * 20
    environments = ["low_uncertainty"] * 20 + ["high_uncertainty"] * 20

    matrices = estimate_conditional_transition_matrices(states, environments, alpha=0.1, decay_rate=1.0)

    assert matrices.keys() == {"low_uncertainty", "high_uncertainty"}
    assert matrices["low_uncertainty"][STATE_INDEX["bull"]][STATE_INDEX["bull"]] > 0.8
    assert matrices["high_uncertainty"][STATE_INDEX["bear"]][STATE_INDEX["bear"]] > 0.8
    assert not np.allclose(matrices["low_uncertainty"], matrices["high_uncertainty"], atol=1e-12)


def _interleaved_pairs(pairs_per_env: int) -> tuple[list[str], list[str]]:
    """Alternating transitions: env A owns even (bull→bear) pairs, env B odd (bear→bull) ones."""
    states = ["bull" if i % 2 == 0 else "bear" for i in range(2 * pairs_per_env + 1)]
    environments = ["A" if i % 2 == 0 else "B" for i in range(2 * pairs_per_env + 1)]
    return states, environments


def test_conditional_transition_matrices_count_only_own_pairs():
    # Flattening each environment's pairs into a state sequence (the previous
    # implementation) manufactured bear→bull edges inside A and bull→bear
    # edges inside B across pair boundaries.
    pairs_per_env = 16  # 2 entries per pair keeps this above transitionMinObservations (30)
    states, environments = _interleaved_pairs(pairs_per_env)

    matrices = estimate_conditional_transition_matrices(states, environments, alpha=0.1, decay_rate=1.0)

    bull = STATE_INDEX["bull"]
    bear = STATE_INDEX["bear"]
    prior = 1 / NUM_STATES
    observed = (pairs_per_env + 0.1) / (pairs_per_env + 0.3)

    assert matrices["A"][bull][bear] == pytest.approx(observed, abs=1e-12)
    assert matrices["A"][bull][bull] == pytest.approx(0.1 / (pairs_per_env + 0.3), abs=1e-12)
    assert matrices["A"][bear][bull] == pytest.approx(prior, abs=1e-12)
    assert matrices["A"][bear][bear] == pytest.approx(prior, abs=1e-12)

    assert matrices["B"][bear][bull] == pytest.approx(observed, abs=1e-12)
    assert matrices["B"][bull][bear] == pytest.approx(prior, abs=1e-12)
    assert matrices["B"][bull][bull] == pytest.approx(prior, abs=1e-12)


def test_conditional_transition_matrices_weight_pairs_by_recency():
    pairs_per_env = 16
    states, environments = _interleaved_pairs(pairs_per_env)

    matrices = estimate_conditional_transition_matrices(states, environments, alpha=0.1, decay_rate=0.5)

    # Most recent pair weight 1, each step back multiplies by decay_rate.
    weighted = sum(0.5 ** (pairs_per_env - 1 - k) for k in range(pairs_per_env))
    bull = STATE_INDEX["bull"]
    bear = STATE_INDEX["bear"]
    observed = (0.1 + weighted) / (0.1 + weighted + 0.2)

    assert matrices["A"][bull][bear] == pytest.approx(observed, abs=1e-12)
    assert matrices["B"][bear][bull] == pytest.approx(observed, abs=1e-12)
    assert matrices["A"][bear][bull] == pytest.approx(1 / NUM_STATES, abs=1e-12)


# ---------------------------------------------------------------------------
# detect_structural_break
# ---------------------------------------------------------------------------

def test_detect_structural_break_typical():
    # Create a sequence with clear structural change
    first = ["bull", "bull", "bull", "sideways"] * 15
    second = ["bear", "bear", "sideways", "bull"] * 15
    states = first + second
    result = detect_structural_break(states, divergence_threshold=0.05)
    assert result["detected"] is True
    assert result["divergence"] > 0.05
    assert result["first_half_matrix"].shape == (NUM_STATES, NUM_STATES)
    assert result["second_half_matrix"].shape == (NUM_STATES, NUM_STATES)


def test_detect_structural_break_no_break():
    states = ["bull", "sideways", "bear"] * 40
    result = detect_structural_break(states, divergence_threshold=1.0)
    assert result["detected"] is False
    assert result["divergence"] < 1.0


# Regime chains drawn row by row from a transition matrix (TS diagnostics.test.ts).
_IID = [[0.43, 0.30, 0.27]] * 3
_STICKY = [[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]]


def _simulate_regimes(rng, n, first, second=None):
    second = second or first
    states = ["bull", "bear", "sideways"]
    seq, current = [], 0
    for t in range(n):
        row = (first if t < n / 2 else second)[current]
        u = rng.random()
        current = 0 if u < row[0] else 1 if u < row[0] + row[1] else 2
        seq.append(states[current])
    return seq


def _fire_rate(seed, sims, n, first, second=None):
    rng = np.random.default_rng(seed)
    return np.mean([
        detect_structural_break(_simulate_regimes(rng, n, first, second))["detected"]
        for _ in range(sims)
    ])


def test_detect_structural_break_fires_on_about_5pct_of_no_break_sequences():
    # The half-vs-half divergence of decayed fits alone fired on ~95% of these.
    assert _fire_rate(301, 400, 300, _IID) < 0.09
    assert _fire_rate(302, 400, 300, _STICKY) < 0.09


def test_detect_structural_break_detects_change_in_dynamics():
    assert _fire_rate(303, 100, 300, _IID, _STICKY) > 0.9


def test_get_btc_short_horizon_live_policy_matches_ts_horizons():
    assert get_btc_short_horizon_live_policy("ETH-USD", 1) is None
    assert get_btc_short_horizon_live_policy("BTC-USD", 30) is None
    assert get_btc_short_horizon_live_policy("BTC-USD", 1) == BtcShortHorizonLivePolicy(
        history_days=252,
        break_divergence_threshold=0.10,
        rerun_on_break=True,
        rerun_window_days=60,
    )
    assert get_btc_short_horizon_live_policy("BTC", 3) == BtcShortHorizonLivePolicy(
        history_days=252,
        break_divergence_threshold=0.15,
        rerun_on_break=True,
        rerun_window_days=45,
    )
    assert get_btc_short_horizon_live_policy("BTC-USD", 2) == BtcShortHorizonLivePolicy(
        history_days=252,
        break_divergence_threshold=0.15,
        rerun_on_break=True,
        rerun_window_days=120,
    )
    assert get_btc_short_horizon_live_policy("BTC-USD", 14) == BtcShortHorizonLivePolicy(
        history_days=252,
        break_divergence_threshold=0.08,
        rerun_on_break=False,
        rerun_window_days=None,
    )


# ---------------------------------------------------------------------------
# GOLD short-horizon live policy
# ---------------------------------------------------------------------------

def test_get_gold_short_horizon_live_policy_ultra_short():
    from research.models.markov import get_gold_short_horizon_live_policy
    for h in (1, 2, 3):
        p = get_gold_short_horizon_live_policy("GLD", h)
        assert p.break_divergence_threshold == 0.12
        assert p.rerun_on_break is False
        assert p.history_days == 252


def test_get_gold_short_horizon_live_policy_standard():
    from research.models.markov import get_gold_short_horizon_live_policy
    for h in (4, 7, 14):
        p = get_gold_short_horizon_live_policy("GLD", h)
        assert p.break_divergence_threshold == 0.15
        assert p.rerun_on_break is False


def test_get_gold_short_horizon_live_policy_rejects_non_gold():
    from research.models.markov import get_gold_short_horizon_live_policy
    assert get_gold_short_horizon_live_policy("SPY", 7) is None
    assert get_gold_short_horizon_live_policy("BTC-USD", 7) is None
    assert get_gold_short_horizon_live_policy("GLD", 30) is None
    assert get_gold_short_horizon_live_policy("GLD", 0) is None


def test_get_gold_short_horizon_live_policy_rejects_barrick_gold_ticker():
    from research.models.markov import get_gold_short_horizon_live_policy
    assert get_gold_short_horizon_live_policy("GLD", 7) is not None
    assert get_gold_short_horizon_live_policy("GOLD", 7) is None
    assert get_gold_short_horizon_live_policy("gld", 2) is not None


# ---------------------------------------------------------------------------
# compute_markov_forecast
# ---------------------------------------------------------------------------

def test_compute_markov_forecast_default_matrix():
    P = _default_matrix(diagonal=0.6)
    forecast = compute_markov_forecast(P, "bull", 1)
    assert forecast["bull"] > forecast["bear"]
    assert forecast["bull"] > forecast["sideways"]
    assert sum(forecast.values()) == pytest.approx(1.0, abs=1e-10)


def test_compute_markov_forecast_long_horizon():
    P = _default_matrix(diagonal=0.6)
    forecast = compute_markov_forecast(P, "bull", 100)
    # Long horizon → uniform stationary distribution ≈ 1/3 each
    for v in forecast.values():
        assert v == pytest.approx(1 / 3, abs=1e-2)


def test_compute_markov_forecast_from_each_state():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.2, 0.3, 0.5]])
    for state in ["bull", "bear", "sideways"]:
        forecast = compute_markov_forecast(P, state, 1)
        idx = STATE_INDEX[state]
        assert forecast[state] == pytest.approx(P[idx][idx], abs=1e-10)


def test_compute_markov_forecast_horizon_zero_returns_current_state():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.2, 0.3, 0.5]])
    forecast = compute_markov_forecast(P, "bear", 0)
    assert forecast == pytest.approx({"bull": 0.0, "bear": 1.0, "sideways": 0.0}, abs=1e-12)


def test_compute_markov_forecast_matches_matrix_power_for_soft_start():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    start = {"bull": 0.25, "bear": 0.5, "sideways": 0.25}
    forecast = compute_markov_forecast(P, "bull", 3, start_mixture=start)

    start_vector = np.array([start["bull"], start["bear"], start["sideways"]])
    expected = start_vector @ np.linalg.matrix_power(P, 3)

    assert forecast["bull"] == pytest.approx(expected[0], abs=1e-12)
    assert forecast["bear"] == pytest.approx(expected[1], abs=1e-12)
    assert forecast["sideways"] == pytest.approx(expected[2], abs=1e-12)


def test_compute_markov_forecast_supports_soft_start_mixture():
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.25, 0.25, 0.5]])
    hard = compute_markov_forecast(P, "bull", 1)
    soft = compute_markov_forecast(
        P,
        "bull",
        1,
        start_mixture={"bull": 0.5, "bear": 0.0, "sideways": 0.5},
    )
    assert sum(soft.values()) == pytest.approx(1.0, abs=1e-10)
    assert soft["sideways"] > hard["sideways"]


def test_compute_markov_forecast_supports_soft_forecast_blend():
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.25, 0.25, 0.5]])
    base = compute_markov_forecast(P, "bull", 1, start_mixture=one_hot_regime_mixture("bull"))
    blended = compute_markov_forecast(
        P,
        "bull",
        1,
        start_mixture=one_hot_regime_mixture("bull"),
        forecast_mixture={"bull": 0.2, "bear": 0.3, "sideways": 0.5},
        soft_transition_blend_weight=0.6,
    )
    assert sum(blended.values()) == pytest.approx(1.0, abs=1e-10)
    assert blended["sideways"] > base["sideways"]


# ---------------------------------------------------------------------------
# compute_path_integrated_drift
# ---------------------------------------------------------------------------

def test_compute_path_integrated_drift_rejects_negative_horizon():
    P = np.eye(NUM_STATES)
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }

    with pytest.raises(ValueError, match="horizon must be non-negative"):
        compute_path_integrated_drift(-1, P, regime_stats, "bull")


def test_compute_path_integrated_drift_zero_horizon_returns_zero():
    P = np.eye(NUM_STATES)
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }

    assert compute_path_integrated_drift(0, P, regime_stats, "bull") == 0.0


def test_compute_path_integrated_drift_horizon_one_matches_single_step_terminal_drift():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }

    result = compute_path_integrated_drift(1, P, regime_stats, "bull")
    expected = 0.7 * 0.02 + 0.2 * -0.01 + 0.1 * 0.004

    assert result == pytest.approx(expected, abs=1e-12)


def test_compute_path_integrated_drift_differs_from_terminal_snapshot_for_non_degenerate_chain():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }

    result = compute_path_integrated_drift(3, P, regime_stats, "bull")
    means = np.array([regime_stats[state]["meanReturn"] for state in ("bull", "bear", "sideways")])
    expected = sum(float(np.array([1.0, 0.0, 0.0]) @ np.linalg.matrix_power(P, d) @ means) for d in range(1, 4))
    terminal_snapshot = 3 * float(np.array([1.0, 0.0, 0.0]) @ np.linalg.matrix_power(P, 3) @ means)

    assert result == pytest.approx(expected, abs=1e-12)
    assert result != pytest.approx(terminal_snapshot, abs=1e-6)


def test_compute_path_integrated_drift_supports_soft_start_mixture():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }
    start = {"bull": 0.25, "bear": 0.5, "sideways": 0.25}

    result = compute_path_integrated_drift(2, P, regime_stats, "bull", start)
    means = np.array([regime_stats[state]["meanReturn"] for state in ("bull", "bear", "sideways")])
    start_vector = np.array([start["bull"], start["bear"], start["sideways"]])
    expected = sum(float(start_vector @ np.linalg.matrix_power(P, d) @ means) for d in range(1, 3))

    assert result == pytest.approx(expected, abs=1e-12)


def test_compute_horizon_drift_vol_uses_path_integrated_drift():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    regime_stats = {
        "bull": {"meanReturn": 0.02, "stdReturn": 0.01},
        "bear": {"meanReturn": -0.01, "stdReturn": 0.015},
        "sideways": {"meanReturn": 0.004, "stdReturn": 0.005},
    }

    result = _compute_horizon_drift_vol(5, P, regime_stats, "bull")

    assert result["mu_n"] == pytest.approx(compute_path_integrated_drift(5, P, regime_stats, "bull"), abs=1e-12)


# ---------------------------------------------------------------------------
# _default_matrix
# ---------------------------------------------------------------------------

def test_default_matrix_rows_sum_to_one():
    m = _default_matrix()
    for row in m:
        assert sum(row) == pytest.approx(1.0, abs=1e-10)


def test_default_matrix_diagonal_value():
    m = _default_matrix(diagonal=0.6)
    off_diag = (1.0 - 0.6) / (NUM_STATES - 1)
    for i in range(NUM_STATES):
        for j in range(NUM_STATES):
            expected = 0.6 if i == j else off_diag
            assert m[i][j] == pytest.approx(expected, abs=1e-10)


def test_default_matrix_symmetry():
    m = _default_matrix()
    for i in range(NUM_STATES):
        for j in range(NUM_STATES):
            assert m[i][j] == pytest.approx(m[j][i], abs=1e-10)


def test_default_matrix_diagonal_matches_ts_default():
    """Default _default_matrix() must use diag=0.6 matching TS buildDefaultMatrix."""
    from research.models.markov import _default_matrix, NUM_STATES
    m = _default_matrix()
    off_diag = (1.0 - 0.6) / (NUM_STATES - 1)
    for i in range(NUM_STATES):
        for j in range(NUM_STATES):
            expected = 0.6 if i == j else off_diag
            assert m[i][j] == pytest.approx(expected, abs=1e-10)


# ---------------------------------------------------------------------------
# Entropy-based soft regime blending (Blake et al. 2510.03236)
# ---------------------------------------------------------------------------


class TestRegimeEntropy:
    def test_uniform_mixture_entropy_is_one(self):
        """Normalized entropy of uniform 3-state mixture = 1.0."""
        from research.models.markov import compute_regime_entropy
        h = compute_regime_entropy({"bull": 1/3, "bear": 1/3, "sideways": 1/3})
        assert h == pytest.approx(1.0, abs=1e-10)

    def test_pure_state_entropy_is_zero(self):
        """Normalized entropy of pure state mixture = 0.0."""
        from research.models.markov import compute_regime_entropy
        h = compute_regime_entropy({"bull": 1.0, "bear": 0.0, "sideways": 0.0})
        assert h == pytest.approx(0.0, abs=1e-10)

    def test_partial_mixture_entropy_between_zero_and_one(self):
        """Normalized entropy of 50-25-25 mixture is between 0 and 1."""
        from research.models.markov import compute_regime_entropy
        h = compute_regime_entropy({"bull": 0.5, "bear": 0.25, "sideways": 0.25})
        assert 0.3 < h < 0.99


class TestSoftRegimeConfidence:
    def test_zero_entropy_returns_full_confidence(self):
        """At zero entropy, confidence multiplier = 1.0."""
        from research.models.markov import soft_regime_confidence_multiplier
        m = soft_regime_confidence_multiplier(0.0)
        assert m == pytest.approx(1.0)

    def test_max_entropy_returns_floor(self):
        """At max entropy, confidence multiplier = 0.65 (floor)."""
        from research.models.markov import soft_regime_confidence_multiplier
        m = soft_regime_confidence_multiplier(1.0)
        assert m == pytest.approx(0.65, abs=1e-10)

    def test_half_entropy_between_floor_and_one(self):
        """At 50% entropy, confidence between 0.65 and 1.0."""
        from research.models.markov import soft_regime_confidence_multiplier
        m = soft_regime_confidence_multiplier(0.5)
        assert 0.65 < m < 1.0


class TestSoftRegimeCiScale:
    def test_zero_entropy_returns_base_scale(self):
        """At zero entropy, CI scale = 1.0."""
        from research.models.markov import soft_regime_ci_scale
        s = soft_regime_ci_scale(0.0)
        assert s == pytest.approx(1.0)

    def test_max_entropy_returns_widest_scale(self):
        """At max entropy, CI scale = 1.35."""
        from research.models.markov import soft_regime_ci_scale
        s = soft_regime_ci_scale(1.0)
        assert s == pytest.approx(1.35, abs=1e-10)

    def test_half_entropy_scales_modestly(self):
        """At 50% entropy, CI scale = 1.175."""
        from research.models.markov import soft_regime_ci_scale
        s = soft_regime_ci_scale(0.5)
        assert s == pytest.approx(1.175, abs=1e-10)


class TestAdjustHmmWeight:
    def test_zero_entropy_preserves_weight(self):
        """At zero entropy, HMM weight unchanged."""
        from research.models.markov import adjust_hmm_weight
        w = adjust_hmm_weight(0.7, 0.0)
        assert w == pytest.approx(0.7)

    def test_max_entropy_halves_weight(self):
        """At max entropy, HMM weight = weight * max(0.5, 1 - entropy*0.4) = 0.48."""
        from research.models.markov import adjust_hmm_weight
        w = adjust_hmm_weight(0.8, 1.0)
        assert w == pytest.approx(0.48, abs=1e-10)

    def test_high_entropy_attenuates_weight(self):
        """Higher entropy reduces HMM influence on forecast."""
        from research.models.markov import adjust_hmm_weight
        w_low = adjust_hmm_weight(0.5, 0.2)
        w_high = adjust_hmm_weight(0.5, 0.8)
        assert w_low > w_high


# ---------------------------------------------------------------------------
# R² out-of-sample validation
# ---------------------------------------------------------------------------

class TestComputeR2OS:
    def test_perfect_predictions_returns_one(self):
        from research.models.markov import compute_r2_os
        import numpy as np
        actuals = np.array([1.0, 2.0, 3.0])
        predicted = np.array([1.0, 2.0, 3.0])
        assert compute_r2_os(actuals, predicted) == pytest.approx(1.0)

    def test_mean_predictions_returns_zero(self):
        from research.models.markov import compute_r2_os
        import numpy as np
        actuals = np.array([1.0, 2.0, 3.0])
        predicted = np.array([2.0, 2.0, 2.0])
        assert compute_r2_os(actuals, predicted) == pytest.approx(0.0, abs=1e-10)

    def test_worse_than_mean_returns_negative(self):
        from research.models.markov import compute_r2_os
        import numpy as np
        actuals = np.array([1.0, 2.0, 3.0])
        predicted = np.array([10.0, 10.0, 10.0])
        assert compute_r2_os(actuals, predicted) < 0.0

    def test_too_short_arrays_return_zero(self):
        from research.models.markov import compute_r2_os
        import numpy as np
        assert compute_r2_os(np.array([1.0]), np.array([1.0])) == 0.0

    def test_constant_actuals_return_zero(self):
        from research.models.markov import compute_r2_os
        import numpy as np
        actuals = np.array([5.0, 5.0, 5.0])
        predicted = np.array([1.0, 2.0, 3.0])
        assert compute_r2_os(actuals, predicted) == 0.0


class TestComputeValidationR2OS:
    def test_daily_return_path_returns_relative_r2(self):
        from research.models.markov import (
            compute_validation_r2_os, classify_regime_series,
        )
        import numpy as np
        rng = np.random.RandomState(42)
        returns = rng.randn(80) * 0.02
        states = classify_regime_series(returns)
        result = compute_validation_r2_os("equity", 1, states, returns)
        assert result["validation_metric"] == "daily_return"
        assert result["r2os"] is not None
        assert isinstance(result["r2os"], float)

    def test_insufficient_data_returns_null(self):
        from research.models.markov import (
            compute_validation_r2_os, classify_regime_series,
        )
        import numpy as np
        rng = np.random.RandomState(42)
        short_returns = rng.randn(20) * 0.02
        states = classify_regime_series(short_returns)
        result = compute_validation_r2_os("equity", 1, states, short_returns)
        assert result["r2os"] is None

    def test_horizon_validator_classifies_each_training_slice_without_later_days(self):
        # Mirrors markov-distribution.ts: blocks start at 30, 44, ..., 128, so returns 142..149 are in no
        # training slice and no realised block; inflating them must not change the validation R².
        from research.models.markov import compute_validation_r2_os, classify_regime_series
        import numpy as np
        i = np.arange(150)
        simple = 0.02 * np.sin(0.7 * i) + 0.01 * np.cos(1.3 * i)

        def r2os(tail_scale):
            s = simple.copy()
            s[142:] *= tail_scale
            return compute_validation_r2_os("crypto", 14, classify_regime_series(s), np.log1p(s))["r2os"]

        assert r2os(1.0) is not None
        assert r2os(8.0) == r2os(1.0)

    def test_validator_fits_the_given_matrix_estimator_on_the_training_slice(self):
        # Mirrors markov-distribution.ts: the gate validates the estimator behind the forecast's matrix.
        from research.models.markov import compute_validation_r2_os, classify_regime_series
        from research.models.markov.transition import estimate_forecast_transition_matrix
        import numpy as np
        returns = 0.012 * np.sin(0.9 * np.arange(150))
        fitted: list[int] = []

        def spy(states):
            fitted.append(len(states))
            return estimate_forecast_transition_matrix(states)

        compute_validation_r2_os(
            "equity", 1, classify_regime_series(returns), np.log1p(returns), estimate_train_matrix=spy,
        )
        assert fitted == [130]

    def test_daily_validator_classifies_the_training_slice_without_held_out_days(self):
        # Mirrors markov-distribution.ts: 130 calm days then 20 volatile held-out ones; the training regimes
        # come from the training slice's own thresholds.
        from research.models.markov import compute_validation_r2_os, classify_regime_series
        from research.models.markov.transition import estimate_forecast_transition_matrix
        import numpy as np
        i = np.arange(150)
        simple = np.where(i < 130, 0.004, 0.03) * np.sin(0.9 * i + 0.3)
        fitted: list[list[str]] = []

        def spy(states):
            fitted.append(list(states))
            return estimate_forecast_transition_matrix(states)

        compute_validation_r2_os(
            "equity", 1, classify_regime_series(simple), np.log1p(simple), estimate_train_matrix=spy,
        )
        assert fitted == [classify_regime_series(np.expm1(np.log1p(simple[:130])))]

    def test_horizon_return_path_for_crypto(self):
        from research.models.markov import (
            compute_validation_r2_os, classify_regime_series,
        )
        import numpy as np
        rng = np.random.RandomState(42)
        returns = rng.randn(150) * 0.03
        states = classify_regime_series(returns)
        result = compute_validation_r2_os("crypto", 7, states, returns)
        assert result["validation_metric"] in ("daily_return", "horizon_return")
        # With enough data, should produce a result
        assert result["r2os"] is not None


# ---------------------------------------------------------------------------
# evaluate_validation_acceptability
# ---------------------------------------------------------------------------

class TestEvaluateValidationAcceptability:
    def test_positive_r2_always_acceptable(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(0.05, "equity", 7, "daily_return", "good", 3) is True

    def test_non_crypto_is_not_rejected_on_r2_alone(self):
        # Mirrors markov-distribution.ts: R² did not separate better from worse non-crypto forecasts.
        from research.models.markov import evaluate_validation_acceptability, is_composite_validation_acceptable
        assert evaluate_validation_acceptability(-0.5, "equity", 7, "daily_return", "good", 3) is True
        assert evaluate_validation_acceptability(-0.5, "commodity", 7, "daily_return", "good", 3) is True
        assert evaluate_validation_acceptability(-0.02, "crypto", 7, "daily_return", "good", 3) is False
        assert is_composite_validation_acceptable(-0.5, "equity", 7, "daily_return", "good", 2, True) is True
        assert is_composite_validation_acceptable(None, "equity", 7, "daily_return", "good", 2, True) is False
        assert is_composite_validation_acceptable(-0.5, "crypto", 7, "daily_return", "good", 2, True) is False

    def test_crypto_good_anchors_r2_neutral(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(-0.03, "crypto", 7, "horizon_return", "good", 2) is True

    def test_crypto_good_anchors_below_r2_threshold(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(-0.05, "crypto", 7, "horizon_return", "good", 2) is False

    def test_crypto_sparse_anchors_r2_tolerance(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(-0.04, "crypto", 7, "horizon_return", "sparse", 1) is True

    def test_crypto_sparse_anchors_below_r2_threshold(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(-0.06, "crypto", 7, "horizon_return", "sparse", 1) is False

    def test_null_r2_rejected(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(None, "equity", 7, "daily_return", "good", 3) is False

    def test_r2_exactly_at_threshold_accepted(self):
        from research.models.markov import evaluate_validation_acceptability
        assert evaluate_validation_acceptability(-0.01, "equity", 7, "daily_return", "good", 3) is True


# ---------------------------------------------------------------------------
# evaluate_model_only_bypass
# ---------------------------------------------------------------------------

class TestEvaluateModelOnlyBypass:
    def test_zero_anchor_commodity_bypass(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("commodity", 7, 0, -0.01, 0.20)
        assert result["commodity_model_only"] is True
        assert result["crypto_model_only"] is False

    def test_zero_anchor_crypto_bypass(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("crypto", 7, 0, -0.02, 0.20)
        assert result["commodity_model_only"] is False
        assert result["crypto_model_only"] is True

    def test_commodity_low_r2_still_bypasses(self):
        # Mirrors markov-distribution.ts: commodity model-only emission no longer has an R² floor.
        from research.models.markov import evaluate_model_only_bypass
        assert evaluate_model_only_bypass("commodity", 7, 0, -0.5, 0.20)["commodity_model_only"] is True
        assert evaluate_model_only_bypass("commodity", 7, 0, None, 0.20)["commodity_model_only"] is False

    def test_commodity_below_confidence_rejected(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("commodity", 7, 0, -0.01, 0.10)
        assert result["commodity_model_only"] is False

    def test_crypto_model_only_ignores_the_confidence_score(self):
        # Mirrors markov-distribution.ts: the score did not rank forecast accuracy (2026-11-25).
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("crypto", 7, 0, -0.02, 0.15)
        assert result["crypto_model_only"] is True

    def test_has_anchors_disables_bypass(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("commodity", 7, 1, 0.05, 0.30)
        assert result["commodity_model_only"] is False
        assert result["crypto_model_only"] is False

    def test_non_commodity_non_crypto_no_bypass(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("equity", 7, 0, 0.05, 0.30)
        assert result["commodity_model_only"] is False
        assert result["crypto_model_only"] is False

    def test_null_r2_no_bypass(self):
        from research.models.markov import evaluate_model_only_bypass
        result = evaluate_model_only_bypass("commodity", 7, 0, None, 0.30)
        assert result["commodity_model_only"] is False


# ---------------------------------------------------------------------------
# evaluate_can_emit_canonical
# ---------------------------------------------------------------------------

class TestEvaluateCanEmitCanonical:
    def test_all_conditions_met(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(3, "good", True, False, False) is True

    def test_anchor_based_pass(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(1, "good", True, False, False) is True

    def test_model_only_commodity_pass(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(0, "sparse", False, True, False) is True

    def test_model_only_crypto_pass(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(0, "sparse", False, False, True) is True

    def test_sparse_crypto_pass(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(1, "sparse", False, False, False, True) is True

    def test_no_anchors_no_bypass_fails(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(0, "sparse", False, False, False) is False

    def test_bad_quality_anchors_fails(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(0, "sparse", False, False, False) is False

    def test_validation_fails_no_bypass_fails(self):
        from research.models.markov import evaluate_can_emit_canonical
        assert evaluate_can_emit_canonical(3, "good", False, False, False) is False


class TestContextOnlyCanonical:
    def test_crypto_short_horizon_requires_missing_validation_and_good_anchors(self):
        from research.models.markov import should_emit_context_only_canonical

        assert should_emit_context_only_canonical(
            "BTC-USD",
            "crypto",
            7,
            None,
            "good",
            2,
            True,
        ) is True

    def test_validation_present_blocks_context_only_emission(self):
        from research.models.markov import should_emit_context_only_canonical

        assert should_emit_context_only_canonical(
            "BTC-USD",
            "crypto",
            7,
            -0.01,
            "good",
            2,
            True,
        ) is False


class TestProbabilityCalibration:
    def test_probability_calibration_shrinks_and_preserves_monotonicity(self):
        from research.models.markov import calibrate_probabilities

        distribution = [
            {"price": 90.0, "probability": 0.92, "lowerBound": 0.88, "upperBound": 0.96, "source": "markov"},
            {"price": 100.0, "probability": 0.58, "lowerBound": 0.52, "upperBound": 0.64, "source": "markov"},
            {"price": 110.0, "probability": 0.12, "lowerBound": 0.08, "upperBound": 0.16, "source": "markov"},
        ]
        calibrated = calibrate_probabilities(distribution, base_rate=0.5)

        assert calibrated[0]["probability"] >= calibrated[1]["probability"] >= calibrated[2]["probability"]
        assert calibrated[1]["probability"] < distribution[1]["probability"]
        assert calibrated[2]["probability"] > distribution[2]["probability"]

    def test_drift_based_calibration_moves_probabilities_consistently(self):
        from research.models.markov import calibrate_probabilities

        distribution = [
            {"price": 90.0, "probability": 0.80, "lowerBound": 0.75, "upperBound": 0.85, "source": "markov"},
            {"price": 100.0, "probability": 0.55, "lowerBound": 0.50, "upperBound": 0.60, "source": "blend"},
            {"price": 110.0, "probability": 0.20, "lowerBound": 0.15, "upperBound": 0.25, "source": "markov"},
        ]
        calibrated = calibrate_probabilities(
            distribution,
            current_price=100.0,
            drift_n=0.02,
            vol_n=0.15,
            base_rate=0.65,
        )

        assert calibrated[0]["probability"] >= calibrated[1]["probability"] >= calibrated[2]["probability"]
        assert 0 <= calibrated[1]["lowerBound"] <= calibrated[1]["probability"] <= calibrated[1]["upperBound"] <= 1


class TestPredictionConfidenceBreakdown:
    def test_rebalanced_short_horizon_uses_anchor_and_r2_bonuses(self):
        from research.models.markov import compute_prediction_confidence_breakdown

        breakdown = compute_prediction_confidence_breakdown(
            p_up=0.60,
            ensemble_consensus=2,
            hmm_converged=True,
            regime_run_length=20,
            structural_break=False,
            asset_type="crypto",
            momentum_agreement=0.75,
            calibrated_p_up=0.60,
            base_rate=0.70,
            trusted_anchors=2,
            horizon_days=7,
            out_of_sample_r2=0.0,
            confidence_mode="rebalanced",
        )

        assert breakdown["components"]["nearZeroR2Bonus"] == pytest.approx(0.08)
        assert breakdown["components"]["anchorSupport"] == pytest.approx(0.05)
        assert breakdown["multipliers"]["assetType"] == pytest.approx(0.92)
        assert 0 < breakdown["total"] <= 1

    def test_divergence_weighted_break_uses_mild_penalty(self):
        from research.models.markov import compute_prediction_confidence_breakdown

        breakdown = compute_prediction_confidence_breakdown(
            p_up=0.65,
            ensemble_consensus=3,
            hmm_converged=True,
            regime_run_length=20,
            structural_break=True,
            asset_type="equity",
            confidence_mode="legacy",
            break_confidence_policy="divergence_weighted",
            structural_break_divergence=0.07,
        )

        assert breakdown["multipliers"]["structuralBreak"] == pytest.approx(0.80)


class TestActionSignalMirror:
    def test_action_signal_returns_buy_for_upside_skew(self):
        from research.models.markov import compute_action_signal

        distribution = [
            {"price": 90.0, "probability": 1.0},
            {"price": 100.0, "probability": 0.85},
            {"price": 110.0, "probability": 0.65},
            {"price": 120.0, "probability": 0.35},
            {"price": 130.0, "probability": 0.10},
        ]
        signal = compute_action_signal(
            distribution,
            100.0,
            horizon=7,
            recent_vol=0.02,
            asset_type="crypto",
        )

        assert signal["recommendation"] == "BUY"
        assert signal["buyProbability"] > signal["sellProbability"]
        assert signal["actionLevels"]["medianPrice"] >= 100.0

    def test_action_signal_short_horizon_scenario_override_can_promote_hold(self):
        from research.models.markov import compute_action_signal

        distribution = [
            {"price": 95.0, "probability": 0.98},
            {"price": 100.0, "probability": 0.60},
            {"price": 105.0, "probability": 0.22},
            {"price": 110.0, "probability": 0.03},
        ]
        signal = compute_action_signal(
            distribution,
            100.0,
            horizon=7,
            recent_vol=0.40,
            asset_type="crypto",
            scenarios={
                "pUp": 0.56,
                "buckets": [
                    {"probability": 0.05},
                    {"probability": 0.10},
                    {"probability": 0.20},
                    {"probability": 0.25},
                    {"probability": 0.40},
                ],
            },
        )

        assert signal["baseRecommendation"] == "HOLD"
        assert signal["recommendation"] == "BUY"
        assert signal["recommendationSource"] == "short_horizon_scenario"


class TestBtcShortHorizonGuards:
    def test_confidence_cap_downgrades_high_break_case(self):
        from research.models.markov import cap_btc_short_horizon_confidence

        assert cap_btc_short_horizon_confidence(
            "BTC-USD",
            7,
            True,
            0.01,
            "HIGH",
        ) == "MEDIUM"

    def test_confidence_cap_keeps_high_when_validation_is_good(self):
        # The confidence score is not consulted (mirrors markov-distribution.ts).
        from research.models.markov import cap_btc_short_horizon_confidence

        assert cap_btc_short_horizon_confidence("BTC-USD", 7, True, 0.10, "HIGH") == "HIGH"

    def test_composite_crypto_validation_accepts_sparse_anchor_with_fit_support(self):
        # The confidence score is not consulted (mirrors markov-distribution.ts).
        from research.models.markov import is_composite_validation_acceptable

        assert is_composite_validation_acceptable(-0.055, "crypto", 14, "horizon_return", "sparse", 1, True) is True


# ---------------------------------------------------------------------------
# compute_regime_up_rates
# ---------------------------------------------------------------------------

class TestComputeRegimeUpRates:
    def test_h1_matches_daily_positive_fraction(self):
        """At horizon=1, cumulative log return = single log return, so the
        regime up-rate should equal the daily positive fraction."""
        regimes = ["bull", "bull", "bear", "sideways", "bull"]
        log_returns = np.array([0.01, 0.02, -0.01, 0.00, 0.015])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1)
        # max_start = 5 - 1 = 4
        # i=0 (bull): log_ret[1] = 0.02 > 0 → up
        # i=1 (bull): log_ret[2] = -0.01 < 0 → down
        # i=2 (bear): log_ret[3] = 0.00 → down
        # i=3 (sideways): log_ret[4] = 0.015 > 0 → up
        # bull: 1 up / 2 = 0.5, bear: 0/1 = 0.0, sideways: 1/1 = 1.0
        assert rates["bull"] == pytest.approx(0.5, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.0, abs=1e-10)
        assert rates["sideways"] == pytest.approx(1.0, abs=1e-10)

    def test_h2_cumulative_vs_daily(self):
        """At horizon=2, the cumulative log return over 2 days determines the
        up-rate, which can differ from the daily positive fraction."""
        regimes = ["bull", "bull", "bear", "sideways", "bull"]
        log_returns = np.array([0.01, 0.02, -0.01, 0.00, 0.015])
        # max_start = 5 - 2 = 3
        # i=0 (bull): cum = 0.02 + (-0.01) = 0.01 > 0 → up
        # i=1 (bull): cum = -0.01 + 0.00 = -0.01 < 0 → down
        # i=2 (bear): cum = 0.00 + 0.015 = 0.015 > 0 → up
        # i=3 (sideways): not reached (max_start=3)
        rates = compute_regime_up_rates(regimes, log_returns, horizon=2)
        assert rates["bull"] == pytest.approx(0.5, abs=1e-10)
        assert rates["bear"] == pytest.approx(1.0, abs=1e-10)
        assert rates["sideways"] == pytest.approx(0.5, abs=1e-10)

    def test_no_data_returns_uninformative(self):
        """When a regime never appears, up-rate defaults to 0.5."""
        regimes = ["bull", "bull", "bull"]
        log_returns = np.array([0.01, 0.02, 0.03])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1)
        # max_start = 3 - 1 = 2
        # i=0 (bull): log_ret[1] = 0.02 > 0 → up
        # i=1 (bull): log_ret[2] = 0.03 > 0 → up
        # bull: 2/2 = 1.0
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.5, abs=1e-10)
        assert rates["sideways"] == pytest.approx(0.5, abs=1e-10)

    def test_decay_rate_weights_recent(self):
        """With decay_rate < 1, recent observations should dominate."""
        regimes = ["bull"] * 4
        log_returns = np.array([0.01, 0.01, -0.01, -0.01, 0.00])
        # max_start = min(4,5) - 2 = 2
        # i=0 (bull): cum = 0.01 + (-0.01) = 0.00 → down (weight = 0.5^1 = 0.50)
        # i=1 (bull): cum = -0.01 + (-0.01) = -0.02 < 0 → down (weight = 0.5^0 = 1.00)
        rates = compute_regime_up_rates(regimes, log_returns, horizon=2, decay_rate=0.5)
        # total weight = 0.50 + 1.00 = 1.50
        # up weight = 0
        assert rates["bull"] == pytest.approx(0.0, abs=1e-10)

    def test_insufficient_data_for_horizon(self):
        """When len(data) < horizon, max_start is 0 and all rates default to 0.5."""
        regimes = ["bull", "bear"]
        log_returns = np.array([0.01, -0.01])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=5)
        assert rates["bull"] == pytest.approx(0.5, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.5, abs=1e-10)
        assert rates["sideways"] == pytest.approx(0.5, abs=1e-10)

    def test_mixed_regimes_per_state_isolation(self):
        """Counts are per-regime, not global."""
        regimes = ["bull", "bear", "sideways", "bull", "bear"]
        log_returns = np.array([0.02, -0.01, 0.00, 0.03, -0.02])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1)
        # bull: i=0 → +2% up, i=3 → +3% up → 2/2 = 1.0
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)
        # bear: i=1 → -1% down, i=4 → -2% down → 0/2 = 0.0
        assert rates["bear"] == pytest.approx(0.0, abs=1e-10)
        # sideways: i=2 → 0% (strict > 0) → 0/1 = 0.0
        assert rates["sideways"] == pytest.approx(0.0, abs=1e-10)

    def test_long_horizon_all_positive(self):
        """h=3 with all positive returns → cum always > 0 → rate = 1.0."""
        regimes = ["bull"] * 7
        log_returns = np.full(7, 0.01)
        rates = compute_regime_up_rates(regimes, log_returns, horizon=3)
        # max_start = 7 - 3 = 4, i=0..3, each cum = 0.03 > 0
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)

    def test_log_vs_simple_return_consistency(self):
        """Verify that log returns produce correct cumulative sign."""
        regimes = ["bull"] * 3
        # Simple returns: +10%, -5%, +10%
        # Log returns approximate: ln(1.10) ≈ 0.0953, ln(0.95) ≈ -0.0513
        log_returns = np.array([0.0953, -0.0513, 0.0953])
        # h=2: cum log return = 0.0953 - 0.0513 = 0.0440 > 0
        # The sign matches the simple-return cumulative:
        #   (1.10 * 0.95) - 1 = 1.045 - 1 = +4.5%
        rates = compute_regime_up_rates(regimes, log_returns, horizon=2)
        assert rates["bull"] == pytest.approx(1.0, abs=1e-3)

    def test_weighting_formula_matches_ts(self):
        """Weight formula matches TS: decay^(max_start - 1 - i)."""
        regimes = ["bull"] * 4
        log_returns = np.array([0.01, -0.01, 0.01, -0.01])
        decay_rate = 0.97
        # max_start = 4 - 1 = 3
        # i=0: weight = 0.97^(3-1-0) = 0.97^2 = 0.9409
        # i=1: weight = 0.97^(3-1-1) = 0.97^1 = 0.97
        # i=2: weight = 0.97^(3-1-2) = 0.97^0 = 1.0
        # up at i=0,2; down at i=1
        expected_rate = (0.9409 + 1.0) / (0.9409 + 0.97 + 1.0)
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1, decay_rate=decay_rate)
        assert rates["bull"] == pytest.approx(expected_rate, abs=1e-4)

    def test_ts_docstring_example(self):
        """Reproduce the TS docstring example: five regimes, mixed returns."""
        regimes = ["bull", "bull", "bear", "sideways", "bull"]
        log_returns = np.array([0.01, 0.02, -0.01, 0.00, 0.015])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=2)
        # bull at i=0: cum = 0.01 + 0.02 = 0.03 > 0 (up)
        # bull at i=4 not reachable (max_start = 5 - 2 = 3, i=0..2)
        # bull count: 1 up / 1 total = 1.0
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)
        # bear at i=2: cum = -0.01 + 0.00 = -0.01 < 0 (down)
        assert rates["bear"] == pytest.approx(0.0, abs=1e-10)
        # sideways at i=3 not reachable (max_start = 3)
        assert rates["sideways"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# compute_regime_up_rates
# ---------------------------------------------------------------------------

class TestComputeRegimeUpRates:
    def test_h1_matches_daily_positive_fraction(self):
        """At horizon=1, cumulative log return = single log return, so the
        regime up-rate should equal the daily positive fraction."""
        regimes = ["bull", "bull", "bear"]
        log_returns = np.array([0.01, 0.02, 0.03])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1)
        # i=0 (bull): log_returns[1] = 0.02 > 0 -> up
        # i=1 (bull): log_returns[2] = 0.03 > 0 -> up
        # i=2 (bear): excluded (needs log_returns[3])
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.5)
        assert rates["sideways"] == pytest.approx(0.5)

    def test_h2_cumulative_vs_daily(self):
        """At horizon=2, the cumulative log return over 2 days determines the
        up-rate, which can differ from the daily positive fraction."""
        regimes = ["bull", "bull", "sideways"]
        log_returns = np.array([0.02, 0.01, -0.03])
        # h=1: max_start = 3 - 1 = 2
        #   i=0 (bull): log_returns[1] = 0.01 > 0 -> up
        #   i=1 (bull): log_returns[2] = -0.03 < 0 -> down
        #   bull rate = 1/2 = 0.5
        rates_h1 = compute_regime_up_rates(regimes, log_returns, horizon=1)
        assert rates_h1["bull"] == pytest.approx(0.5, abs=1e-10)

        # h=2: max_start = 3 - 2 = 1
        #   i=0 (bull): log_returns[1:3] = [0.01, -0.03] -> cum = -0.02 < 0 -> down
        #   bull rate = 0/1 = 0.0
        rates_h2 = compute_regime_up_rates(regimes, log_returns, horizon=2)
        assert rates_h2["bull"] == pytest.approx(0.0, abs=1e-10)

        # sideways at i=2 excluded for both h=1 and h=2
        assert rates_h1["sideways"] == pytest.approx(0.5)
        assert rates_h2["sideways"] == pytest.approx(0.5)

    def test_no_data_returns_uninformative(self):
        """When a regime never appears, up-rate defaults to 0.5."""
        regimes = ["bull", "bull", "bull"]
        log_returns = np.array([0.01, 0.02, 0.03])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=1)
        assert rates["bull"] == pytest.approx(1.0, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.5, abs=1e-10)
        assert rates["sideways"] == pytest.approx(0.5, abs=1e-10)

    def test_decay_rate_weights_recent(self):
        """With decay_rate < 1, recent observations should dominate."""
        regimes = ["bull", "bull", "bull"]
        # Older: down, Recent: up
        log_returns = np.array([0.01, -0.01, 0.01])
        # h=1, max_start = 3 - 1 = 2
        # i=0: cum = log_returns[1] = -0.01 < 0 -> down (weight = 0.5^1 = 0.5)
        # i=1: cum = log_returns[2] = 0.01 > 0 -> up (weight = 0.5^0 = 1.0)
        # weighted_up = 1.0, weighted_total = 0.5 + 1.0 = 1.5
        # rate = 1.0 / 1.5 = 0.667
        rates_decay = compute_regime_up_rates(
            regimes, log_returns, horizon=1, decay_rate=0.5
        )
        assert rates_decay["bull"] == pytest.approx(1.0 / 1.5, abs=1e-10)

        # Without decay: uniform weighting
        # i=0: down, i=1: up -> 1 up / 2 total = 0.5
        rates_uniform = compute_regime_up_rates(
            regimes, log_returns, horizon=1, decay_rate=None
        )
        assert rates_uniform["bull"] == pytest.approx(0.5, abs=1e-10)

    def test_insufficient_data_for_horizon(self):
        """When len(data) < horizon, max_start is 0 and all rates default to 0.5."""
        regimes = ["bull", "bear"]
        log_returns = np.array([0.01, -0.01])
        rates = compute_regime_up_rates(regimes, log_returns, horizon=5)
        assert rates["bull"] == pytest.approx(0.5, abs=1e-10)
        assert rates["bear"] == pytest.approx(0.5, abs=1e-10)
        assert rates["sideways"] == pytest.approx(0.5, abs=1e-10)


# ---------------------------------------------------------------------------
# transition diagnostics
# ---------------------------------------------------------------------------

class TestStationaryDistribution:
    def test_uniform_for_default_matrix(self):
        """A symmetric default matrix (equal off-diagonals) should have a
        uniform stationary distribution."""
        from research.models.markov.transition import _default_matrix, stationary_distribution
        P = _default_matrix(diagonal=0.6)
        pi = stationary_distribution(P)
        assert np.sum(pi) == pytest.approx(1.0, abs=1e-10)
        assert pi == pytest.approx(np.full(3, 1.0 / 3), abs=1e-6)

    def test_converges_for_ergodic_chain(self):
        """A non-symmetric but ergodic chain should converge to a stable π."""
        from research.models.markov.transition import stationary_distribution
        P = np.array([[0.9, 0.1, 0.0],
                      [0.1, 0.8, 0.1],
                      [0.0, 0.2, 0.8]], dtype=float)
        pi = stationary_distribution(P)
        assert np.sum(pi) == pytest.approx(1.0, abs=1e-10)
        # πP should equal π
        assert pi @ P == pytest.approx(pi, abs=1e-8)

    def test_reducible_matrix_raises(self):
        """Stationary distribution requires an irreducible transition matrix."""
        from research.models.markov.transition import stationary_distribution
        P = np.array([[0.9, 0.1, 0.0],
                      [0.1, 0.9, 0.0],
                      [0.0, 0.0, 1.0]], dtype=float)
        with pytest.raises(ValueError, match="irreducible"):
            stationary_distribution(P)


class TestSecondLargestEigenvalue:
    def test_default_matrix_value(self):
        """For a 3x3 default matrix with diagonal 0.6, the second-largest
        eigenvalue should be 0.4 (diagonal minus off-diagonal mass)."""
        from research.models.markov.transition import _default_matrix, second_largest_eigenvalue
        P = _default_matrix(diagonal=0.6)
        rho = second_largest_eigenvalue(P)
        assert rho == pytest.approx(0.4, abs=1e-6)

    def test_nearly_identity_matrix(self):
        """As the diagonal approaches 1, the second eigenvalue also approaches 1,
        because the chain becomes nearly absorbing and mixes very slowly."""
        from research.models.markov.transition import _default_matrix, second_largest_eigenvalue
        P = _default_matrix(diagonal=0.99)
        rho = second_largest_eigenvalue(P)
        assert 0.0 <= rho <= 1.0
        assert rho > 0.95  # Close to 1 = very slow mixing

    def test_range_in_zero_one(self):
        """The returned value must always be in [0, 1]."""
        from research.models.markov.transition import second_largest_eigenvalue
        P = np.array([[0.5, 0.5, 0.0],
                      [0.5, 0.3, 0.2],
                      [0.0, 0.2, 0.8]], dtype=float)
        rho = second_largest_eigenvalue(P)
        assert 0.0 <= rho <= 1.0

    def test_matches_numpy_oracle_for_cyclic_chain(self):
        """Cyclic chains can have complex eigenvalues; use magnitude, not a
        single real Rayleigh quotient."""
        from research.models.markov.transition import second_largest_eigenvalue
        P = np.array([[0.1, 0.9, 0.0],
                      [0.0, 0.1, 0.9],
                      [0.9, 0.0, 0.1]], dtype=float)
        expected = sorted(abs(np.linalg.eigvals(P)))[-2]
        rho = second_largest_eigenvalue(P)
        assert rho == pytest.approx(expected, abs=1e-10)


class TestIsIrreducible:
    def test_default_matrix_is_irreducible(self):
        """The default matrix has no zero entries, so it is irreducible."""
        from research.models.markov.transition import _default_matrix, is_irreducible
        P = _default_matrix()
        assert is_irreducible(P) is True

    def test_periodic_flip_chain_is_irreducible(self):
        """Strong connectivity is independent of periodicity."""
        from research.models.markov.transition import is_irreducible
        P = np.array([[0.0, 1.0],
                      [1.0, 0.0]], dtype=float)
        assert is_irreducible(P) is True

    def test_absorbing_state_is_reducible(self):
        """A chain with an absorbing state (self-loop probability 1) is not
        irreducible because once you enter that state you can never leave."""
        from research.models.markov.transition import is_irreducible
        P = np.array([[0.5, 0.5, 0.0],
                      [0.5, 0.5, 0.0],
                      [0.0, 0.0, 1.0]], dtype=float)
        assert is_irreducible(P) is False


class TestMixingTimeScale:
    def test_returns_float_in_unit_interval(self):
        """Mixing time scale must return a float in [0, 1]."""
        from research.models.markov.transition import _default_matrix, mixing_time_scale
        P = _default_matrix(diagonal=0.6)
        scale = mixing_time_scale(P, horizon=30)
        assert isinstance(scale, float)
        assert 0.0 <= scale <= 1.0

    def test_shorter_horizon_closer_to_one(self):
        """With a shorter horizon, the chain has had less time to mix, so the
        scale factor should be closer to 1."""
        from research.models.markov.transition import _default_matrix, mixing_time_scale
        P = _default_matrix(diagonal=0.6)
        short = mixing_time_scale(P, horizon=1)
        long = mixing_time_scale(P, horizon=100)
        assert short > long

    def test_slow_mixing_chain_retains_more_initial_weight(self):
        """A nearly absorbing chain should retain more initial-state influence
        than a chain that mixes in one step."""
        from research.models.markov.transition import _default_matrix, mixing_time_scale
        slow = _default_matrix(diagonal=0.99)
        fast = np.full((3, 3), 1.0 / 3.0, dtype=float)
        assert mixing_time_scale(slow, horizon=10) > mixing_time_scale(fast, horizon=10)


def test_estimate_regime_stats_std_keeps_raw_second_moment():
    from research.models.markov.regime import estimate_regime_stats

    returns = [0.02] * 49 + [0.12]
    stats = estimate_regime_stats(np.array(returns), ["bull"] * 50, max_daily_drift=0.012)
    second_moment = float(np.mean(np.array(returns) ** 2))
    assert stats["bull"]["meanReturn"] == pytest.approx(0.012, abs=1e-12)
    assert stats["bull"]["stdReturn"] ** 2 + stats["bull"]["meanReturn"] ** 2 == pytest.approx(
        second_moment, abs=1e-12
    )


def test_break_candidates_share_only_the_training_state_counts():
    from research.models.markov.transition import break_matrix, estimate_forecast_transition_matrix
    s = ["bull", "bear"] * 30
    np.testing.assert_array_equal(break_matrix(s, "frequency"), [[.5, .5, 0]]*3)
    np.testing.assert_array_equal(break_matrix(s, "refit"), estimate_forecast_transition_matrix(s))
    np.testing.assert_array_equal(break_matrix(s[:29], "frequency"), _default_matrix())
    np.testing.assert_array_equal(break_matrix(s), _default_matrix())


def test_break_candidate_in_daily_validation_uses_only_training_slice(monkeypatch):
    from research.models.markov import validation
    from research.models.markov.regime import classify_regime_series
    from research.models.markov.transition import break_matrix
    observed = []

    def spy(states, mode):
        observed.append((states, mode))
        return break_matrix(states, mode)

    monkeypatch.setattr(validation, "break_matrix", spy)
    monkeypatch.setattr(validation, "detect_structural_break", lambda *a, **k: {"detected": True})
    logs = np.sin(np.arange(82)) * .01
    validation.compute_validation_r2_os("equity", 1, ["bull"]*82, logs, break_policy="frequency")
    assert observed == [(classify_regime_series(np.expm1(logs[:-20])), "frequency")]
