"""Counterexamples from the independent Markov verification."""
import math

import numpy as np
import pytest

from research.models.jump_diffusion import JumpEventSpec, jump_drift_compensator
from research.models.markov.forecast import _compute_horizon_drift_vol
from research.models.trajectory import RegimeStats, compute_horizon_drift_vol, compute_trajectory


P = np.array([[.945, .045, .01], [.045, .945, .01], [.495, .495, .01]])
START = {"bull": .495, "bear": .495, "sideways": .01}
STATS = {s: RegimeStats(m, .002) for s, m in zip(START, [.01, -.01, 0])}


def test_state_persistence_enters_both_variance_calculations():
    variance = 10 * (.99 * .01**2 + .002**2) + 2 * .99 * .01**2 * sum(
        (10-k) * .9**k for k in range(1, 10)
    )
    expected = math.sqrt(variance) * 1.05
    raw = {s: {"meanReturn": v.mean_return, "stdReturn": v.std_return} for s, v in STATS.items()}
    assert _compute_horizon_drift_vol(10, P, raw, "bull", START)["sigma_n"] == pytest.approx(expected)
    assert compute_horizon_drift_vol(10, P, STATS, "bull", start_mixture=START)["sigma_n"] == pytest.approx(expected)


def test_persistent_paths_retain_both_tails():
    point = compute_trajectory(100, 10, P, STATS, "bull", start_mixture=START, random_state=7)[-1]
    assert point.lower_bound < 91 and point.upper_bound > 110


def test_binary_jump_mean_and_probability():
    jumps = [JumpEventSpec("binary", .2, .1, 0)]
    flat = {s: RegimeStats(0, 0) for s in START}
    point = compute_trajectory(100, 1, P, flat, "bull", jump_spec=jumps, n_samples=5000, random_state=42)[0]
    assert point.p_up == pytest.approx(.2, abs=.025)
    assert point.expected_price == pytest.approx(100, abs=.25)
    assert jump_drift_compensator(jumps) == pytest.approx(math.log1p(.2 * math.expm1(.1)))


def test_periodic_and_slow_stationary_distribution():
    from research.models.markov.transition import stationary_distribution
    period = np.array([[0, .5, .5], [1, 0, 0], [1, 0, 0]])
    for step in (1., .001):
        pi = stationary_distribution(step * period + (1-step) * np.eye(3))
        np.testing.assert_allclose(pi, [.5, .25, .25], atol=1e-10)


def test_horizon_and_origin_conditioning(monkeypatch):
    from research.backtest import _window_forecaster as wf
    monkeypatch.setattr(wf, "_compute_gmm_start_mixture", lambda x: None)
    # A bear day always follows a bull day, but two days after bull yield a net gain.
    prices = (100*np.exp(np.cumsum([0.] + [.02, -.01]*32 + [.02]))).tolist()
    def forecast(h):
        return wf.compute_window_forecast(prices, h, .5, .97, .05, False, 'etf', False, None, None, random_state=3)
    assert forecast(1)['p_up'] == 0
    assert forecast(1)['predicted_return'] == pytest.approx(math.expm1(-.01))
    assert forecast(2)['p_up'] == 1


def test_gmm_fits_all_complete_rolling_rows():
    from research.backtest._window_forecaster import _compute_gmm_start_mixture
    rng = np.random.default_rng(42)
    x = np.repeat([-.02, 0., .02], 60) + rng.normal(0, .004, 180)
    posterior = _compute_gmm_start_mixture(x)
    assert posterior is not None
    assert sum(posterior.values()) == pytest.approx(1)
    assert posterior['bull'] > posterior['bear']


def test_out_of_sample_r2_uses_baseline_sse():
    from research.models.markov.validation import compute_r2_os
    assert compute_r2_os(np.array([1., 3.]), np.array([1., 2.]), np.zeros(2)) == pytest.approx(.9)
    assert compute_r2_os(np.ones(2), np.zeros(2), np.ones(2)) is None


def test_balanced_pairs_have_no_extra_persistence():
    from research.models.markov.transition import estimate_forecast_transition_matrix
    cycle = ["bull", "bull", "bear", "bull", "sideways", "bear", "bear", "sideways", "sideways"]
    np.testing.assert_allclose(estimate_forecast_transition_matrix(cycle * 4 + ["bull"]), 1/3)


def test_trajectory_caps_extreme_student_t_draws_like_typescript(monkeypatch):
    monkeypatch.setattr(np.random, "standard_t", lambda nu, n: np.full(n, 100000.))
    flat = {s: RegimeStats(0, .01) for s in START}
    point = compute_trajectory(100, 1, P, flat, "bull", n_samples=10)[0]
    assert point.expected_price == round(100 * math.exp(50 * .01 * 1.05 * math.sqrt(3/5)), 2)


def test_btc_origin_mixture_matches_five_state_counts(monkeypatch):
    from research.backtest import _window_forecaster as wf
    observed = {}
    original = wf.compute_trajectory

    def capture(*args, **kwargs):
        observed.update(kwargs["start_mixture"])
        assert kwargs["n_samples"] == 1000
        assert kwargs["nu"] == 3
        assert kwargs["empirical_daily_vol"] == pytest.approx(
            np.sqrt(np.mean(np.expm1(np.diff(np.log(prices))[-20:])**2))
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(wf, "compute_trajectory", capture)
    prices = (100 * np.exp(np.cumsum([0.] + [.02, -.02] * 30 + [.02, .02, -.02, 0., .02]))).tolist()
    wf.compute_window_forecast(prices, 1, .5, .97, .05, False, 'crypto', False, None, None,
                               use_start_mixture=True, random_state=42)
    assert observed == pytest.approx({"bull": 3.5/6.5, "bear": 1.5/6.5, "sideways": 1.5/6.5})


def test_no_complete_empirical_horizon_preserves_simulation():
    from research.backtest._window_forecaster import compute_window_forecast
    prices = np.linspace(95, 105, 37).tolist()

    def run(empirical):
        return compute_window_forecast(prices, 36, .5, .97, .05, False, 'etf', False,
                                       None, None, random_state=42, use_empirical_up_rates=empirical)

    empirical, simulated = run(True), run(False)
    assert empirical["p_up"] == simulated["p_up"]
    assert empirical["predicted_return"] == simulated["predicted_return"]


@pytest.mark.parametrize("samples", [0, 40])
def test_anchor_pooling_keeps_bounds_at_same_strike(samples):
    from research.models.trajectory import interpolate_distribution
    anchor = {"price": 100., "probability": .95, "trustScore": "high"}
    points = interpolate_distribution(100, 7, P, STATS, "bull", [anchor],
                                      second_eigenvalue=.4, monte_carlo_samples=samples, random_state=42)
    for pt in points:
        assert pt["lowerBound"] <= pt["probability"] <= pt["upperBound"]
        if not samples:
            assert pt["lowerBound"] == pt["upperBound"]


def test_fallback_calibration_preserves_both_bound_aliases():
    from research.models.markov import calibrate_probabilities
    rows = [{"price": i, "probability": v, "lower_bound": v, "upper_bound": v}
            for i, v in [(90, .15), (100, .85)]]
    first, second = calibrate_probabilities(rows)
    assert first["probability"] == second["probability"]
    assert first["upper_bound"] == first["upperBound"] >= first["probability"]


def test_context_only_gate_is_independent_of_fit_warning():
    from research.models.markov import should_emit_context_only_canonical
    assert should_emit_context_only_canonical("BTC-USD", "crypto", 7, None, "good", 2, False)


def test_action_floor_scales_with_drift():
    from research.models.markov import compute_action_signal
    dist = [{"price": 100.07, "probability": 1.}, {"price": 100.09, "probability": 0.}]
    assert compute_action_signal(dist, 100, horizon=1, recent_vol=.004)["recommendation"] == "HOLD"
    signal = compute_action_signal(dist, 100, horizon=1, recent_vol=.004, action_threshold_scale=.5)
    assert signal["recommendation"] == "BUY"


@pytest.mark.parametrize("center, probability", [(101, .4), (99, .6)])
def test_opposing_scenario_veto(center, probability):
    from research.models.markov import compute_action_signal
    dist = [{"price": center-.1, "probability": 1.}, {"price": center+.1, "probability": 0.}]
    signal = compute_action_signal(dist, 100, scenarios={"pUp": probability})
    assert signal["recommendation"] == "HOLD"
