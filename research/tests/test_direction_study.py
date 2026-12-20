"""Release checks use scheduled dates, not the set of successful predictions."""

import numpy as np
import pandas as pd
import pytest
from research.backtest import direction_study as study


def panel():
    return pd.DataFrame(
        {
            "ticker": ["A"] * 6,
            "h": [2] * 6,
            "y": [1, 0, 0, 1, 0, 1],
            "p": [0.6, 0.3, 0.7, 0.2, 0.4, 0.6],
            "roll": [0.3, 0.6, 0.4, 0.6, 0.4, 0.5],
            "rec": ["BUY", "SELL", "BUY", "HOLD", "HOLD", "SELL"],
            "emitted": ["BUY", "SELL", "context_only", "abstain", "HOLD", "SELL"],
            "spot": [10] * 6,
            "realized": [11, 10, 9, 12, 8, 11],
        }
    )


def test_scheduled_direction_denominators_and_empty_sides():
    data = panel()
    m = study.metrics(data, "emitted")
    assert m["coverage"] == 0.5 and m["sell_rate"] == pytest.approx(2 / 6)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["sell_precision"] == 0.5 and m["down_recall"] == pytest.approx(1 / 3)
    assert m["strict"] == 0.5 and m["increment"] == pytest.approx(2 / 6)
    assert study.metrics(data.assign(rec="HOLD"))["accuracy"] is None
    assert study.metrics(data.assign(rec="BUY"))["sell_precision"] is None
    assert study.metrics(data.assign(rec="HOLD"))["increment"] == 0


def test_direction_can_drop_while_brier_improves():
    data = panel()
    before = study.metrics(data)
    after = study.metrics(data.assign(p=data.y, rec=np.where(data.y, "SELL", "BUY")))
    assert after["brier"] < before["brier"]
    assert after["accuracy"] < before["accuracy"]
    assert not study.matched(before, after)


def test_long_history_control_uses_expanding_frequency_column():
    d = panel().assign(expanding=0.5)
    m = study.metrics(d)
    assert m["expanding_blend_brier"] == pytest.approx((((d.p + 0.5) / 2 - d.y) ** 2).mean())


def test_weights_give_each_cell_equal_mass():
    data = panel()
    data.loc[0, "ticker"] = "B"
    assert study.metrics(data, equal=True)["accuracy"] == pytest.approx(6 / 8)
    assert study.metrics(data, equal=True)["buy_precision"] == pytest.approx(5 / 6)


@pytest.mark.parametrize("bad", ["omit", "duplicate", "shift", "snapshot", "nan", "label"])
def test_inputs_are_validated_against_schedule_even_for_identical_arms(bad):
    expected = [{"t": 2, "h": 1, "snapshot": "a", "spot": 9, "realized": 8, "y": 0}]
    actual = [dict(t=2, h=1, snapshot="a", p=0.3, rec="SELL", emitted="abstain")]
    if bad == "omit":
        actual.clear()
    elif bad == "duplicate":
        actual *= 2
    elif bad == "shift":
        actual[0]["t"] += 1
    elif bad == "snapshot":
        actual[0]["snapshot"] = "b"
    elif bad == "nan":
        actual[0]["p"] = np.nan
    else:
        expected[0]["y"] = 1
    with pytest.raises(ValueError):
        study.validate(expected, actual)


def test_gain_controls_match_matured_window_and_are_causal():
    prices = np.array([95.0, 100.0, 99.0, 101.0, 100.0, 98.0, 500.0])
    row = study.features(prices, [5], 2, 5, decay=0.5).iloc[0]
    assert row.q == pytest.approx(1 / 3) and row["roll"] == pytest.approx(2 / 3)
    prices[-1] = 1.0
    assert row.equals(study.features(prices, [5], 2, 5, decay=0.5).iloc[0])
    small = study.features(prices, [5], 5, 5).iloc[0]
    assert small.q == 0.5 and small["roll"] == 0.5


def test_tied_cutoffs_are_trained_on_the_past_only():
    scores = np.full(10, 0.45)
    policy = np.array(["BUY"] * 4 + ["SELL"] * 3 + ["HOLD"] * 3)
    tie = np.arange(0.05, 1, 0.1)
    rule = study.fit_cutoffs(scores, policy)
    calls = study.apply_cutoffs(scores, tie, rule)
    assert list(calls) == ["SELL"] * 3 + ["HOLD"] * 3 + ["BUY"] * 4
    assert study.apply_cutoffs([0.45], [0.05], rule)[0] == calls[0]
    no_sell = study.fit_cutoffs(scores, np.full(10, "BUY"))
    assert study.apply_cutoffs([0.01], [0.01], no_sell)[0] != "SELL"


def test_pending_labels_and_future_features_cannot_change_existing_forecasts():
    years = np.repeat([2021, 2022, 2023], 12)
    dates = [f"{yr}-{month:02d}-25" for yr in [2021, 2022, 2023] for month in range(1, 13)]
    d = pd.concat([panel()] * 6, ignore_index=True).assign(
        date=dates,
        settle=dates,
        year=years,
        family="index",
        logvol=-3.0,
        ratio=1.0,
        full=True,
        q=0.53,
        snapshot=dates,
        t=np.arange(36),
    )
    d.loc[23, "settle"] = "2023-01-03"
    a = study.predict(d)
    d.loc[23:, "y"] = 1 - d.loc[23:, "y"]
    d.loc[23, "rec"] = "SELL"
    d.loc[25:, "p"] = 0.9
    b = study.predict(d)
    for k in ["M0", "M1", "M2", "p_call", "M2_call", "M0_public"]:
        assert a.loc[24, k] == b.loc[24, k]
    assert a.loc[26, "M2_public"] == "context_only"
    assert a.loc[27, "M1_public"] == "abstain"
    assert a.loc[12:23, "M1_call"].isna().all()


def test_transfer_does_not_fit_on_the_target_family():
    # Held-out origins have no effect on future fit parameters or on calibration cutoffs.
    dates = [f"{yr}-{month:02d}-02" for yr in [2021, 2022, 2023] for month in range(1, 13)]
    a = pd.concat([panel()] * 6, ignore_index=True).assign(
        date=dates,
        settle=dates,
        family="index",
        logvol=-3.0,
        ratio=1.0,
        full=True,
        q=0.53,
        snapshot=dates,
        t=np.arange(36),
    )
    d = pd.concat([a, a.assign(family="gold", ticker="B")], ignore_index=True)
    u = study.predict(d, exclude="gold")
    d.loc[36:59, "y"] = 1 - d.loc[36:59, "y"]
    d.loc[36:59, "rec"] = "HOLD"
    v = study.predict(d, exclude="gold")
    assert u.loc[60:, ["M1", "M1_call"]].equals(v.loc[60:, ["M1", "M1_call"]])
    assert u.loc[60:, "M1_call"].notna().all()


def test_paired_blocks_keep_the_calendar_and_joint_weights():
    # State panels contain categorical outcomes rather than a binary y.
    d = panel().drop(columns="y").assign(date=["2025-01-01"] * 3 + ["2025-01-04"] * 3)
    daily = study.daily_sums(d, {"hits": np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]), "n": np.ones(6)})
    assert daily.shape == (4, 2)
    assert daily[1:3].sum() == 0
    draws = study.block_draws(daily, 4, 25)
    assert np.allclose(draws[:, 0] / draws[:, 1], 1 / 3)
    assert study.bounds(np.array([1.0, np.nan]), 0.05) is None


def test_a_failed_side_or_unmatched_coverage_cannot_qualify_even_at_perfect_brier():
    d = panel().assign(date=pd.date_range("2020-01-01", periods=6).astype(str), family="index")
    d["baseline"] = d.rec
    for side in ["SELL", "BUY", "HOLD"]:
        d["challenger"] = side
        assert not study.better_direction(d, "challenger", ["baseline"])


def test_same_scheduled_population_is_mandatory():
    d = panel().assign(date="2025-02-01", settle="2025-02-03", snapshot=list("abcdef"))
    with pytest.raises(ValueError):
        study.require_pair(d, d.iloc[::-1].reset_index(drop=True))
    with pytest.raises(ValueError):
        study.require_pair(d, d.assign(realized=0))


def test_state_loss_sums_three_components():
    row = {"observed": 2, "current": [0.2, 0.2, 0.6]}
    assert study.state_loss(row, "current") == pytest.approx(0.24)
    with pytest.raises(ValueError):
        study.state_loss(dict(row, current=[-0.1, 0.5, 0.6]), "current")


def test_support_applies_to_original_population_and_target():
    d = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=1000).astype(str),
            "rec": "BUY",
            "break": True,
            "ticker": "AA",
        }
    )
    assert study.support(d, "probability")
    assert study.support(d, "state")
    assert not study.support(d, "direction")
    d.loc[::2, "rec"] = "SELL"
    assert study.support(d, "direction")
    assert not study.support(d.iloc[:700], "direction")
    assert not study.support(d.assign(ticker="BTC-USD"), "state")


def test_gates_fail_closed_for_ambiguous_intervals_and_mixed_results():
    def contrast(x):
        return {"value": x, **{k: [x - 0.0001, x + 0.0001] for k in ("45", "90", "180")}}

    paired = dict(
        delta=contrast(-0.0008),
        q=contrast(-0.0009),
        roll=contrast(-0.001),
        interval=contrast(0.003),
        hits=contrast(0.0002),
        public=contrast(0.0001),
        coverage_change={"90": 0.009},
        downside_change=0.004,
    )
    assert study.price_checks(paired, True) == []
    for field in ("q", "roll", "delta", "interval", "hits", "public"):
        old = paired[field]["90"]
        paired[field]["90"] = None
        assert study.price_checks(paired, True)
        paired[field]["90"] = old
    paired["delta"]["45"] = [-0.0005, 0.0001]
    assert study.price_checks(paired, True)
    assert not study.price_checks(paired, False)
    paired["delta"]["45"] = [-0.0005, 0.0011]
    assert study.price_checks(paired, False)
    assert study.disposition([True, False], True) == "retain"
    assert study.disposition([True, True], False) == "research_only"
    assert study.disposition([], True) == "retain"


def test_probability_claim_cannot_be_bought_by_more_abstention():
    d = panel().assign(family="stock")
    assert not study.rate_match(d, d.assign(rec="HOLD"), "rec")
    assert study.rate_match(d, d, "rec")


def test_decision_controls_and_required_comparisons():
    from research.backtest import direction_decision as review

    d = review.simulation("signal", 17, 16)
    # Score the prespecified alternative without changing its test-set allocation.
    assert review.screen(d, "signal", reps=200)
    for k in ("always_buy", "always_sell", "hold", "inverted", "incumbent"):
        assert not review.screen(d, k, reps=200)
    assert not review.screen(review.simulation("iid", 17, 16), "signal", reps=200)
    assert not review.screen(review.simulation("volatility", 17, 16), "signal", reps=200)


def test_later_dates_required_for_promotion():
    from research.backtest import direction_decision as review

    d = panel().assign(date="2025-01-02", settle="2025-01-03")
    with pytest.raises(ValueError):
        review.verify_forward(d, "2025-01-02", "2026-01-01")
    with pytest.raises(ValueError):
        review.verify_forward(d, "2025-01-01", "2025-01-02")
    review.verify_forward(d, "2025-01-01", "2025-01-03")


def test_state_power_uses_a_feasible_mixture_and_rejects_an_impossible_gain():
    from research.backtest.direction_decision import mixture

    current = np.array([[0.6, 0.2, 0.2], [0.6, 0.2, 0.2]])
    challenger = np.array([[0.4, 0.3, 0.3], [0.6, 0.2, 0.2]])
    target = mixture(current, challenger, np.array([0.5, 0.5]), 0.002)
    assert np.allclose(target.sum(axis=1), 1)
    assert np.allclose(target[1], current[1])
    gain = ((current - target) ** 2 - (challenger - target) ** 2).sum(axis=1)
    assert gain.mean() == pytest.approx(0.002)
    with pytest.raises(ValueError):
        mixture(current, challenger, np.array([0.5, 0.5]), 0.5)


def test_review_does_not_substitute_runner_up_or_promote_without_future_data():
    from research.backtest.direction_decision import choose

    arms = {
        "refit": {"whole": {"value": -0.005}, "qualified": True},
        "frequency": {"whole": {"value": -0.004}, "qualified": True},
    }

    def comparisons(failures):
        return {
            key: {"refit": {"failed_checks": failures}, "frequency": {"failed_checks": []}}
            for key in ("history", "stress", "anchors")
        }

    assert choose(arms, comparisons(["interval safety"]))["decision"] == "retain"
    assert choose(arms, comparisons([]))["decision"] == "research_only"


def test_public_probabilities_and_call_switches_use_distinct_denominators():
    d = panel()
    m = study.metrics(d, "emitted")
    # Context-only reports publish a distribution and withhold the action.
    assert m["probability_availability"] == pytest.approx(5 / 6)
    assert m["public_brier"] == pytest.approx((0.4**2 + 0.3**2 + 0.7**2 + 0.4**2 + 0.4**2) / 5)
    assert m["down"] == pytest.approx(1 / 3)
    assert m["balanced_recall"] == pytest.approx(1 / 3)
    assert study.metrics(d.assign(emitted="abstain"), "emitted")["public_brier"] is None
    d["candidate"] = ["SELL", "BUY", "BUY", "SELL", "BUY", "HOLD"]
    flows = study.call_changes(d.rec, d.candidate, d.y)
    assert (flows["shared"], flows["entries"], flows["exits"], flows["flips"]) == (3, 2, 1, 2)
    assert sum(flows["components"].values()) == pytest.approx(
        study.metrics(d, "candidate")["accuracy"] - study.metrics(d)["accuracy"]
    )
    assert study.call_changes(d.rec, d.rec.replace("SELL", "HOLD"), d.y)["components"] is None


def test_rejects_bad_state_observations_and_missing_panel_members():
    with pytest.raises(ValueError):
        study.state_loss({"observed": -1, "current": [0.2, 0.3, 0.5]}, "current")
    with pytest.raises(ValueError):
        study.validate_panels([{"id": "history.SPY"}, {"id": "history.SPY"}])
    with pytest.raises(ValueError):
        study.validate_panels([{"id": "history.SPY"}])


def test_known_probability_gain_for_the_matched_baseline():
    from research.backtest.direction_decision import mixture

    a = np.array([0.60, 0.40, 0.9])
    b = np.array([0.45, 0.45, 0.93])
    w = np.array([0.2, 0.5, 0.3])
    target = mixture(a, b, w, 0.001)
    assert np.average((a - target) ** 2 - (b - target) ** 2, weights=w) == pytest.approx(0.001)
