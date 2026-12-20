"""The offline decision never promotes a trading action."""

import numpy as np
import pandas as pd
import pytest


def test_rates_and_raw_failure():
    from research.backtest.decline_decision import choose, matched_support

    assert matched_support(0.82, 0.17, 0.80, 0.16)
    assert not matched_support(0.80, 0, 0.80, 0.16)
    assert not matched_support(0.77, 0.16, 0.80, 0.16)
    assert choose({"S": ["failed raw"], "M": []}) == "stop"
    assert choose({"S": [], "M": ["no increment"]}) == "S"
    assert choose({"S": [], "M": []}) == "M"


def test_changed_mask_or_rank_is_rejected():
    from research.backtest.decline_decision import validate_signs

    f = pd.DataFrame(
        dict(
            active=[True, False, True],
            shown=[True, True, False],
            rec=["BUY", "HOLD", "SELL"],
            emitted=["BUY", "HOLD", "abstain"],
            sell=[0, 0, 1],
        )
    )
    validate_signs(f, [1, -1, 0])
    for bad in ([1, 1, 1], [0, -1, -1], [0, -1, np.nan]):
        with pytest.raises(ValueError):
            validate_signs(f, bad)
    f.loc[2, "shown"] = True
    with pytest.raises(ValueError):
        validate_signs(f, [0, -1, 1])


def test_scheduled_denominator_signed_changes_and_visibility():
    from research.backtest.decline_decision import metrics

    f = pd.DataFrame(
        dict(
            active=[True, True, False, True],
            shown=[True, True, True, False],
            sell=[1, 0, 0, 0],
            y=[1, 0, 0, 0],
            ret=[0.06, -0.06, -0.07, -0.12],
            w=[0.25, 0.25, 0.25, 0.25],
            block=[1, 2, 3, 4],
        )
    )
    m = metrics(f, np.array([0, 1, -1, 1]), True)
    assert m["scheduled_hits"] == m["gain"] == 0.5
    assert m["coverage"] == 0.5 and m["sell_rate"] == 0.25
    assert m["accuracy"] == m["precision"] == m["buy_precision"] == 1
    assert m["recall"] == m["severe_recall"] == pytest.approx(1 / 3)
    assert m["published_recall"] == 0.5 and m["net_hits"] == 2
    assert m["s2b_correct"] == 1 and m["b2s_correct"] == 1
    all_up = metrics(f, np.zeros(4), False)
    assert np.isnan(all_up["precision"]) and not all_up["support"]
    f["shown"] = False
    assert np.isnan(metrics(f, np.zeros(4), True)["accuracy"])


def test_support_needs_calendar_and_disagreements():
    from research.backtest.decline_decision import supported

    assert not supported(np.ones(100, bool), np.zeros(100))
    assert not supported(np.arange(100) < 99, np.arange(100) // 10)
    assert supported(np.ones(100, bool), np.arange(100) // 10)


def test_undefined_draw_is_inconclusive():
    from research.backtest.decline_decision import interval

    assert interval(np.array([1.0, np.nan])) == (None, None)
    assert interval(np.array([0.5, 0.5])) == (0.5, 0.5)


def test_symmetric_magnitude_only_has_no_signed_gain():
    from research.backtest.decline_study import MODELS, add_shocks, fit

    # Conditional D frequency depends on size only in one context. Mirror each sign exactly.
    x = np.tile([1, -1, 2, -2], 50)
    context = np.repeat([0, 1], 100)
    y = (context * (np.abs(x) > 1)).astype(int)
    g = pd.DataFrame(dict(ticker="X", h=5, x=x, stale=x, flat5=context, y=y, p=0.5, T0=0.5))
    for k in MODELS["C"]:
        if k not in g:
            g[k] = 0
    add_shocks(g)
    v, _ = fit(g, g, MODELS["V"])
    s, _ = fit(g, g, MODELS["S"])
    np.testing.assert_allclose(s, v, atol=1e-10)


def test_stress_and_missing_families():
    from research.backtest.decline_decision import matched_across, stress_status

    ref = dict(coverage=0.80, sell_rate=0.16, accuracy=0.56, severe_recall=0.2)
    s = dict(**ref, activation=0.99, changed=112)
    assert stress_status(s, ref) == "pass"
    assert stress_status(dict(s, changed=99), ref) == "unsupported"
    assert stress_status(dict(s, activation=0.2), ref) == "unsupported"
    assert stress_status(dict(s, severe_recall=0.18), ref) == "veto"
    groups = {
        "overall": {"current": ref, "S": s},
        "family_gold": {"current": ref, "S": dict(s, sell_rate=0.22)},
    }
    assert not matched_across(groups, "S", "current")
    del groups["family_gold"]
    assert matched_across(groups, "S", "current")


def test_missing_or_changed_predictions(tmp_path):
    from research.backtest.decline_decision import validate_outputs
    from research.backtest.decline_study import save_json
    from research.backtest.long_history_inputs import digest

    path = tmp_path / "inputs.json"
    path.write_text("{}")
    pred = tmp_path / "fits.json"
    pred.write_text("{}")
    save_json(
        tmp_path / "predictions.json",
        dict(inputs=digest(path), outputs={"fits.json": digest(pred)}),
    )
    with pytest.raises(ValueError):
        validate_outputs(tmp_path)


def test_paired_grid_recomputes_frozen_denominators():
    from research.backtest.decline_decision import paired
    from research.backtest.decline_study import RULES

    n = 400
    f = pd.DataFrame(
        dict(
            active=True,
            shown=np.arange(n) % 2 == 0,
            date=pd.date_range("2021-01-01", periods=n).strftime("%Y-%m-%d"),
            w=1 / n,
            ret=-0.06,
            y=0,
            flat5=True,
            ready_S=True,
            ready_V=True,
            ready_M=True,
            ready_R=True,
            S=0.3,
            M=0.3,
            V=0.4,
            R=0.4,
        )
    )
    policies = {
        n: np.zeros(len(f))
        for n in ["current", "up", "blind", *RULES, *["guard_" + k for k in RULES]]
    }
    policies.update(down=np.ones(n), S=np.ones(n))
    out = list(paired(f, True, policies, "synthetic", "shown"))
    assert {row["days"] for row in out} == {45, 90, 180}
    for row in out:
        if row["rule"] == "S" and row["stat"] == "gain_vs_up":
            assert row["value"] == pytest.approx(0.5)
        if row["rule"] == "S" and row["stat"] == "gap_active_vs_up":
            assert row["value"] == pytest.approx(1)
        if row["rule"] == "SV" and row["stat"] == "common_brier_delta":
            assert row["value"] == pytest.approx(-0.07)
        if row["rule"] == "S" and row["stat"] == "buy_precision":
            assert row["lo"] is None


def test_decision_checks_preflight_alignment():
    from research.backtest.decline_decision import check_rates

    reference = pd.DataFrame(
        [
            {
                "start": 2018,
                "lane": "shown",
                "family": "gold",
                "incumbent": 0.17,
                "p": 0.14,
                "q": 0.19,
                "L": 0.26,
                "guard_p": 0.17,
                "guard_q": 0.17,
                "guard_L": 0.17,
            }
        ]
    )
    rows = {
        "family_gold": {
            k: {"sell_rate": v}
            for k, v in {
                "current": 0.17,
                "p": 0.14,
                "q": 0.19,
                "L": 0.26,
                "guard_p": 0.17,
                "guard_q": 0.17,
                "guard_L": 0.17,
            }.items()
        }
    }
    check_rates(reference, rows, 2018, "shown")
    rows["family_gold"]["L"]["sell_rate"] += 0.00001
    with pytest.raises(ValueError):
        check_rates(reference, rows, 2018, "shown")
    with pytest.raises(ValueError):
        check_rates(reference, {}, 2018, "shown")


def test_scored_rows_cannot_be_reused_with_another_protocol(tmp_path):
    from research.backtest.decline_decision import validate_outputs
    from research.backtest.decline_study import PANELS, save_json
    from research.backtest.long_history_inputs import digest

    protocol = tmp_path / "protocol.json"
    protocol.write_text('{"ties":42}')
    inputs = tmp_path / "inputs.json"
    save_json(inputs, {"protocol": digest(protocol)})
    files = {}
    for name in ["fits.json", *(k + "-predictions.csv.gz" for k in PANELS)]:
        path = tmp_path / name
        path.write_text("test")
        files[name] = digest(path)
    save_json(tmp_path / "predictions.json", dict(inputs=digest(inputs), outputs=files))
    validate_outputs(tmp_path)
    protocol.write_text('{"ties":43}')
    with pytest.raises(ValueError):
        validate_outputs(tmp_path)
    protocol.write_text('{"ties":42}')
    (tmp_path / "fits.json").write_text("changed")
    with pytest.raises(ValueError):
        validate_outputs(tmp_path)
