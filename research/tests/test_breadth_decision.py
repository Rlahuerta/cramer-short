import numpy as np
import pandas as pd
import pytest
from research.backtest import breadth_decision as bd
from research.backtest import switch_decision as sd


def sample():
    return pd.DataFrame(
        dict(
            sell=[0, 1],
            active=True,
            eligible=True,
            e2=True,
            ticker="BTC-USD",
            h=1,
            shown=True,
            clock=pd.to_datetime(["2022-01-01", "2022-01-02"], utc=True),
            A=0.5,
            G=0.5,
            F=[0.6, 0.5],
            F_full=0.5,
            G_full=0.5,
            S=0.5,
            ready_S=False,
            rank_S=0,
            prob_transition=0.5,
            y=[0, 1],
            w=0.5,
            block=0,
            date=["2021-12-31", "2022-01-01"],
            P=0.5,
        )
    )


@pytest.mark.parametrize("variant", ["cap", "soft"])
def test_carried_balance_does_not_count_as_new_information(variant):
    f = sample()
    a = bd.apply(f)
    assert a[variant + "_primary"].tolist() == [1, 0]
    assert a[variant + "_shared"].tolist() == [1, 1]
    assert a[variant + "_additive"].tolist() == [0, 1]
    b = bd.apply(f.assign(y=1 - f.y))
    np.testing.assert_array_equal(a[variant + "_primary"], b[variant + "_primary"])
    bad = a.copy()
    bad.loc[1, variant + "_shared"] = 0
    with pytest.raises(ValueError):
        bd.audit_policy(bad)


def test_different_eligibility_and_no_inactive_changes():
    f = sample()
    f.loc[0, "eligible"] = False
    f.loc[1, "active"] = False
    f.loc[1, "eligible"] = False
    assert bd.apply(f).cap_primary.tolist() == [0, -1]


def test_gate_outcome_keeps_prior_stop():
    assert bd.verdict("stop", [dict(status="pass")]) == "stop"
    assert bd.verdict("inconclusive", [dict(status="pass")]) == "inconclusive"
    assert bd.verdict("continue", [dict(status="pass")]) == "eligible_for_product_replay"
    assert bd.verdict("continue", [dict(status="unsupported")]) == "inconclusive"
    assert bd.verdict("continue", [dict(status="fail")]) == "stop"


def test_selected_mean_uses_same_actual_calls_for_all_scores():
    f = bd.apply(sample())
    t = bd.selection(f, "cap_primary")
    assert t["n"] == 1 and t["mean_F"] == 0.6 and t["mean_A"] == 0.5 and t["rate"] == 1
    assert t["error"] == pytest.approx(-0.4)
    assert np.isnan(bd.selection(f.assign(cap_primary=0), "cap_primary")["rate"])


def test_weighted_gain_can_reverse_raw_eleven_hit_advantage():
    t = pd.DataFrame(dict(w=[0.01] * 12 + [1.0], y=[0] * 12 + [1]))
    assert (1 - 2 * t.y).sum() == 11
    assert bd.contribution(t, np.ones(13), np.zeros(13)) < 0


def test_reject_unsealed_input_and_incomplete_verdict(tmp_path):
    with pytest.raises(ValueError):
        bd.decide(tmp_path, "first")
    assert bd.verdict("continue", []) == "inconclusive"


def test_support_disallows_balance_only_changes():
    t = pd.concat([sample()] * 100, ignore_index=True)
    t["block"] = np.arange(len(t)) // 10
    check = bd.change_support(t, np.ones(len(t)), np.zeros(len(t)))
    assert check["distinct"] == 100 and check["blocks"] == 20
    assert bd.change_support(t.assign(F=t.G), np.ones(len(t)), np.zeros(len(t)))["distinct"] == 0


@pytest.mark.parametrize("margin,verdict", [(0.05, "pass"), (0.051, "fail")])
def test_tail_gate_is_inclusive_and_requires_positive_surplus(margin, verdict):
    rpt = sd.Report()
    bd.selected_gates(rpt, {}, "cap_primary", dict(error=margin, mean_F=0.5001, n=150, blocks=11))
    assert rpt.gates[-1]["status"] == verdict
    bd.selected_gates(rpt, {}, "soft_primary", dict(error=0.0, mean_F=0.5, n=150, blocks=11))
    assert rpt.gates[-2]["status"] == "fail"


def test_audit_family_mask_is_read_only_and_respects_envelope(tmp_path, monkeypatch):
    folder = tmp_path / "first"
    folder.mkdir()
    t = sample().assign(
        panel="history",
        family="crypto",
        snapshot=["a", "b"],
        settle=["x", "y"],
        e0=True,
        e1=True,
        effective_primary=0.5,
    )
    keys = bd.ss.ID_COLS + ["e0", "e1", "e2", "effective_primary"]
    t[keys].to_csv(folder / "probabilities.csv.gz", index=False)
    (tmp_path / "preflight.json").write_text("{}")
    pd.DataFrame([dict(panel="history", lane="internal", family="crypto", upper=-3.0)]).to_csv(
        folder / "supply.csv", index=False
    )
    monkeypatch.setattr(bd.bi, "checked", lambda r: (None, None))
    monkeypatch.setattr(
        bd.mc, "stage", lambda *args: dict(parent=bd.mc.digest(tmp_path / "preflight.json"))
    )
    monkeypatch.setattr(bd.bs, "paired_inputs", lambda *args: iter([("history", None, t)]))
    monkeypatch.setattr(sd, "audit", lambda f: {})
    with pytest.raises(ValueError, match="exceed their envelope"):
        bd.decide(tmp_path, "first")


def test_paired_selection_interval_uses_legacy_schema():
    t = bd.apply(sample().assign(date=["2022-01-01", "2022-01-02"]))
    row = next(bd.errors(t, "2022"))
    assert row["metric"] == "sell_error"
    assert row["lo"] == pytest.approx(-0.4) and row["hi"] == pytest.approx(-0.4)
