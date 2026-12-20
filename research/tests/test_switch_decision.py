"""Synthetic point decisions. No historical prediction files are needed."""

import numpy as np
import pandas as pd
import pytest


def fixture(n=360):
    """Two supported families. Primary switches alternate, all rivals retain incumbent."""
    i = np.tile(np.arange(n) % 2, 2)
    date = pd.date_range("2021-01-01", periods=n, freq="4D")
    f = pd.DataFrame(
        dict(
            family=np.repeat(["gold", "crypto"], n),
            ticker=np.repeat(["GLD", "BTC-USD"], n),
            h=5,
            offset=np.arange(2 * n) % 5,
            date=np.tile(date.strftime("%Y-%m-%d"), 2),
            settle=np.tile((date + pd.Timedelta(days=5)).strftime("%Y-%m-%d"), 2),
            clock=np.tile(date.tz_localize("UTC"), 2),
            y=i,
            ret=np.where(i, 0.01, -0.05),
            p=0.5,
            sell=i,
            active=True,
            shown=True,
            rec=np.where(i, "SELL", "BUY"),
            emitted=np.where(i, "SELL", "BUY"),
            w=1 / n,
            eligible=True,
            flat5=True,
            quiet=True,
            S=0.5,
            blind=0.75,
            agree_S=True,
            direct=1 - i,
            first=i,
            positive=i,
            lag1=i,
            lag2=i,
            gain_primary=0.6,
        )
    )
    f["year"] = pd.to_datetime(f.date).dt.year
    f["block"] = (pd.to_datetime(f.date) - date.min()).dt.days // 90
    for arm in ["primary", "state", "additive", "transition", "S"]:
        f["prob_" + arm] = np.where(i, 0.2, 0.8) if arm == "primary" else 0.5
    for name in "p q L M0 C V S R M".split():
        f["rank_" + name] = f["guard_" + name] = i
        f["ready_" + name] = True
    for prefix in ["soft_", "cap_"]:
        for arm in ["primary", "state", "additive", "transition", "S", "no_agree", "shared"]:
            f[prefix + arm] = 1 - i if arm == "primary" else i
    return f.copy()


def run(f, period="2021-25", lane="internal"):
    from research.backtest.switch_decision import Report

    r = Report()
    r.evaluate(f, period, lane)
    return r


def test_joint_pass_on_both_lanes_and_negative_veto_precedence():
    from research.backtest.switch_decision import verdict

    f = fixture()
    gates = [
        g
        for period in ["2021-25", "2018-20", "2022", "2008", "2002-15", "2026"]
        for lane in ["internal", "shown"]
        for g in run(f, period, lane).gates
    ]
    assert len(gates) > 500 and verdict(gates) == "eligible_for_product_replay"
    f["ret"] = 0.0
    absent = run(f, "2022").gates
    assert verdict(absent) == "inconclusive"
    f["ret"] = np.where(f.sell.eq(1), -0.05, 0.01)
    f["y"] = 1 - f.sell
    loss = run(f, "2022").gates
    assert any(g["metric"] == "severe_recall" and g["status"] == "fail" for g in loss)
    assert verdict(absent + loss) == "stop"


def test_all_scheduled_rows_remain_in_shown_denominator_and_brier_fallback():
    from research.backtest.switch_decision import metrics

    f = fixture(2)
    f.loc[2, ["active", "eligible"]] = False
    f.loc[3, ["shown", "eligible"]] = False
    f.loc[1, "eligible"] = False
    f.loc[1:, "prob_primary"] = np.nan
    f.loc[0, "ret"] = 0.0  # flat still counts as a non-rise
    f.loc[1:, "ret"] = [-0.07, -0.05, -0.13]
    f.loc[1:, "y"] = 0
    m = metrics(f, np.array([1, 1, -1, 1]), "shown")
    assert m["scheduled_hits"] == m["sell_rate"] == 0.5
    assert m["accuracy"] == m["precision"] == m["recall"] == 1
    assert m["strict_precision"] == 0.5
    assert m["severe_recall"] == pytest.approx(1 / 3)
    assert m["false_severe"] == 1
    assert m["published_rate"] == pytest.approx(2 / 3)
    assert m["brier_delta"] == pytest.approx(-0.21)
    assert m["brier_full_delta"] == pytest.approx(-0.105)


@pytest.mark.parametrize("only", ["family", "block"])
def test_one_episode_cannot_carry_a_pass(only):
    f = fixture()
    keep = f.family.eq("gold") if only == "family" else f.block.eq(0)
    f.loc[~keep, "cap_primary"] = f.sell
    failures = [g for g in run(f).gates if g["status"] == "fail"]
    exclusion = "without_gold" if only == "family" else "block_0_origin"
    assert any(g["mask"] == exclusion and g["comparator"] == "current" for g in failures)


def test_scheduled_exposure_is_independent_of_family_support():
    f = fixture(120)
    f.loc[[117, 119], "cap_primary"] = 1
    rates = [g for g in run(f, "2018-20").gates if g["metric"] == "exposure"]
    assert any(g["mask"] == "family_gold" and g["status"] == "fail" for g in rates)
    f["cap_primary"] = f.sell
    assert all(g["status"] == "pass" for g in run(f, "2018-20").gates if g["metric"] == "exposure")


def test_agreement_support_excludes_fallback_and_unready_rank():
    f = fixture()
    f.loc[50:670, "ready_S"] = False
    f.loc[:30, "eligible"] = False
    f["agree_S"] = f.ready_S & f.eligible
    gates = [g for g in run(f).gates if g["mask"] == "agreement"]
    assert gates and all(g["status"] == "unsupported" and g["changes"] == 68 for g in gates)


def test_stress_support_counts_weight_and_changes_without_ten_block_rule():
    from research.backtest.switch_decision import verdict

    f = fixture(60)
    assert verdict(run(f, "2026").gates) == "eligible_for_product_replay"
    f.loc[:20, "eligible"] = False
    assert verdict(run(f, "2026").gates) == "inconclusive"
    f = fixture(120)
    f.loc[f.family.eq("crypto"), "w"] = 0.01 / 120
    f.loc[f.family.eq("gold"), "eligible"] = False
    assert verdict(run(f, "2026").gates) == "inconclusive"


def test_prefix_and_certificates_distinguish_ledgers_and_zero_start():
    from research.backtest.switch_decision import audit, certificate

    f = fixture(6)
    f.loc[f.ticker.eq("GLD") & f.sell.eq(1), "shown"] = False
    f.loc[~f.shown, "emitted"] = "abstain"
    assert certificate(f, "cap_primary", "shown") == pytest.approx((2 / 12, 4 / 12))
    with pytest.raises(ValueError, match="prefix"):
        audit(f)
    f["cap_primary"] = f.sell
    audit(f)
    f.loc[0, "first"] = -1
    with pytest.raises(ValueError):
        audit(f)


def test_regression_hurdles():
    assert 0.0337 * 0.148090 < 0.005 < 0.0338 * 0.148090
    assert 0.182365306744 * (2 * 0.52714 - 1) < 0.009901370791 < 0.182365306744 * (2 * 0.52715 - 1)
    h = np.array([1, 2, 3, 5, 7, 10, 14, 20, 30])
    gold = 2 * np.sum(1 / (1081 - h))
    crypto = np.sum(1 / (1574 - h[:7]))
    assert 2 * gold / 18 == pytest.approx(0.00186794, abs=1e-8)
    assert 2 * (gold + crypto) / 126 == pytest.approx(0.000338, abs=5e-7)
    assert 10 * (gold + crypto) / 126 == pytest.approx(0.001689, abs=5e-7)


def test_paired_daily_ratios_and_undefined_draws():
    from research.backtest.switch_decision import paired

    f = fixture(130)
    f["shown"] = False
    f.loc[0, "shown"] = True
    intervals = list(paired(f, "2021-25"))
    assert {row["days"] for row in intervals} == {45, 90, 180}
    shown = [
        r
        for r in intervals
        if r["lane"] == "shown"
        and r["metric"] == "accuracy"
        and r["rule"] == "cap_primary"
        and r["comparator"] == "current"
    ]
    assert len(shown) == 3 and all(r["undefined"] > 0 and r["value"] == 1 for r in shown)
    assert all("exposure" not in row["metric"] for row in intervals)


def test_credit_and_blocked_changes_use_each_local_proposal():
    from research.backtest.switch_decision import Report
    from research.backtest.switch_study import apply_policies

    f = fixture(4).iloc[:4].copy()
    f["sell"] = [0, 0, 0, 1]
    f["y"] = [0, 0, 0, 1]
    f["prob_primary"] = [0.8, 0.8, 0.9, 0.56]
    decisions = apply_policies(f)
    f = f.drop(columns=f.columns.intersection(decisions.columns)).join(decisions)
    r = Report()
    r.flow(f, dict(period="test", lane="shown"))
    rows = [c for c in r.changes if c["rule"] == "cap_primary" and c["count"]]
    blocked = next(c for c in rows if c["kind"] == "blocked")
    assert blocked["count"] == blocked["proposal_hits"] == 1
    assert blocked["net_hits"] == 0
    credit = next(c for c in rows if c["kind"] == "credit")
    assert credit["net_hits"] == 1 and credit["direction"] == "SELL_to_BUY"
    assert credit["expected_gain"] == pytest.approx(-0.12)
    f.loc[2, "proposal_cap_primary"] = 0
    with pytest.raises(ValueError, match="proposal"):
        r.flow(f, dict(period="test", lane="shown"))


def test_hindsight_count_respects_fallback_and_never_used_for_gates():
    f = fixture(60)
    f.loc[:5, "eligible"] = False
    f.loc[:5, "prob_primary"] = np.nan
    r = run(f)
    hindsight = [s for s in r.scores if s["rule"].startswith("hindsight")]
    assert len(hindsight) == 4 and all(s["sells"] == 60 for s in hindsight)
    assert all(not g["comparator"].startswith("hindsight") for g in r.gates)
    overall = next(s for s in r.scores if s["mask"] == "overall" and s["rule"] == "cap_primary")
    assert overall["within_month"] + overall["month_mix"] == pytest.approx(overall["net_vs_up"])


def test_output_is_deterministic_and_does_not_overwrite(tmp_path):
    import json

    r = run(fixture())
    paths = [tmp_path / "first", tmp_path / "second"]
    for folder in paths:
        folder.mkdir()
        (folder / "hashes.json").write_text("{}")
        r.write(folder)
        with pytest.raises(FileExistsError):
            r.write(folder)
    for name in ("scores.csv", "changes.csv", "intervals.csv", "decision.json"):
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
    out = json.loads((paths[0] / "decision.json").read_text())
    assert out["status"] == "eligible_for_product_replay" and out["retain_incumbent"]
    assert len(out["gates"]) == len(r.gates)


def test_complete_synthetic_replay_includes_stress_and_anchor(tmp_path, monkeypatch):
    import json

    from research.backtest import switch_study
    from research.backtest.switch_decision import main

    def verified(*_):
        for panel, year in [
            ("earlier", 2018),
            ("history", 2021),
            ("sector", 2007),
            ("stress", 2026),
            ("anchors", 2026),
        ]:
            f = fixture(60 if year == 2026 else 110)
            f["clock"] += pd.DateOffset(years=year - 2021)
            f["date"] = f.clock.dt.strftime("%Y-%m-%d")
            f["settle"] = (f.clock + pd.Timedelta(days=5)).dt.strftime("%Y-%m-%d")
            f["year"] = f.clock.dt.year
            if panel == "sector":
                f["shown"] = False
                f["emitted"] = "abstain"
            if panel == "anchors":
                yield panel, f.drop(columns=["blind", "eligible", "prob_primary"])
                continue
            decisions = switch_study.apply_policies(f)
            yield panel, f.drop(columns=f.columns.intersection(decisions.columns)).join(decisions)

    monkeypatch.setattr(switch_study, "verified_actions", verified)
    folder = tmp_path / "first"
    folder.mkdir()
    (folder / "hashes.json").write_text("{}")
    main(tmp_path, "first")
    decision = json.loads((folder / "decision.json").read_text())
    assert decision["status"] == "inconclusive"  # only five main blocks
    scores = pd.read_csv(folder / "scores.csv")
    assert set(scores.period) == {
        "2018-20",
        "2021-25",
        "2002-15",
        "2022",
        "2008",
        "2026",
        "anchored",
    }
    assert scores.query('period == "2008"').lane.unique().tolist() == ["internal"]
    assert set(scores.query('period == "anchored"').rule) == {"current", "up", "down"}
    changes = pd.read_csv(folder / "changes.csv")
    assert set(changes.period) == set(scores.period) - {"anchored"}


def test_rejects_missing_eligible_probabilities_and_altered_fallback():
    from research.backtest.switch_decision import audit

    f = fixture()
    f.loc[0, "prob_primary"] = np.nan
    with pytest.raises(ValueError, match="probability"):
        audit(f)
    f.loc[0, "eligible"] = False
    with pytest.raises(ValueError, match="fallback"):
        audit(f)


def test_strict_and_inclusive_margins_and_fractional_blind():
    from research.backtest.switch_decision import Report, metrics

    r = Report()
    for gain, threshold, op in [
        (1e-12, 0, ">"),
        (0.005 - 9e-13, 0.005, ">="),
        (-0.01, 0.01, "abs<="),
        (0.001 + 2e-12, 0.001, "<="),
    ]:
        r.gate({}, "primary", "other", "gain", gain, threshold, op)
    assert [g["status"] for g in r.gates] == ["fail", "pass", "pass", "fail"]
    f = fixture(4)
    f.loc[0, "blind"] = 0.1
    expected = (0.1 + 3 * 0.75 + 4 * 0.25) / 8
    row = metrics(f, f.blind.to_numpy(), "internal", "blind")
    assert row["scheduled_hits"] == pytest.approx(expected)
    assert "support" not in row


def test_undefined_stress_fraction_emits_inconclusive_json(tmp_path):
    import json

    f = fixture(4)
    f["shown"] = False
    f.loc[0, "shown"] = True
    f.loc[0, "active"] = False
    f.loc[0, "eligible"] = False
    r = run(f, "2026", "shown")
    (tmp_path / "hashes.json").write_text("{}")
    r.write(tmp_path)
    assert json.loads((tmp_path / "decision.json").read_text())["status"] == "inconclusive"


def test_buy_diagnostic_excludes_inactive_non_sell_rows():
    f = fixture(12)
    f.loc[0, ["active", "eligible"]] = False
    f.loc[0, ["rec", "emitted"]] = "HOLD"
    rows = {r["mask"]: r for r in run(f).scores if r["rule"] == "current"}
    assert rows["overall"]["n"] == 24
    assert rows["current_buy"]["n"] == rows["current_buy"]["calls"] == 11
    assert rows["current_buy"]["severe_scheduled"] == 11
    assert rows["current_sell"]["n"] == 12
