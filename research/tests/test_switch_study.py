"""Offline regression fixtures for the switch study."""

import math
from itertools import product

import numpy as np
import pandas as pd
import pytest
from research.backtest.switch_study import (
    apply_policies,
    ceiling,
    decide,
    deletions,
    fit_quarter,
    preflight_bounds,
    verify_bound_pins,
)


def test_archive_rejects_rehashed_or_incomplete_tree(tmp_path, monkeypatch):
    from research.backtest import switch_study as study
    from research.backtest.long_history_inputs import digest

    data = tmp_path / "study"
    data.mkdir()
    manifest = tmp_path / "SHA256SUMS"
    for content in ("original", "replaced"):
        target = data / "predictions.json"
        target.write_text(content)
        manifest.write_text(f"{digest(target)}  study/predictions.json\n")
        if content == "original":
            monkeypatch.setattr(study, "ARCHIVE", digest(manifest))
        with pytest.raises(ValueError, match="archive"):
            study.verify_legacy(tmp_path)


def paired_rows(panel):
    dates = pd.date_range("2020-12-29", periods=3, tz="UTC")
    return pd.DataFrame(
        dict(
            panel=panel,
            ticker="BTC-USD",
            h=1,
            date=dates.strftime("%Y-%m-%d"),
            settle=(dates + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            clock=dates + pd.Timedelta(days=1),
            maturity=dates + pd.Timedelta(days=2),
            snapshot=["a", "b", "c"],
            y=[0, 1, 1],
            spot=[2.0, 2.0, 3.0],
            realized=[2.0, 3.0, 4.0],
            active=[True, False, True],
            sell=[1, 0, 1],
            rec=["SELL", "HOLD", "SELL"],
            shown=True,
            emitted=["SELL", "HOLD", "SELL"],
            p=0.4,
            T0=0.5,
        )
    )


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "duplicate",
        "snapshot",
        "price",
        "clock",
        "mask",
        "repeat",
        "label",
        "contrast",
        "nonfinite",
    ],
)
def test_archive_pair_mismatch(change):
    from research.backtest.switch_study import validate_rows

    source = paired_rows("history")
    frame = source.assign(repeat=False, J=source.T0 - source.p)
    validate_rows(source.iloc[::-1], frame)
    if change == "order":
        frame = frame.iloc[::-1].reset_index(drop=True)
    elif change == "duplicate":
        frame.loc[2] = frame.loc[0]
    else:
        key, value = {
            "snapshot": ("snapshot", "a"),
            "price": ("realized", 5.0),
            "clock": ("maturity", frame.clock[0]),
            "mask": ("shown", False),
            "repeat": ("repeat", True),
            "label": ("y", 0),
            "contrast": ("J", 0.5),
            "nonfinite": ("p", np.nan),
        }[change]
        frame.loc[2, key] = value
    with pytest.raises(ValueError):
        validate_rows(source, frame)


def test_archive_anchors_reuse_only_outcome_keys():
    from research.backtest.switch_study import check_anchors, validate_rows

    stress = paired_rows("stress")
    anchor = paired_rows("anchors").assign(p=0.2)
    validate_rows(anchor, anchor.assign(repeat=False))
    check_anchors(stress, anchor)
    anchor.loc[0, "realized"] -= 0.01
    with pytest.raises(ValueError):
        check_anchors(stress, anchor)


def test_eligibility_clock_boundary_and_training_support():
    from research.backtest.switch_study import quarter_start, training_window

    q = pd.Timestamp("2023-01-01", tz="UTC")
    left = q - pd.DateOffset(months=36)
    dates = pd.date_range(left, periods=252)
    pool = pd.DataFrame(
        dict(
            date=dates.strftime("%Y-%m-%d"),
            clock=dates,
            maturity=dates + pd.Timedelta(days=30),
            sell=(np.arange(252) < 30).astype(int),
            active=True,
            y=np.arange(252) % 2,
        )
    )
    assert training_window(pool, q)[1]
    pool.loc[0, "maturity"] = q
    pool.loc[1, "clock"] = left - pd.Timedelta(seconds=1)
    tr, ready = training_window(pool, q)
    assert not ready and tr.index.min() == 2
    assert not training_window(pool.assign(y=1), q)[1]
    assert not training_window(pd.concat([pool] * 5), q)[1]
    row = paired_rows("earlier").iloc[-1]
    assert row.date == "2020-12-31"
    assert quarter_start(pd.Series([row.clock])).iloc[0] == pd.Timestamp("2021-01-01", tz="UTC")


def test_eligibility_derived_before_scoring():
    from research.backtest.switch_study import fold_windows

    origins = pd.date_range("2017-01-01", periods=366, tz="UTC")
    f = pd.DataFrame(
        dict(
            panel="earlier",
            family="crypto",
            year=origins.year,
            date=origins.strftime("%Y-%m-%d"),
            clock=origins,
            maturity=origins + pd.Timedelta(days=1),
            active=True,
            sell=np.arange(366) % 2,
            y=np.arange(366) % 2,
        )
    )
    extra = f.assign(panel="history", ticker="unavailable")
    q, train, test, eligible = next(
        fold_windows("earlier", pd.concat([f, extra], ignore_index=True))
    )
    assert eligible and len(train) == 364 and len(test) == 1 and (train.panel == "earlier").all()
    assert q == origins[-1]


def test_forecast_window_fallback_and_maturity_invariance():
    from research.backtest.switch_study import prepare_panel

    d = pd.date_range("2017-01-01", periods=368, tz="UTC")
    n = np.arange(len(d))
    full = pd.DataFrame(
        dict(
            panel="earlier",
            family="crypto",
            ticker="A",
            h=1,
            clock=d,
            date=d.strftime("%Y-%m-%d"),
            year=d.year,
            active=True,
            maturity=d + pd.Timedelta(days=1),
            snapshot=n.astype(str),
            sell=n % 2,
            y=n % 3 == 0,
            repeat=False,
            p=0.51,
            T0=0.5,
            q=0.51,
            L=0.53,
            J=-0.01,
            logh=0.0,
            z1=n % 4,
            z5=n % 5,
            z20=n % 6,
            dd=-0.3,
            vol_ratio=0.0,
            neg=0.4,
            flat5=True,
        )
    )
    data, audit = prepare_panel("earlier", full, {}, True)
    change = full.copy()
    change.loc[364:, "y"] = ~change.y.iloc[364:]
    after, audit2 = prepare_panel("earlier", change, {}, True)
    assert len(data) == 3 and audit == audit2 and data.eligible.all()
    assert data.prob_primary.equals(after.prob_primary)
    assert data.prob_primary.between(0, 1).all()
    assert data.effective_primary.equals(data.prob_primary)
    assert audit[0]["train_ids"]["earlier"] == list(range(364))
    assert audit[0]["cells"][0]["dates"] == 364
    assert audit[0]["rise_dates"] == 122 and audit[0]["down_dates"] == 242
    unsupported, _ = prepare_panel("earlier", full.assign(sell=0), {}, True)
    assert not unsupported.eligible.any() and unsupported.prob_primary.isna().all()
    assert unsupported.effective_primary.eq(0.49).all()
    assert len(data) == len(unsupported)


def test_archive_changed_training_digest():
    from research.backtest.switch_study import check_old_fits

    f = paired_rows("earlier").assign(year=2020, family="crypto", full=True, x=0.1, stale=0.5)
    log = dict(
        panel="earlier",
        year=2021,
        family="crypto",
        block="baseline",
        train=2,
        score=0,
        digest="changed",
    )
    with pytest.raises(ValueError, match="digest"):
        check_old_fits(f, [log])


@pytest.mark.parametrize(
    "file",
    [
        "protocol.json",
        "preflight.json",
        "bounds.csv",
        "eligibility.csv",
        "fits.json",
        "actions.csv.gz",
    ],
)
def test_protocol_refuses_modified_evidence(tmp_path, file):
    from research.backtest.switch_study import seal, verify_seal

    names = [
        "protocol.json",
        "preflight.json",
        "bounds.csv",
        "eligibility.csv",
        "fits.json",
        "actions.csv.gz",
    ]
    for name in names:
        (tmp_path / name).write_text("{}")
    seal(tmp_path, names)
    verify_seal(tmp_path, names)
    (tmp_path / file).write_text("different")
    with pytest.raises(ValueError):
        verify_seal(tmp_path, names)


def test_protocol_fails_closed_on_unknown_or_unsupported_checks():
    from research.backtest.switch_study import preflight_status

    assert preflight_status(["diagnostic", "pass"]) == "continue"
    assert preflight_status(["inconclusive", "stop"]) == "stop"
    assert preflight_status(["pass", "inconclusive"]) == "inconclusive"
    for items in ([], ["diagnostic"], ["unknown"]):
        with pytest.raises(ValueError):
            preflight_status(items)


def test_protocol_refuses_misaligned_decision_keys():
    from research.backtest.switch_study import ID_COLS, attach_actions

    f = paired_rows("earlier")
    actions = f[ID_COLS].assign(cap_primary=[0, -1, 1])
    assert attach_actions(f, actions).cap_primary.tolist() == [0, -1, 1]
    with pytest.raises(ValueError):
        attach_actions(f, actions.iloc[::-1])
    with pytest.raises(ValueError):
        attach_actions(f, actions.assign(cap_primary=1))


@pytest.mark.parametrize("change", ["stop", "revision", "archive", "run", "invalid"])
def test_protocol_blocks_stale_or_invalid_score(tmp_path, monkeypatch, change):
    from research.backtest import switch_study as study
    from research.backtest.decline_study import save_json

    monkeypatch.setattr(study, "protocol", lambda b: {"base": str(b), "revision": "ok"})
    data = study.protocol(tmp_path)
    if change == "revision":
        data["revision"] = "different"
    save_json(tmp_path / "protocol.json", data)
    save_json(tmp_path / "preflight.json", {"status": "stop" if change == "stop" else "continue"})
    for name in ("bounds.csv", "eligibility.csv"):
        (tmp_path / name).write_text("test")
    study.seal(tmp_path, study.FROZEN)
    if change == "run":
        (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(ValueError):
        study.check_run(
            tmp_path,
            "../bad" if change == "invalid" else "first",
            tmp_path / "elsewhere" if change == "archive" else tmp_path,
        )


def test_archive_rejects_bad_fallback():
    from research.backtest.switch_study import check_eligibility

    with pytest.raises(ValueError, match="fallback"):
        check_eligibility([])


def test_forecast_deterministic_row_key_digest():
    from research.backtest.switch_study import hash_rows

    frame = paired_rows("earlier")
    assert hash_rows(frame) == hash_rows(frame.copy())
    assert hash_rows(frame) != hash_rows(frame.iloc[::-1])


@pytest.mark.parametrize(
    "bad", ["missing", "out_of_range", "fallback", "feature", "ready", "threshold"]
)
def test_archive_validates_feature_and_control_availability(bad):
    from research.backtest.switch_study import validate_rows

    source = paired_rows("history").assign(z5=0.0)
    frame = source.assign(
        repeat=False,
        J=np.nan,
        S=[0.4, np.nan, np.nan],
        ready_S=[True, False, False],
        cut_S=[np.inf, np.nan, np.nan],
        rank_S=[1, -1, 1],
    )
    validate_rows(source, frame)
    if bad == "feature":
        frame.loc[2, "z5"] = source.loc[2, "z5"] = np.inf
    elif bad == "fallback":
        frame.loc[2, "rank_S"] = 0
    elif bad == "threshold":
        frame.loc[0, "cut_S"] = np.nan
    elif bad == "ready":
        frame.loc[1, "ready_S"] = True
    else:
        frame.loc[0, "S"] = np.nan if bad == "missing" else -0.3
    with pytest.raises(ValueError):
        validate_rows(source, frame)


def test_archive_reverified_before_regeneration(tmp_path, monkeypatch):
    from research.backtest import switch_study as study
    from research.backtest.decline_study import save_json

    monkeypatch.setattr(study, "protocol", lambda b: {"base": str(b)})

    def modified(base):
        raise ValueError("changed legacy receipt")

    monkeypatch.setattr(study, "verify_legacy", modified)
    save_json(tmp_path / "protocol.json", study.protocol(tmp_path))
    save_json(tmp_path / "preflight.json", {"status": "continue"})
    for f in ["eligibility.csv", "bounds.csv"]:
        (tmp_path / f).write_text("ok")
    study.seal(tmp_path, study.FROZEN)
    with pytest.raises(ValueError, match="changed legacy receipt"):
        study.check_run(tmp_path, "second")


def forecast_fixture():
    n = np.arange(60)
    tr = pd.DataFrame(
        dict(
            ticker=np.where(n < 48, "A", "B"),
            h=np.where(n < 36, 1, 30),
            sell=(n % 4 < 2).astype(int),
            repeat=n % 4 == 1,
            y=(n % 7 < 5).astype(int),
            q=0.4 + n / 300,
            L=0.51,
            T0=0.6 - n / 500,
            p=0.45 + n / 700,
            vol_ratio=-n / 70,
            z1=n % 5,
            z5=n % 6,
            z20=n % 7,
            dd=-(n % 8),
            neg=n % 6 / 5,
            flat5=n % 3 == 1,
        )
    )
    tr["logh"] = np.log(tr.h)
    tr["J"] = tr.T0 - tr.p
    test = tr.loc[[37, 39]].assign(ticker="NEW", q=0.95)
    return tr, test


def test_forecast_train_only_scaling_and_nonrise():
    tr, test = forecast_fixture()
    pred, log = fit_quarter(tr, test)
    assert pred.index.equals(test.index)
    state = ["logh", "q", "L", "sell", "repeat", "vol_ratio", "shared"]
    additive = state + ["z1", "z5", "z20", "dd", "neg", "flat5"]
    primary = additive + ["sell_z5", "sell_z20", "sell_dd"]
    assert [log[k]["columns"] for k in ("state", "additive", "primary", "transition")] == [
        state,
        additive,
        primary,
        primary + ["J"],
    ]
    assert log["state"]["mean"][0] == pytest.approx(2 * math.log(30) / 3)
    assert log["state"]["scale"][2] == 1
    for k, row in test.iterrows():
        features = [
            math.log(row.h),
            row.q,
            row.L,
            row.sell,
            int(row["repeat"]),
            row.vol_ratio,
            1 - row.T0,
            row.z1,
            row.z5,
            row.z20,
            row.dd,
            row.neg,
            int(row.flat5),
            row.sell * row.z5,
            row.sell * row.z20,
            row.sell * row.dd,
            row.T0 - row.p,
        ]
        for name, info in log.items():
            intercept, *slopes = info["coefficients"]
            z = intercept + sum(
                b * (x - m) / s for x, b, m, s in zip(features, slopes, info["mean"], info["scale"])
            )
            assert pred.at[k, "prob_" + name] == pytest.approx(1 / (1 + math.exp(-z)), abs=1e-14)
    other, other_log = fit_quarter(tr, test.assign(y=1 - test.y, rank_S=1, ticker="A"))
    assert log == other_log
    pd.testing.assert_frame_equal(pred, other)


def test_forecast_missing_diagnostic_keeps_primary_and_nested_samples():
    tr, test = forecast_fixture()
    full, _ = fit_quarter(tr, test)
    test.loc[37, "J"] = np.nan
    scores, _ = fit_quarter(tr, test)
    assert np.isnan(scores.at[37, "prob_transition"])
    assert scores.at[39, "prob_transition"] == pytest.approx(full.at[39, "prob_transition"])
    tr.loc[0, "J"] = np.nan
    missing, log = fit_quarter(tr, test)
    assert missing.prob_transition.isna().all()
    assert log["transition"]["failure"] == "missing training J"
    for arm in ("prob_state", "prob_additive", "prob_primary"):
        assert scores[arm].equals(full[arm]) and missing[arm].equals(full[arm])


def test_forecast_invalid_supported_fit_aborts():
    tr, test = forecast_fixture()
    with pytest.raises(ValueError, match="training support"):
        fit_quarter(tr.assign(y=1), test)
    with pytest.raises(ValueError, match="primary|forecast|additive"):
        fit_quarter(tr, test.assign(z5=np.nan))


def balance_fixture(sell, down):
    f = pd.DataFrame(
        dict(
            sell=sell,
            shown=False,
            ticker="A",
            h=30,
            S=1 - np.array(down),
            clock=pd.date_range("2022-12-30", periods=len(sell), tz="UTC"),
            prob_primary=down,
            prob_additive=down,
            prob_state=down,
            prob_transition=down,
            ready_S=True,
            rank_S=1 - np.array(sell),
        )
    )
    f["active"] = f.sell.ne(-1)
    f["eligible"] = f.active & f.prob_primary.notna()
    return f


def test_balance_penalty_boundaries_and_ties():
    for i, step in [(0, 1), (1, -1)]:
        assert decide(i, 1 - i, 2 * step, capped=True) == (i, 2 * step)
        assert decide(i, 1 - i, 2 * step, capped=False) == (1 - i, 3 * step)
        assert decide(i, 1 - i, 10 * step, capped=False) == (i, 10 * step)
        assert decide(i, 0.5 + step * 0.025, 0, capped=True) == (i, 0)
        assert decide(i, 0.5 + step * 0.075, step, capped=True) == (i, step)
        out = apply_policies(balance_fixture([i] * 12, [1.0 - i] * 12))
        assert out.soft_primary.tolist() == [1 - i] * 10 + [i] * 2
        assert out.cap_primary.tolist() == [1 - i] * 2 + [i] * 10
        assert out.direct.tolist() == [1 - i] * 12


def test_balance_credit_and_first_eligible_counterexamples():
    f = balance_fixture([0, 0, 1], [0.70, 0.70, 0.56])
    out = apply_policies(f)
    assert out["first"].tolist() == out.positive.tolist() == [1, 1, 1]
    assert out.cap_primary.tolist() == [1, 1, 0]
    assert out.gain_primary.iloc[2] == pytest.approx(-0.12)
    assert out.cost_cap_primary.iloc[2] == pytest.approx(-0.15)
    assert out.credit_cap_primary.iloc[2] == pytest.approx(0.15)
    assert out.reason_positive.iloc[2] == "nonpositive"
    assert out.reason_cap_primary.iloc[2] == "accepted"
    late = apply_policies(balance_fixture([0] * 4, [0.51, 0.56, 0.90, 0.50]))
    assert late["first"].tolist() == [1, 1, 0, 0]
    assert late.cap_primary.tolist() == [0, 1, 1, 0]
    assert late.reason_first.iloc[2] == "blocked" and late.direct.iloc[3] == 0


def test_balance_chronology_visibility_hold_fallback_and_delays():
    f = balance_fixture(
        [0, 1, 0, -1, 1, 0, 1, 0, 0], [0.7, 0.4, 0.7, 0.8, np.nan, 0.9, 0.6, 0.55, 0.7]
    )
    f.loc[[1, 6, 7], "shown"] = True
    f.loc[4, "S"] = 1.0
    out = apply_policies(f)
    assert out.cap_primary.tolist() == [1, 0, 1, -1, 1, 0, 1, 1, 0]
    assert out.before_cap_primary.tolist() == [0, 0, 1, 2, 2, 2, -1, -1, 2]
    assert out.after_cap_primary.tolist() == [1, -1, 2, 2, 2, 2, -1, 0, 2]
    assert out.reason_cap_primary.tolist()[3:6] == ["hold", "fallback", "blocked"]
    assert out.proposal_cap_primary.iloc[5] == 1
    assert out.lag1.tolist() == [0, 0, 0, -1, 0, 1, 1, 1, 0]
    assert out.lag2.tolist() == [0, 0, 0, -1, 0, 0, 0, 1, 1]
    assert out.cap_S.iloc[4] == 1 and np.isnan(out.prob_S.iloc[4])
    actions = [
        p + k
        for p in ("cap_", "soft_")
        for k in ("state", "additive", "primary", "S", "transition", "shared", "no_agree")
    ]
    actions += ["direct", "first", "positive"]
    assert out[actions + ["lag1", "lag2"]].dtypes.eq("int8").all()
    assert out[actions].iloc[3].eq(-1).all() and out[actions].iloc[4].eq(1).all()
    reversed_f = f.iloc[::-1].reset_index(drop=True).assign(y=0, ret=-0.1)
    pd.testing.assert_frame_equal(out, apply_policies(reversed_f).iloc[::-1].reset_index(drop=True))


def test_balance_agreement_replay_shared_state_and_missing_controls():
    f = balance_fixture([0] * 4, [0.9] * 4)
    f["prob_additive"] = 0.50
    f.loc[0, "rank_S"] = 0
    f.loc[1:2, ["rank_S", "ready_S"]] = [0, False]
    f.loc[1, "S"] = np.nan
    f.loc[0, "prob_transition"] = np.nan
    out = apply_policies(f)
    assert out.agree_S.tolist() == [True, False, False, False]
    assert out.cap_primary.tolist() == [1, 1, 0, 0]
    assert out.cap_no_agree.tolist() == out.cap_transition.tolist() == [0, 1, 1, 0]
    assert out.cap_S.tolist() == [1, 0, 1, 0]
    assert out.cap_shared.tolist() == [1] * 4
    assert out.cap_additive.tolist() == [0] * 4


def test_balance_local_proposals_do_not_borrow_other_ledgers():
    f = balance_fixture([0, 0, 0, 1], [0.9, 0.9, 0.9, 0.6])
    out = apply_policies(f)
    assert out.soft_primary.tolist() == [1, 1, 1, 0]
    assert out.cap_primary.tolist() == [1, 1, 0, 1]
    assert out.proposal_cap_primary.tolist() == [1, 1, 1, 1]
    assert out.reason_cap_primary.tolist()[-2:] == ["blocked", "threshold"]


def test_balance_no_silent_fallback_on_missing_required_probability():
    f = balance_fixture([0, 1, 0], [0.98, 0.1, 0.9])
    for arm in ("prob_primary", "prob_additive", "prob_state"):
        with pytest.raises(ValueError, match="probability"):
            apply_policies(f.assign(**{arm: np.nan}))


def test_balance_all_control_traces_include_missing_and_agreement_reasons():
    f = balance_fixture([0, 0, 1], [0.7, 0.8, 0.2])
    f.loc[0, "prob_transition"] = np.nan
    f.loc[1, "S"] = np.nan
    f.loc[2, "rank_S"] = 1
    actions = apply_policies(f)
    for arm in ("soft", "cap"):
        assert actions.at[0, "reason_" + arm + "_transition"] == "fallback"
        assert actions.at[1, "reason_" + arm + "_S"] == "fallback"
        assert actions.at[2, "reason_" + arm + "_no_agree"] == "agreement"
        assert actions["before_" + arm + "_shared"].equals(actions["before_" + arm + "_additive"])
        for name in ("state", "additive", "transition", "S", "no_agree", "shared"):
            key = arm + "_" + name
            assert np.array_equal(
                actions["after_" + key] - actions["before_" + key], actions[key] - f.sell
            )


def test_ceiling_exhaustive():
    # Independent exhaustive enumeration of legal paths, including zero and flat rewards.
    for n in range(6):
        bits = list(product((0, 1), repeat=n))
        for base in bits:
            paths = [a for a in bits if np.all(np.abs(np.cumsum(np.subtract(a, base))) <= 2)]
            for down in bits:
                gains = [(sum(s * (2 * d - 1) for s, d in zip(a, down)), a) for a in paths]
                for free in bits:
                    choices = [{0, 1} if ok else {i} for ok, i in zip(free, base)]
                    oracle = max(v for v, a in gains if all(s in c for s, c in zip(a, choices)))
                    assert ceiling(base, down, choices, [1] * n) == oracle


def test_ceiling_excluded_dates_still_move_balance():
    assert ceiling([0, 1, 0], [1] * 3, [{0, 1}] * 3, [0.2, 0, 0.3], limit=1) == 0.5
    assert ceiling([1] * 3, [0] * 3, [{0, 1}] * 3, [1] * 3) == -1
    assert ceiling([0] * 6, [1] * 6, [{0, 1}] * 6, [1] * 6, limit=10) == 6


def _ceiling_fixture():
    dates = [
        "2021-12-29",
        "2021-12-30",
        "2021-12-31",
        "2022-01-03",
        "2022-01-04",
        "2022-01-05",
        "2022-01-06",
        "2022-01-07",
        "2023-01-03",
    ]
    clock = pd.to_datetime(dates, utc=True)
    f = pd.DataFrame(
        dict(
            panel="history",
            ticker="GLD",
            family="gold",
            h=1,
            date=dates,
            year=clock.year,
            settle=dates[1:] + ["2023-01-04"],
            clock=clock,
            block=(clock - clock.min()).days // 90,
            w=1 / len(dates),
            shown=[True] * 5 + [False] * 4,
            active=[True] * 8 + [False],
            eligible=[True] * 7 + [False, False],
            y=0,
            ret=0.0,
            sell=0,
            ready_S=True,
            flat5=True,
            blind=0.25,
        )
    )
    for name in ("p", "q", "L", "M0", "C", "V", "S", "R", "M"):
        f["rank_" + name] = f["guard_" + name] = np.where(f.active, 0, -1)
    return f


def test_ceiling_archive_masks_and_schedule():
    f = _ceiling_fixture()
    keep = dict(deletions(f))
    assert keep["gold_2023_origin"].sum() == 8
    assert keep["gold_2023_overlap"].sum() == 7  # includes the call settling on 3 Jan
    assert keep["block_0_origin"].sum() == 1
    rows = preflight_bounds(f)

    def get(check, variant="capped", rival="incumbent", scope="overall", pop="internal"):
        (row,) = [
            r
            for r in rows
            if (r["check"], r["variant"], r["rival"], r["scope"], r["population"])
            == (check, variant, rival, scope, pop)
        ]
        return row

    # Active calls across two years, one balance per visibility. Withheld and HOLD stay in W.
    assert get("hits")["upper"] == pytest.approx(4 / 9)
    assert get("hits", pop="shown")["upper"] == pytest.approx(2 / 9)
    assert get("hits", "penalty", "blind")["upper"] == pytest.approx((7 - 8 * 0.25) / 9)
    assert get("hits", "penalty", "down")["status"] == "stop"
    exclusion = get("hits", "penalty", "up", "year_2021_origin")
    assert exclusion["upper"] == pytest.approx(4 / 5)
    assert exclusion["scheduled_weight"] == pytest.approx(6 / 9)
    assert get("buy_precision_margin", rival="absolute")["status"] == "stop"
    assert get("exposure", "penalty")["increase"] == pytest.approx(7 / 9)
    assert get("exposure", "penalty")["decrease"] == 0
    assert get("exposure", "penalty")["status"] == "diagnostic"
    assert get("severe_recall")["status"] == "inconclusive"
    assert get("side_support", "fixed")["status"] == "inconclusive"
    with pytest.raises(ValueError, match="ceiling"):
        verify_bound_pins(rows)


def test_ceiling_stress_keeps_entering_balance():
    f = _ceiling_fixture()
    # Cancelling two pre-2022 SELLs can create room for four switches in 2022.
    f["shown"] = True
    f.loc[:1, "sell"] = 1
    f.loc[3:7, "ret"] = -0.05
    f["panel"] = "sector"
    f["year"] -= 14
    f["date"] = (f.clock - pd.DateOffset(years=14)).dt.strftime("%Y-%m-%d")
    rows = preflight_bounds(f)
    stress = {r["check"]: r for r in rows if r["scope"] == "2008" and r["variant"] == "capped"}
    assert stress["accuracy"]["upper"] == pytest.approx(4 / 5)
    assert stress["severe_recall"]["upper"] == pytest.approx(4 / 5)
    assert stress["accuracy"]["denominator"] == pytest.approx(1)


def test_ceiling_stress_realigns_blocks():
    f = _ceiling_fixture()
    f["date"] = [
        "2021-01-01",
        "2021-01-02",
        "2021-01-03",
        "2022-01-01",
        "2022-01-05",
        "2022-01-20",
        "2022-03-30",
        "2022-04-04",
        "2023-01-01",
    ]
    dates = pd.to_datetime(f.date)
    f["block"] = (dates - dates.min()).dt.days // 90
    f["settle"] = f.date
    rows = preflight_bounds(f)
    (support,) = [
        r
        for r in rows
        if r["check"] == "possible_changes"
        and r["population"] == "internal"
        and r["scope"] == "2022"
    ]
    assert support["blocks"] == 1


@pytest.mark.parametrize(("extra", "verdict"), [(6e-12, "pass"), (2e-12, "stop")])
def test_ceiling_sell_precision_applies_tolerance_once(extra, verdict):
    f = _ceiling_fixture()
    f["w"] = 1.0
    f["eligible"] = False
    f.loc[:1, "sell"] = 1
    f.loc[1, "y"] = 1
    # Forced SELL mass 2 at 50% precision. Only one small positive SELL opportunity.
    f.loc[2, ["ticker", "w", "eligible"]] = ["IAU", extra, True]
    rows = preflight_bounds(f)
    margins = [r for r in rows if r["check"] == "sell_precision_margin"]
    assert len(margins) == 4 and all(r["status"] == verdict for r in margins)


def test_forecast_roundoff_recovery_certifies_same_weighted_ridge(monkeypatch):
    from research.backtest import decline_study
    from research.backtest.direction_study import weights
    from research.backtest.switch_study import _switch_features

    tr, test = forecast_fixture()
    original, _ = fit_quarter(tr, test)
    monkeypatch.setattr(decline_study, "fit", lambda *args: (None, {"failure": "ABNORMAL: "}))
    scores, log = fit_quarter(tr, test)
    np.testing.assert_allclose(scores, original, atol=1e-6, rtol=0)
    w = weights(tr)
    features = _switch_features(tr)
    for info in log.values():
        assert info["solver"] == "trust-exact"
        assert info["initial_failure"].strip() == "ABNORMAL:"
        x = features[info["columns"]].to_numpy(float)
        design = np.column_stack([np.ones(len(tr)), (x - info["mean"]) / info["scale"]])
        coef = np.array(info["coefficients"])
        prob = 1 / (1 + np.exp(-design @ coef))
        grad = design.T @ ((prob - (1 - tr.y)) * w / w.sum())
        grad[1:] += 0.01 * coef[1:]
        assert abs(grad).max() < 1e-9


def test_forecast_unresolved_optimizer_failure_invalidates_replay(monkeypatch):
    from types import SimpleNamespace

    from research.backtest import decline_study
    from scipy import optimize

    tr, test = forecast_fixture()
    monkeypatch.setattr(decline_study, "fit", lambda *args: (None, {"failure": "ABNORMAL:"}))
    monkeypatch.setattr(
        optimize, "minimize", lambda *a, **k: SimpleNamespace(success=True, x=np.zeros(len(a[1])))
    )
    with pytest.raises(ValueError, match="stationarity"):
        fit_quarter(tr, test)
