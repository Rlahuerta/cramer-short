import numpy as np
import pandas as pd
import pytest


def test_price_prefix_and_availability():
    from research.backtest.long_history_inputs import prefix_keys, verify_series

    dates = ["2020-02-28", "2020-02-29", "2020-03-01", "2020-03-02"]
    closes = [1.0, 1.001, 1.0, 1.002]
    origin = [1.0, 1.0, 1.0, 1.0]
    meta = dict(
        symbol="BTC-USD",
        currency="USD",
        exchangeName="CCC",
        exchangeTimezoneName="UTC",
        retrieved="2020-03-03T00:00:00Z",
    )
    data = dict(dates=dates, closes=closes, provenance=meta)
    frozen = dict(dates=dates, closes=origin)

    def check(series):
        return verify_series("BTC-USD", series, frozen, dates)

    check(data)
    for bad in [
        dict(dates=dates[1:]),
        dict(dates=dates[:3] + [dates[-2]]),
        dict(closes=closes[:3] + [0.5]),
        dict(closes=closes[:3] + [np.nan]),
        dict(provenance=dict(meta, currency="USDT")),
        dict(provenance=dict(meta, retrieved="2020-03-02T23:59:59Z")),
        dict(provenance=dict(meta, symbol="ETH-USD")),
    ]:
        with pytest.raises(ValueError):
            check(dict(data, **bad))
    first = prefix_keys("BTC-USD", dates, closes)
    assert first[2] == prefix_keys("BTC-USD", dates, closes[:3] + [2.0])[2]
    assert first[2] != prefix_keys("BTC-USD", dates, [2.0] + closes[1:])[2]
    assert first[2] != prefix_keys("BTC-USD", dates, closes[:2] + [1.04, 1.0])[2]


def test_input_revisions_do_not_backfill_a_forecast():
    from research.backtest.long_history_inputs import available

    clock = "2024-01-03T00:00:00Z"
    assert available(clock, clock, clock)
    assert not available(clock, "2024-01-04T00:00:00Z", clock)
    assert not available("2024-01-04T00:00:00Z", clock, clock)
    assert not available(clock, None, clock)


def test_pairing_rejects_missing_extra_duplicate_or_changed_snapshots():
    from research.backtest.long_history_inputs import validate_pair

    frame = pd.DataFrame(
        dict(
            panel="history",
            ticker="X",
            h=1,
            date=["a", "b"],
            settle=["b", "c"],
            snapshot=["x", "y"],
            prefix=["p", "q"],
            version="source",
            y=[0, 1],
        )
    )
    validate_pair(frame, frame.copy())
    for bad in [
        frame.head(1),
        pd.concat([frame, frame]),
        frame.assign(prefix="bad"),
        frame.assign(snapshot="bad"),
        frame.assign(panel="other"),
        frame.assign(y=0),
        frame.assign(version="fixture"),
        frame.iloc[::-1],
    ]:
        with pytest.raises(ValueError):
            validate_pair(frame, bad)


def test_gain_prefix_uses_settled_endpoints_and_inclusive_anniversary():
    from research.backtest.long_history import rates

    d = ["2020-02-27", "2020-02-29", "2021-02-26", "2021-02-28", "2021-03-01"]
    p = [1.0, 1.001, 1.0, 1.002, 1.0]
    a = rates(d, p, d[3], np.int64(2))
    assert (a["L"], a["F1"], a["A"]) == (0.5, 1.0, 0.625)
    assert a == rates(d[:-1], p[:-1], d[3], 2)
    assert a == rates(d, p[:-1] + [200.0], d[3], 2)
    assert rates(d, [1.0] * 5, d[3], 2)["L"] == 0.0
    assert rates(d, p, d[1], 2) is None
    assert rates(d, p, d[2], 1)["L"] == 0.5
    for bad in (0, True, np.bool_(True), 2.5):
        with pytest.raises(ValueError):
            rates(d, p, d[3], bad)
    with pytest.raises(ValueError):
        rates(d, p, "2021-02-27", 1)
    with pytest.raises(ValueError):
        rates([d[0]] + d, [1.0] + p, d[3], 1)


def test_frozen_expanding_rates_and_causal_rms():
    from research.backtest.long_history import controls, rates

    dates = pd.date_range("2015-01-01", periods=1220).strftime("%Y-%m-%d").tolist()
    prices = np.random.default_rng(42).integers(50, 101, len(dates)).astype(float)
    t = np.arange(1150, 1154)
    df = controls(dates, prices, t, 2, 900, 1100)
    for i, idx in enumerate(t):
        values = rates(dates, prices, dates[idx], 2)
        assert all(df[k].iloc[i] == v for k, v in values.items())
        assert df.B.iloc[i] == np.mean(prices[2:1100] > prices[:1098])
        assert df.E.iloc[i] == np.mean(prices[902 : idx + 1] > prices[900 : idx - 1])
        r = np.diff(np.log(prices[: idx + 1]))
        assert df.rms_ratio_full.iloc[i] == pytest.approx(
            np.sqrt(np.mean(r[-20:] ** 2) / np.mean(r**2))
        )
    prices[1154:] *= 10
    pd.testing.assert_frame_equal(df, controls(dates, prices, t, 2, 900, 1100))


def test_calendar_weights_frozen_before_filter_and_zero_denominator():
    from research.backtest.long_history import paired_interval, score

    frame = pd.DataFrame(
        dict(
            ticker=["X", "X", "X", "Y"],
            h=1,
            date=["2019-01-01", "2019-04-02", "2019-04-03", "2019-04-02"],
            y=1,
            p=[0.0, 1.0, 1.0, 1.0],
            A=1.0,
        )
    )
    mask = np.array([True, False, False, True])
    assert score(frame, mask, ["p"])["p"] == pytest.approx(0.25)
    assert score(frame, ~np.ones(4, bool), ["p"]) is None
    assert paired_interval(frame, mask, "p", "A", 1) is None
    assert paired_interval(frame, np.ones(4, bool), "p", "A", 180) == pytest.approx([1 / 6, 1 / 6])


def test_refuse_misaligned_inputs_and_unverified_results():
    from research.backtest.long_history_study import attach_controls

    days = pd.date_range("2020-01-01", periods=90).strftime("%Y-%m-%d").tolist()
    src = dict(
        ticker="X",
        panel="history",
        dates=days,
        closes=list(range(1, 91)),
        start=85,
        expanding=2,
        freeze=40,
        width=83,
        prefix=["abc"] * 90,
        horizons=[1],
    )
    ref = pd.DataFrame(dict(h=1, date=days[85:89], settle=days[86:90], y=1, prefix="abc", p=0.5))
    result = attach_controls(src, ref, "source")
    assert result.A.tolist() == [1.0] * 4
    for broken in [
        ref.iloc[1:],
        ref.assign(settle=ref.date),
        ref.assign(y=0),
        ref.assign(prefix="old"),
    ]:
        with pytest.raises(ValueError):
            attach_controls(src, broken, "source")


def test_queue_oracle_detects_a_swap_invisible_to_brier():
    from research.backtest.long_history import controls
    from research.backtest.long_history_study import verify_queues

    dates = pd.date_range("2015-01-01", periods=1200).strftime("%Y-%m-%d").tolist()
    prices = np.random.default_rng(42).integers(50, 101, len(dates)).astype(float)
    t = np.arange(1150, 1154)
    df = controls(dates, prices, t, 2, 900, 1100)
    verify_queues(dates, prices, t, 2, df)
    assert df.A.iloc[0] != df.A.iloc[-1]
    swapped = df.assign(A=df.A.to_numpy()[::-1])
    assert pytest.approx((df.A**2).mean()) == (swapped.A**2).mean()
    with pytest.raises(ValueError):
        verify_queues(dates, prices, t, 2, swapped)


def sample(year):
    days = pd.date_range(f"{year}-01-01", periods=20)
    return pd.DataFrame(
        dict(
            panel="toy",
            ticker="X",
            h=1,
            date=days.strftime("%Y-%m-%d"),
            settle=(days + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            A=0.5,
            F1=0.5,
            L=0.5,
            rms_ratio_full=1.0,
            affected=True,
            p=[0.7] * 10 + [0.3] * 10,
            T0=0.5,
            y=[1] * 6 + [0] * 4 + [1] * 4 + [0] * 6,
        )
    )


def test_pending_outcomes_and_true_signal():
    from research.backtest.long_history import fit_year

    train = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    test = sample(2021)
    pending = test.iloc[:2].copy()
    pending["date"] = ["2020-12-30", "2020-12-31"]
    pending["h"] = 2
    pending["settle"] = ["2021-01-01", "2021-01-02"]
    data = pd.concat([train, pending], ignore_index=True)
    scores, log = fit_year(data, test, 2021)
    assert log["n"] == 40 and log["beta"] == pytest.approx(0.5 / 1.001)
    assert log["clips"] == [0, 0, 0]
    np.testing.assert_allclose(log["projection"], 0.0, atol=1e-12)
    assert np.mean((scores["C1"] - test.y) ** 2) < 0.25
    for i in [40, 41]:
        changed = data.copy()
        changed.loc[i, "y"] = 1 - changed.loc[i, "y"]
        other, diag = fit_year(changed, test, 2021)
        assert diag == log
        np.testing.assert_array_equal(other["C1"], scores["C1"])
    with pytest.raises(ValueError):
        fit_year(sample(2020), test, 2021)


@pytest.mark.parametrize("case", ["inverted", "equal", "duplicate", "validation"])
def test_no_increment(case):
    from research.backtest.long_history import fit_year

    train = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    test = sample(2021)
    for d in (train, test):
        if case == "inverted":
            d["T0"], d["p"] = 1 - d.p, 0.5
        elif case == "equal":
            d["T0"] = d.p
        elif case == "duplicate":
            d["F1"] = d.p
        else:
            d["affected"] = False
    s, diag = fit_year(train, test, 2021)
    assert diag["beta"] == 0.0
    np.testing.assert_array_equal(s["C1"], s["C0star"])


def test_validation_only_row_excluded_from_increment():
    from research.backtest.long_history import fit_year

    tr = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    te = sample(2021)
    te.loc[0, "affected"] = False
    s, diag = fit_year(tr, te, 2021)
    assert diag["beta"] > 0 and s["C1"][0] == s["C0star"][0]
    assert s["C1"][1] != s["C0star"][1]


def test_guard_keeps_actions_and_does_not_credit_asymmetric_fallback():
    from research.backtest.long_history import apply_guards

    frame = pd.DataFrame(
        dict(
            panel="history",
            p=0.5,
            y=[1, 0, 1, 1, 1, 1],
            decision="calibrated",
            floor=0.2,
            validGrid=True,
            rerun=False,
            C0=0.4,
            C0star=[0.2, 0.5, 0.5, 0.5, 0.5, 0.5],
            C1=[0.1, 0.5, 0.9, 0.9, 0.9, 0.9],
        )
    )
    frame.loc[2, "rerun"] = True
    frame.loc[3, "panel"] = "anchors"
    frame.loc[4, "validGrid"] = False
    frame.loc[5, "decision"] = "raw"
    result = apply_guards(frame)
    assert result.C1_safe.tolist() == [0.5] * 6
    assert result.C0star_safe.iloc[0] == 0.2
    assert result.C1_common.equals(result.C0star_common)
    assert result.reason.tolist() == ["floor", "ok", "rerun", "anchors", "grid", "surface"]


def test_rejects_bad_fit_and_clips_output(monkeypatch):
    from types import SimpleNamespace

    from research.backtest import long_history as lh

    tr = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    test = sample(2021)
    test["A"] = 0.99
    test["T0"] = 0.99
    test["p"] = 1.0
    test.loc[1, ["A", "T0", "p"]] = [0.1, 0.9, 0.1]
    scores, log = lh.fit_year(tr, test, 2021)
    assert log["clips"][-1] > 0
    assert scores["C1"][1] == 0.001
    monkeypatch.setattr(lh, "lsq_linear", lambda *a, **k: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="converge"):
        lh.fit_year(tr, test, 2021)


def test_annual_bridge_and_excluded_family():
    from research.backtest.long_history_decision import annual

    def panel(years, name):
        return pd.concat(
            [sample(y).assign(year=y, panel=name, family="gold") for y in years], ignore_index=True
        )

    prior = panel(range(2016, 2021), "earlier")
    main = panel(range(2021, 2024), "history")
    data, logs = annual(main, prior)
    assert len(data) == 60 and len(logs) == 3
    assert logs[0]["keys"] == logs[1]["keys"] and logs[1]["cutoff"] == "2021-01-01"
    assert logs[2]["n"] == 40
    assert data.transfer.isna().all()
    changed = main.copy()
    changed.loc[changed.year == 2022, "y"] = 0
    assert np.array_equal(data.C1[:40], annual(changed, prior)[0].C1[:40])
    combined = pd.concat([main, main.assign(ticker="Y", family="crypto")], ignore_index=True)
    assert annual(combined, prior)[0].transfer.notna().sum() == 80


def test_rejects_ties_stress_failures_and_hidden_only_gains():
    from research.backtest.long_history_decision import failure_reasons
    from research.backtest.long_history_study import RIVALS

    scores = dict.fromkeys(
        RIVALS + ["T0", "C0", "C0star", "C0_safe", "C0star_safe", "C0star_common"], 0.25
    )
    scores.update(C1=0.249, C1_safe=0.249, C1_common=0.249)
    assert not failure_reasons(scores, "primary")
    for key in ["B", "q", "C0star", "C0star_common", "C0_safe", "T0"]:
        assert failure_reasons(dict(scores, **{key: 0.249}), "primary")
    assert failure_reasons(dict(scores, C1_safe=0.24951), "primary")
    assert failure_reasons(dict(scores, C1_safe=0.25101), "stress")
    assert not failure_reasons(dict(scores, C1=0.251), "stress")
    assert failure_reasons(None, "primary")
    assert failure_reasons(dict(scores, C1=np.nan), "primary")
    assert failure_reasons(scores, "anchors")
    assert not failure_reasons(
        dict(
            scores, C1_safe=0.25, C0_safe=0.25, C0star_safe=0.25, C1_common=0.25, C0star_common=0.25
        ),
        "anchors",
    )


def test_paired_arm_checks_reruns_and_no_op_origins(monkeypatch):
    from research.backtest import long_history_decision as decision

    ref = sample(2021).assign(
        panel="history",
        prefix="abc",
        version="source",
        snapshot="k",
        published=True,
        emitted="BUY",
        rerun=False,
        **{"break": False},
    )
    spec = {"inputs": {"source.history.X": ""}}
    alt = ref.assign(affected=False, branch="break", splitChanges=1)
    monkeypatch.setattr(decision, "load_arm", lambda *_: alt)
    assert decision.paired_panel(None, spec, ref).affected.sum() == 0
    alt.loc[0, "rerun"] = True
    with pytest.raises(ValueError):
        decision.paired_panel(None, spec, ref)
    alt.loc[0, "rerun"] = False
    alt.loc[0, "p"] = 0.9
    with pytest.raises(ValueError):
        decision.paired_panel(None, spec, ref)


def test_no_public_sector_is_unavailable_not_a_pass():
    from research.backtest.long_history_decision import evaluate
    from research.backtest.long_history_study import RIVALS

    frame = sample(2021).assign(
        panel="sector",
        family="sector",
        published=False,
        emitted="abstain",
        rec="HOLD",
        alt_emitted="abstain",
        alt_public=False,
        rerun=False,
        reason="ok",
        transfer=np.nan,
        branch="ordinary",
        splitChanges=1,
        ten_years=True,
        offset=0,
        **{"break": False},
    )
    for key in RIVALS + [
        "C0",
        "C0star",
        "C1",
        "C0_safe",
        "C0star_safe",
        "C1_safe",
        "C1_common",
        "C0star_common",
        "half",
    ]:
        frame[key] = 0.5
    results, _, _ = evaluate("2008", frame, "stress")
    assert results[-1]["status"] == "unavailable"
    assert results[0]["status"] == "pass"
    results, _, _ = evaluate("2018-20", frame, "primary")
    assert results[-1]["status"] == "fail"
    assert results[0]["status"] == "fail"


def test_study_checks_source_identity_even_for_supplied_results():
    from research.backtest.long_history_study import attach_controls

    days = pd.date_range("2020-01-01", periods=90).strftime("%Y-%m-%d").tolist()
    src = dict(
        ticker="X",
        panel="history",
        dates=days,
        closes=list(range(1, 91)),
        start=85,
        expanding=2,
        freeze=40,
        width=83,
        prefix=["abc"] * 90,
        horizons=[1],
    )
    ref = pd.DataFrame(
        dict(
            h=1,
            date=days[85:89],
            settle=days[86:90],
            y=1,
            prefix="abc",
            p=0.5,
            ticker="OTHER",
            panel="history",
            version="source",
        )
    )
    with pytest.raises(ValueError):
        attach_controls(src, ref, "source")


def test_scheduled_masks_and_published_rows_are_checked():
    from research.backtest.long_history_study import check_reference

    d = sample(2021).assign(
        snapshot="x",
        prefix="y",
        version="fixture",
        rec="HOLD",
        emitted="HOLD",
        published=True,
        shown=True,
        rerun=False,
        **{"break": False},
    )
    check_reference(d, d.copy())
    for bad in [
        d.assign(emitted="BUY"),
        d.assign(rerun=True),
        d.assign(p=0.25),
        d.assign(published=False),
    ]:
        with pytest.raises(ValueError):
            check_reference(d, bad)


def test_late_or_unknown_vintage_disables_nonresearch_forecasts():
    from research.backtest.long_history_inputs import eligible_prefix

    data = dict(closeTimes=["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"], firstKnown=None)
    clock = "2024-01-03T00:00:00Z"
    assert not eligible_prefix(data, 1, clock)
    data["firstKnown"] = ["2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z"]
    assert eligible_prefix(data, 0, clock)
    assert not eligible_prefix(data, 1, clock)
    assert eligible_prefix(data, 1, "2024-01-04T00:00:00Z")
    data["firstKnown"][0] = "2024-01-05T00:00:00Z"
    assert not eligible_prefix(data, 1, "2024-01-04T00:00:00Z")
