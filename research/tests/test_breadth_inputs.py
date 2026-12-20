import numpy as np
import pandas as pd
import pytest
from research.backtest import breadth_inputs as bi
from research.backtest import switch_study as ss


def clock():
    days = pd.bdate_range("2021-08-20", "2021-12-03").difference(pd.to_datetime(["2021-11-25"]))
    close = (days + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
    out = pd.Series(close, index=days)
    out.loc["2021-11-26"] -= pd.Timedelta(hours=3)
    return out


def test_source_excludes_same_day_and_handles_holiday_dst_half_day_crypto():
    c = clock()
    origins = pd.to_datetime(["2021-11-08", "2021-11-26", "2021-11-29", "2021-09-30"])
    match = bi.align(origins, c)
    assert match.xnys.tolist() == ["2021-11-05", "2021-11-24", "2021-11-26", "2021-09-29"]
    assert match.breadth_close.dt.hour.tolist() == [20, 21, 18, 20]
    assert bi.align(pd.to_datetime(["2021-12-09"]), c).xnys.isna().all()


def test_size_uses_raw_sign_and_prior_sd():
    r = pd.Series([-1.0, 1.0] * 30 + [0.25, 99])
    assert bi.shock(r).iloc[60] == 0.25
    assert bi.shock(r).iloc[61] == 3
    assert bi.shock(r * 0).isna().all()
    r.iloc[2] = np.nan
    assert bi.shock(r).isna().all()


def test_basket_exclusion_precedes_completeness_and_future_values():
    c = clock()
    data = pd.DataFrame(
        {k: np.tile([-1.0, 1.0], len(c) // 2 + 1)[: len(c)] for k in bi.SECTORS}, index=c.index
    )
    data.loc["2021-11-26", "XLB"] = np.nan
    origins = pd.DataFrame(dict(ticker=["XLB", "XLI", "BTC-USD"], date="2021-11-29"))
    r = bi.features(origins, c, data)
    assert r.b.notna().to_list() == [True, False, False]
    data.loc["2021-11-29":] = 42.0
    pd.testing.assert_frame_equal(r, bi.features(origins, c, data[data.columns[::-1]]))
    with pytest.raises(ValueError):
        bi.features(origins, c, data.drop(columns="XLB"))


def test_identical_size_different_participation():
    c = clock()
    data = pd.DataFrame({k: 1.0 for k in bi.SECTORS}, index=c.index)
    day = pd.DataFrame(dict(ticker=["XLB"], date="2021-11-29"))
    data.loc["2021-11-26"] = [0] + [1.5] * 4 + [-0.5] * 4
    first = bi.features(day, c, data).iloc[0]
    data.loc["2021-11-26"] = [0] + [1.0] * 6 + [-1.0] * 2
    second = bi.features(day, c, data).iloc[0]
    assert (first.m, first.a, first.b) == (0.5, 1.0, 0.0)
    assert (second.m, second.a, second.b) == (0.5, 1.0, 0.5)


def test_basis_positive_split_and_distribution():
    bars = pd.DataFrame(
        dict(
            open=[1.0, 2.0, 0.0],
            close=[2.0, 1.0, 1.0],
            split=[False, True, False],
            distribution=[True, False, False],
        )
    )
    got = bi.session_returns(bars)
    assert got.iloc[0] == pytest.approx(np.log(2))
    assert got.iloc[1:].isna().all()
    old = [["2001-01-03", 1.0, 2.0, 1.0, 1.5, 123]]
    bars = pd.DataFrame(dict(open=[1.0], close=[1.5]), index=pd.to_datetime(["2001-01-03"]))
    bi.overlap(bars, old)
    for field in ["open", "close"]:
        with pytest.raises(ValueError):
            bi.overlap(bars.assign(**{field: 1.6}), old)


def test_duplicates_and_lookahead_rejected():
    f = pd.DataFrame(
        dict(
            ticker=["SPY"],
            date=["2021-11-29"],
            h=[1],
            active=True,
            clock=pd.to_datetime(["2021-11-29"], utc=True),
        )
    )
    y = f[["ticker", "date"]].assign(xnys="2021-11-26", breadth_close=f.clock, m=1.0, a=1.0, b=1.0)
    with pytest.raises(ValueError):
        bi.attach(f, y)
    with pytest.raises(ValueError):
        bi.attach(f, pd.concat([y, y]))
    with pytest.raises(ValueError):
        bi.attach(f, y.iloc[:0])


def test_window_excludes_prior_quarter_settlements_and_future_labels():
    q = pd.Timestamp("2021-10-01", tz="UTC")
    times = pd.to_datetime(["2018-09-30", "2021-06-30", "2021-07-01", "2021-09-30"], utc=True)
    t = pd.DataFrame(
        dict(
            clock=times, maturity=times + pd.Timedelta(days=1), sell=0, y=1, active=True, date=times
        )
    )
    got, _ = ss.training_window(t, q)
    assert list(got.index) == [1, 2]
    masks, ready = bi.omissions(got, q)
    assert not ready and any(not keep.any() for keep in masks.values())


def test_coverage_inconclusive_and_stop_priority():
    assert bi.status([0.95], [0.9], ["pass"]) == "continue"
    assert bi.status([0.94], [0.9], ["pass"]) == "inconclusive"
    assert bi.status([0.96], [0.89], ["stop"]) == "stop"


def test_stop_blocks_scores_and_tampered_parent(tmp_path):
    bi.mc.write_stage(tmp_path, "freeze", dict(status="continue"), [])
    bi.mc.write_stage(
        tmp_path, "preflight", dict(status="stop", parent=bi.digest(tmp_path / "freeze.json")), []
    )
    with pytest.raises(ValueError):
        bi.checked(tmp_path)
    (tmp_path / "freeze.json").write_text("{}")
    with pytest.raises(ValueError):
        bi.checked(tmp_path)


def test_partial_download_never_accepted(tmp_path):
    (tmp_path / "XLB.json").write_text("{}")
    with pytest.raises(ValueError, match="Incomplete"):
        bi.raw_legs(tmp_path, None, None)


def test_e2_failure_retains_anchor_eligibility(monkeypatch):
    f = pd.DataFrame(
        dict(eligible=[True, True, False], b=[1.0, np.nan, 0.5], snapshot=["1", "2", "3"])
    )
    tr = pd.DataFrame(dict(date=["d"], xnys=["d"], snapshot=["a"]))
    monkeypatch.setattr(bi, "folds", lambda *args: [("stock", 0, tr, f, {}, True, False)])
    result, _ = bi.eligibility("history", None, f)
    assert result.e1.tolist() == [True, False, False]
    assert not result.e2.any()
