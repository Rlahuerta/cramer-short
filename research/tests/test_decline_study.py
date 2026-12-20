"""Synthetic, offline regression cases for the source-precision decline replay."""

import numpy as np
import pandas as pd
import pytest
from research.backtest.direction_study import apply_cutoffs, fit_cutoffs
from research.backtest.long_history_inputs import prefix_keys


def test_hurdle():
    from research.backtest.decline_study import compatible_rates, hurdle

    assert hurdle(24130, 9924) == (-4282, 2142)
    assert hurdle(3917, 1553) == (-811, 406)
    assert hurdle(10, 5) == (0, 1)
    assert hurdle(10, 6) == (2, 0)
    for n, h in [(0, 0), (3, -1), (2, 3)]:
        with pytest.raises(ValueError):
            hurdle(n, h)
    assert not compatible_rates([0.16170, 0.15295, 0.17684, 0.26553])
    assert compatible_rates([0.15, 0.17])


def test_archive_hash(tmp_path):
    from research.backtest.decline_study import verify_archive
    from research.backtest.long_history_inputs import digest

    folder = tmp_path / "data/current"
    folder.mkdir(parents=True)
    file = folder / "manifest.json"
    file.write_text("foo")
    (tmp_path / "SHA256SUMS").write_text(f"{digest(file)}  data/current/manifest.json\n")
    verify_archive(tmp_path)
    file.write_text("changed")
    with pytest.raises(ValueError):
        verify_archive(tmp_path)


def fixture():
    dates = pd.bdate_range("2018-01-01", periods=390)
    days = dates.strftime("%Y-%m-%d").tolist()
    prices = (100 + np.sin(np.arange(len(days)))).tolist()
    prefix = prefix_keys("GLD", days, prices)
    data = dict(
        ticker="GLD",
        panel="history",
        version="source",
        horizons=[1],
        width=83,
        dates=days,
        closes=prices,
        closeTimes=[x.isoformat() for x in dates.tz_localize("UTC")],
        start=384,
        freeze=301,
        expanding=0,
        prefix=prefix,
    )
    ref = pd.DataFrame(
        [
            dict(
                panel="history",
                ticker="GLD",
                version="source",
                h=1,
                date=days[i],
                settle=days[i + 1],
                y=int(prices[i + 1] > prices[i]),
                prefix=prefix[i],
                snapshot=str(i),
                p=0.6,
                rec="BUY",
                emitted="BUY",
                published=True,
                shown=True,
                rerun=False,
            )
            for i in range(384, 389)
        ]
    )
    return data, ref


@pytest.mark.parametrize(
    "bad",
    [
        "y",
        "prefix",
        "snapshot",
        "date",
        "settle",
        "rerun",
        "duplicate",
        "missing",
        "reorder",
        "emitted",
    ],
)
def test_unpaired_or_corrupt_rows(bad):
    from research.backtest.decline_study import build_rows

    data, ref = fixture()
    alt = ref.copy()
    if bad == "duplicate":
        alt = pd.concat([alt, alt])
    elif bad == "missing":
        ref, alt = ref[:-1], alt[:-1]
    elif bad == "reorder":
        ref, alt = ref[::-1], alt[::-1]
    elif bad == "emitted":
        ref.loc[0, bad] = "SELL"
    elif bad == "y":
        ref.loc[0, bad] = alt.loc[0, bad] = 1 - alt.loc[0, bad]
    elif bad == "rerun":
        alt.loc[0, bad] = True
    else:
        alt.loc[0, bad] = "corrupt"
    with pytest.raises(ValueError):
        build_rows(data, ref, alt)


def test_feature_prefix():
    from research.backtest.decline_study import build_rows

    d, f = fixture()
    actual = build_rows(d, f, f)
    d["closes"][-1] *= 2
    d["prefix"] = prefix_keys(d["ticker"], d["dates"], d["closes"])
    f.loc[4, "y"] = 1
    other = build_rows(d, f, f)
    assert actual.iloc[0].t == 384
    assert actual.iloc[0].realized == d["closes"][385]
    assert actual.flat5.equals(actual.z5.ge(0))
    pd.testing.assert_frame_equal(
        actual.drop(columns=["realized", "y", "ret"]), other.drop(columns=["realized", "y", "ret"])
    )


@pytest.mark.parametrize("fraction", [0, 0.4, 1])
def test_prequential_rank_matches_prior_only(fraction):
    from research.backtest.decline_study import rolling_rank

    rng = np.random.default_rng(42)
    n = 355
    score = np.round(rng.random(n), 1)
    sell = (rng.random(n) < fraction).astype(int)
    tie = rng.random(n)
    ends = np.maximum(0, np.arange(n) - 5)
    result, ready, cut, share = rolling_rank(score, sell, tie, ends)
    for i, j in enumerate(ends):
        if j < 60:
            assert not ready[i] and result[i] == sell[i]
            continue
        prev = slice(max(0, j - 252), j)
        bounds = fit_cutoffs(score[prev], np.where(sell[prev], "SELL", "BUY"))
        assert ready[i]
        assert (cut[i], share[i]) == bounds[0]
        assert result[i] == int(apply_cutoffs([score[i]], [tie[i]], bounds)[0] == "SELL")
    score[265:] = 1 - score[265:]
    sell[265:] = 1 - sell[265:]
    np.testing.assert_array_equal(result[:265], rolling_rank(score, sell, tie, ends)[0][:265])


def test_exclude_unavailable_scores_and_current_settlement():
    from research.backtest.decline_study import prior_ends, rolling_rank

    g = pd.DataFrame(dict(clock=np.arange(100), maturity=np.arange(100) + 1))
    ends = prior_ends(g)
    assert list(ends[:4]) == [0, 0, 1, 2]
    x = np.arange(100, dtype=float) / 100
    x[[10, 78]] = np.nan
    pred, ready, _, _ = rolling_rank(x, np.ones(100), np.zeros(100), ends)
    assert not ready[61] and ready[62] and not ready[78] and pred[78] == 1


def test_single_policy_and_guard():
    from research.backtest.decline_study import guard

    inc = np.array([0] * 8 + [1] * 8)
    raw = 1 - inc
    visibility = np.tile([0, 1], 8)
    frame = pd.DataFrame(dict(panel="history", ticker="X", h=1, shown=visibility, sell=inc))
    new, forced = guard(frame, raw)
    assert list(new[:8]) == [1, 1, 1, 1, 0, 0, 0, 0]
    assert np.array_equal(new != raw, forced)
    for mask in [visibility == 0, visibility == 1]:
        assert np.max(abs(np.cumsum((new - inc)[mask]))) <= 2
    np.testing.assert_array_equal(guard(frame.iloc[:11], raw[:11])[0], new[:11])


def test_magnitude_and_signed_context():
    from research.backtest.decline_study import MODELS, add_shocks

    f = pd.DataFrame(
        dict(
            x=[2.0, -2.0, 1.0],
            flat5=[True, True, False],
            p=[0.1, 0.2, 0.3],
            T0=[0.5, 0.2, 0.3],
            stale=[-0.5, 0.6, 1.0],
        )
    )
    add_shocks(f)
    assert set(MODELS["V"]) - set(MODELS["C"]) == {"size_x", "size_context"}
    assert set(MODELS["S"]) - set(MODELS["V"]) == {"x", "x_context"}
    assert set(MODELS["M"]) - set(MODELS["R"]) == {"J"}
    assert f.size_context.tolist() == [2, 2, 0]
    assert f.x_context.tolist() == [2, -2, 0]
    assert f.J.tolist() == [0.4, 0, 0]
    assert f.stale_context.tolist() == [-0.5, 0.6, 0]


def test_folds_and_midnight():
    from research.backtest.decline_study import training

    f = pd.DataFrame(
        dict(
            panel=["earlier"] * 3 + ["history"] * 2,
            year=[2016, 2020, 2020, 2021, 2023],
            maturity=pd.to_datetime(
                ["2016-12-05", "2020-12-31", "2021-01-01", "2021-09-10", "2023-02-01"], utc=True
            ),
        )
    )
    assert training(f, "history", 2021).index.tolist() == [0, 1]
    assert training(f, "history", 2022).index.tolist() == [0, 1]
    assert training(f, "history", 2023).index.tolist() == [3]
    assert training(f, "stress", 2026).index.tolist() == [3, 4]
    assert training(f, "earlier", 2017).index.tolist() == [0]
    with pytest.raises(ValueError):
        training(f, "anchors", 2026)


def test_weighted_fit_only_uses_training_information():
    from research.backtest.decline_study import fit

    tr = pd.DataFrame(
        dict(ticker=["A", "A", "B"], h=5, y=[0, 0, 1], a=[-1.0, -1.0, 1.0], b=[1.0] * 3)
    )
    test = tr.copy()
    p, stats = fit(tr, test, ["a", "b"])
    assert p[0] < 0.5 < p[-1] and np.isclose(p[0], 1 - p[-1])
    assert stats["scale"] == [1.0, 1.0] and stats["mean"] == [0.0, 1.0]
    test.loc[2, ["y", "a"]] = [0, 100.0]
    p2, s2 = fit(tr, test, ["a", "b"])
    assert p[0] == p2[0] and s2 == stats
    assert fit(tr.iloc[:2], test, ["a", "b"])[0] is None


def toy_panel():
    rng = np.random.default_rng(42)
    n = 380
    days = pd.date_range("2016-08-01", periods=n, tz="UTC")
    f = pd.DataFrame(
        dict(
            panel="earlier",
            ticker="BTC-USD",
            family="crypto",
            date=days.strftime("%Y-%m-%d"),
            year=days.year,
            snapshot=days.strftime("%Y%m%d"),
            h=1,
            clock=days,
            maturity=days + pd.Timedelta(days=1),
            y=rng.integers(0, 2, n),
            flat5=rng.random(n) > 0.5,
            full=True,
            active=True,
            shown=True,
            sell=rng.integers(0, 2, n),
            tie=rng.random(n),
            root=1.0,
            logh=0.0,
            x=rng.normal(size=n),
            stale=rng.normal(size=n),
        )
    )
    for k in ["L", "z1", "z5", "z20", "dd", "vol_ratio", "neg", "p", "T0", "q", "ratio", "logvol"]:
        f[k] = rng.random(n)
    return f


def test_forecast_invariance_fallback_and_hold():
    from research.backtest.decline_study import policies, predict

    frame = toy_panel()
    frame.loc[300, "active"] = False
    frame.loc[290, "x"] = np.nan
    frame.loc[270, "shown"] = False

    def trial(f):
        log = []
        return policies(predict(f, log))

    a = trial(frame.copy())
    assert a.loc[300, "rank_S"] == -1
    assert a.loc[290, "rank_S"] == frame.sell[290]
    assert a.loc[290, "rank_V"] == frame.sell[290]
    assert a.loc[290, "reason"] == "missing_pair"
    assert a.loc[270, "ready_S"] and a.loc[270, "rank_S"] in [0, 1]
    assert a.loc[270, "rank_S"] == int(a.loc[270, "S"] < a.loc[270, "cut_S"])
    assert a.loc[300, "guard_S"] == -1
    frame.loc[310:, ["x", "L", "p", "T0", "z5"]] = 0.999
    frame.loc[310:, ["y", "sell"]] = 1 - frame.loc[310:, ["y", "sell"]]
    b = trial(frame)
    pd.testing.assert_frame_equal(a.loc[:309], b.loc[:309])


def test_price_controls_use_the_same_first_out_of_fold_year_as_preflight():
    from research.backtest.decline_study import policies, predict

    f = toy_panel()
    out = policies(predict(f, []))
    # No control may seed its percentiles from the 2016 fitting year.
    start = out.index[out.year == 2017][0]
    for key in ["p", "q", "L", "S", "V", "M0"]:
        assert not out.loc[start + 60, "ready_" + key]
        assert out.loc[start + 61, "ready_" + key]
    assert out.loc[start, "blind"] == 0.5


def test_new_ticker_does_not_inherit_other_crypto_cutoffs():
    from research.backtest.decline_study import policies, predict

    f = toy_panel()
    f["panel"] = "history"
    f["year"] = 2021
    eth = f.iloc[:30].copy()
    eth["ticker"] = "ETH-USD"
    eth["year"] = 2026
    eth["panel"] = "stress"
    data = pd.concat([f, eth], ignore_index=True)
    out = policies(predict(data, []))
    first = out[out.ticker == "ETH-USD"]
    assert first["S"].notna().all()
    assert not first.ready_S.any()
    np.testing.assert_array_equal(first.rank_S, first.sell)
