"""No provider calls in unit tests."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest


def test_strict_clock_and_holiday():
    from research.backtest.decline_inputs import mature, previous_session

    fri, mon, tue, wed = [date(2025, 1, n) for n in (17, 20, 21, 22)]
    assert previous_session([fri, tue, wed], mon) == fri
    assert previous_session([fri, tue, wed], tue) == fri
    assert previous_session([fri, tue, wed], wed) == tue
    assert previous_session([fri, tue], fri) is None
    assert previous_session([fri], wed) is None
    t = pd.Timestamp("2021-01-01", tz="UTC")
    earlier = t - pd.Timedelta("1D")
    assert not mature(t, t, t)
    assert not mature(earlier, t, t)
    assert not mature(earlier, None, t)
    assert mature(earlier, None, t, retrospective=True)
    assert not mature(t, None, t, retrospective=True)
    assert mature(earlier, earlier, t)


def test_xnys_early_close_and_stress_calendar():
    pytest.importorskip("exchange_calendars")
    from research.backtest.decline_inputs import schedule

    s = schedule()
    assert s.loc["2025-07-03"] == pd.Timestamp("2025-07-03T17:00:00Z")
    assert s.loc["2026-03-06"].hour == 21
    assert s.loc["2026-03-09"].hour == 20
    assert pd.Timestamp("2026-11-25") in s.index
    assert pd.Timestamp("2025-07-04") not in s.index


def test_standard_shock():
    from research.backtest.decline_inputs import standard_shock

    assert standard_shock([-1, 1] * 30 + [1]) == 1
    assert standard_shock([-1, 1] * 30 + [-9]) == -3
    for bad in ([1] * 61, [1] * 60, [-1, 1] * 30 + [np.nan]):
        assert standard_shock(bad) is None


def fake_chart():
    t = int(pd.Timestamp("2025-07-03T13:30Z").timestamp())
    return json.dumps(
        {
            "chart": {
                "result": [
                    dict(
                        meta=dict(
                            symbol="TIP",
                            currency="USD",
                            exchangeName="PCX",
                            instrumentType="ETF",
                            exchangeTimezoneName="America/New_York",
                        ),
                        timestamp=[t],
                        indicators={"quote": [dict(open=[100], close=[105])]},
                        events={"dividends": {"event": dict(date=t, amount=1)}},
                    )
                ]
            }
        }
    ).encode()


def test_daily_bar_identity_and_events():
    from research.backtest.decline_inputs import parse_bars

    x = parse_bars(fake_chart(), "TIP")
    row = x.loc[pd.Timestamp("2025-07-03")]
    assert row.distribution and not row.split and row.open == 100 and row.close == 105
    with pytest.raises(ValueError):
        parse_bars(fake_chart(), "IEF")
    with pytest.raises(ValueError):
        parse_bars(fake_chart().replace(b"USD", b"EUR"), "TIP")
    with pytest.raises(ValueError):
        parse_bars(fake_chart().replace(b"PCX", b"CCC"), "TIP")
    with pytest.raises(ValueError):
        parse_bars(fake_chart().replace(b"100]", b"100,101]"), "TIP")


def test_missing_expected_day_disables_both_legs_and_future_invariance():
    from research.backtest.decline_inputs import align_pair

    sessions = pd.bdate_range("2024-01-01", periods=115)
    clock = pd.Series(sessions.tz_localize("UTC") + pd.Timedelta(hours=20), index=sessions)
    r = pd.Series(np.sin(np.arange(115)), index=sessions)
    legs = pd.DataFrame({"UUP": r, "TIP": -r})
    days = sessions[82:107]
    x = align_pair(days, clock, legs)
    assert x.x.notna().all()
    assert x.source.iloc[0] == sessions[81]
    expected = (r.iloc[81] - r.iloc[21:81].mean()) / r.iloc[21:81].std(ddof=0)
    assert x.x.iloc[0] == pytest.approx(expected)
    assert x.stale.iloc[0] == pytest.approx(
        (r.iloc[61] - r.iloc[1:61].mean()) / r.iloc[1:61].std(ddof=0)
    )
    legs.iloc[81, 1] = np.nan
    assert pd.isna(align_pair(days, clock, legs).x.iloc[0])
    legs.iloc[81, 1] = -r.iloc[81]
    legs.iloc[95:] = 99
    pd.testing.assert_frame_equal(x.iloc[:14], align_pair(days, clock, legs).iloc[:14])


def test_raw_receipt_rejects_modified_file(tmp_path):
    from research.backtest.decline_inputs import verify_raw
    from research.backtest.long_history_inputs import digest

    p = tmp_path / "TIP.json"
    p.write_bytes(fake_chart())
    receipt = {"sha256": digest(p)}
    verify_raw(p, receipt)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_raw(p, receipt)


def test_fetch_reuses_frozen_payload(tmp_path, monkeypatch):
    from curl_cffi import requests
    from research.backtest.decline_inputs import acquire

    calls = []

    class Reply:
        content = fake_chart()

        def raise_for_status(self):
            pass

    def get(url, **kwargs):
        calls.append(url)
        return Reply()

    monkeypatch.setattr(requests, "get", get)
    # A cached run must not contact the provider.
    acquire(tmp_path, "TIP")
    acquire(tmp_path, "TIP")
    assert len(calls) == 1 and "events=" in calls[0]
    assert (tmp_path / "TIP.json").read_bytes() == Reply.content


def test_constant_leg_invalidates_pair():
    from research.backtest.decline_inputs import align_pair

    days = pd.bdate_range("2020-01-01", periods=90)
    clock = pd.Series(days.tz_localize("UTC"), index=days)
    legs = pd.DataFrame({"a": 1.0, "b": np.sin(np.arange(len(days)))}, index=days)
    assert align_pair(days[-4:], clock, legs).x.isna().all()
