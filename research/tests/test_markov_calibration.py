from itertools import product

import numpy as np
import pandas as pd
import pytest
from research.backtest import markov_calibration as mc
from research.backtest.switch_study import decide


@pytest.mark.parametrize("bad", ["extra", "bytes", "traversal", "duplicate", "manifest", "symlink"])
def test_exact_inventory_after_move(tmp_path, bad):
    root = tmp_path / "old"
    root.mkdir()
    x = root / "one"
    x.write_text("original")
    line = f"{mc.digest(x)}  one\n"
    manifest = root / "SHA256SUMS"
    manifest.write_text(line)
    pin = mc.digest(manifest)
    root = root.rename(tmp_path / "new")
    mc.inventory(root, pin, 1)
    if bad == "bytes":
        (root / "one").write_text("drift")
    if bad == "extra":
        (root / "unknown").touch()
    if bad == "manifest":
        pin = "0" * 64
    if bad == "symlink":
        moved = (root / "one").rename(tmp_path / "one")
        (root / "one").symlink_to(moved)
    if bad in ("traversal", "duplicate"):
        (tmp_path / "one").write_text("original")
        (root / "SHA256SUMS").write_text(
            line * 2 if bad == "duplicate" else line.replace("  one", "  ../one")
        )
        pin = mc.digest(root / "SHA256SUMS")
    with pytest.raises(ValueError):
        mc.inventory(root, pin, 1)


def test_tied_weighted_corp_and_reversed_rank():
    constant = mc.measures([1, 0, 1], [0.5] * 3, [1, 3, 2])
    assert constant["auc"] == 0.5 and constant["miscal"] == 0 and np.isnan(constant["slope"])
    bad = mc.measures([1, 1, 0, 0], [0.1, 0.2, 0.7, 0.7], [1] * 4)
    assert bad["auc"] == 0 and bad["miscal"] == pytest.approx(bad["bs"] - 0.25)
    assert bad["discr"] == pytest.approx(0)
    assert np.isnan(mc.measures([1, 1], [0.1, 0.3], [1, 1])["auc"])
    assert np.isnan(mc.measures([], [], [])["bs"])
    with pytest.raises(ValueError):
        mc.measures([0], [np.nan], [1])


def test_exhaustive_prefix_and_forced_fallback():
    for inc in product((0, 1), repeat=5):
        allowed = [(0, 1), (inc[1],), (0, 1), (0, 1), (0, 1)]
        reward = np.array([0.8, -1, 0.3, -0.4, 0.7])
        brute = {}
        for choice in product(*allowed):
            path = np.cumsum(np.subtract(choice, inc))
            if abs(path).max() <= 2:
                brute[path[-1]] = max(brute.get(path[-1], -np.inf), reward @ choice)
        assert mc.best_path(inc, allowed, reward) == pytest.approx(brute)
    assert max(mc.best_path([1] * 3, [(0, 1)] * 3, [-1] * 3).values()) == -1


def test_radius_endpoints_and_different_visibility_ledgers():
    inc = [1, 1, 1, 0, 0, 0]
    scores = [0.475, 0.1, 0.7, 0.525, 0.55, 0.44]
    reward = [1, -1, 1, -1, 1, -1]
    ok = [True, True, False, True, True, True]
    for r in [0, 0.03, 0.25]:
        best = -np.inf
        for factors in product((-1, 0, 1), repeat=len(inc)):
            b = hits = 0
            for i, p, v, g, t in zip(inc, scores, ok, reward, factors, strict=True):
                s, b = decide(i, np.clip(p + r * t, 0, 1), b, capped=True) if v else (i, b)
                hits += s * g
            best = max(best, hits)
        assert mc.envelope(inc, scores, reward, ok, [r] * 6) == best
    f = pd.DataFrame(
        dict(
            sell=[1] * 6,
            ticker="a",
            h=1,
            shown=[True, False] * 3,
            clock=range(6),
            active=True,
            eligible=True,
            w=[0.25] * 6,
            y=0,
        )
    )
    assert mc.supply(f, np.zeros(6))["actual"] == pytest.approx(-2 / 6)
    assert mc.supply(f, np.zeros(6))["maximum"] == pytest.approx(-2 / 6)
    f.loc[2, "clock"] = 0
    with pytest.raises(ValueError):
        mc.supply(f, np.zeros(6))


def test_unsealed_and_changed_stage_rejected(tmp_path):
    p = tmp_path / "inputs.csv"
    p.write_text("a")
    mc.write_stage(tmp_path, "freeze", dict(status="continue"), ["inputs.csv"])
    assert mc.stage(tmp_path, "freeze")["status"] == "continue"
    with pytest.raises(ValueError):
        mc.write_stage(tmp_path, "freeze", {}, [])
    p.write_text("b")
    with pytest.raises(ValueError):
        mc.stage(tmp_path, "freeze")
    with pytest.raises(ValueError):
        mc.stage(tmp_path, "missing")


def test_protocol_rejects_late_source_change(tmp_path, monkeypatch):
    x = tmp_path / "x.py"
    x.write_text("before")
    monkeypatch.setattr(mc, "sources", lambda: {"code": mc.digest(x)})
    mc.write_stage(
        tmp_path, "freeze", dict(status="continue", sources=mc.sources(), base="B", switch="S"), []
    )
    x.write_text("after")
    with pytest.raises(ValueError, match="protocol"):
        mc.frozen(tmp_path)


def test_archive_uses_exact_row_keys_and_clock():
    d = pd.DataFrame(
        dict(
            panel=["history"] * 2,
            ticker="BTC",
            h=1,
            date=["a", "b"],
            settle=["b", "c"],
            snapshot=["z", "y"],
        )
    )
    with pytest.raises(ValueError):
        mc.ss.attach_actions(d, d.iloc[::-1])
    q = mc.ss.quarter_start(pd.Series(pd.to_datetime(["2021-10-01"], utc=True)))
    assert q.iat[0] == pd.Timestamp("2021-10-01", tz="UTC")


def test_anchor_is_nonrise_and_forces_incumbent_without_support():
    t = pd.DataFrame(dict(p=[0.6, 0.6], L=[0.8, 0.8], eligible=[True, False]))
    np.testing.assert_allclose(mc.anchor(t), [0.3, 0.4])


def test_original_source_order_can_differ_from_evaluation():
    assert list(mc.ss.decline_study.PANELS) != list(mc.PANEL_PERIODS)
    assert list(mc.reorder_sources([("history", 1), ("earlier", 2)], ["earlier", "history"])) == [
        2,
        1,
    ]
    with pytest.raises(ValueError):
        list(mc.reorder_sources([("history", 1), ("history", 2)], ["history"]))


def test_history_bridge_uses_current_rows_first_like_switch_study():
    frames = {k: pd.DataFrame({"ticker": [k]}) for k in ["history", "earlier", "stress"]}
    assert mc.pool("history", frames, ["ticker"]).ticker.tolist() == ["history", "earlier"]
    assert mc.pool("stress", frames, ["ticker"]).ticker.tolist() == ["stress", "history"]
