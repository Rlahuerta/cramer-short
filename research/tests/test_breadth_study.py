import numpy as np
import pandas as pd
import pytest
from research.backtest import breadth_study as bs
from scipy.optimize import check_grad, minimize_scalar


def fixture(n=120):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        dict(
            ticker="SPY",
            h=1,
            date=pd.date_range("2000-01-01", periods=n),
            p=rng.random(n),
            L=rng.random(n),
            y=rng.integers(2, size=n),
            z5=rng.normal(size=n),
            m=rng.normal(size=n),
            a=rng.random(n),
            b=rng.uniform(-1, 1, n),
        )
    )


def test_same_date_mass_and_duplicates():
    t = fixture(3)
    t.loc[1:, "date"] = t.date.iat[1]
    t.loc[2, "ticker"] = "GLD"
    t = pd.concat([t, t.iloc[[2]].assign(h=2)], ignore_index=True)
    np.testing.assert_allclose(bs.training_weights(t), [0.5, 0.25, 0.125, 0.125])
    np.testing.assert_allclose(bs.training_weights(t.iloc[::-1]), [0.125, 0.125, 0.25, 0.5])
    with pytest.raises(ValueError):
        bs.training_weights(pd.concat([t, t]))
    with pytest.raises(ValueError):
        bs.training_weights(t.assign(ticker="unknown"))


@pytest.mark.parametrize("constant", [True, False])
def test_duplicate_breadth_cannot_buy_lower_ridge_penalty(constant):
    t = fixture()
    if constant:
        t = t.assign(m=0.0, z5=0.0, a=1.0)
    t["b"] = t.m
    test = fixture(25).assign(b=2.0)
    g, d, info = bs.fit(t, test)
    assert np.all(d == 0) and not info["increment"]
    if constant:
        assert np.all(g == 0)
    _, tiny, _ = bs.fit(t.assign(b=t.m + 1e-13 * t.z5), test)
    assert np.all(tiny == 0)


def test_orthogonality_and_no_intervention_leakage():
    t = fixture()
    w = bs.training_weights(t)
    x, u, xt, ut, _ = bs.design(t, t, w)
    np.testing.assert_allclose(
        np.column_stack([np.ones(len(t)), x]).T @ (u * w[:, None]), 0, atol=1e-10
    )
    np.testing.assert_allclose(x, xt)
    np.testing.assert_allclose(u, ut, atol=1e-12)
    g, d, _ = bs.fit(t, t)
    g1, d1, _ = bs.fit(t.assign(sell=1, repeat=1), t.assign(y=1 - t.y, sell=0))
    np.testing.assert_array_equal(g, g1)
    np.testing.assert_array_equal(d, d1)
    assert np.any(d)
    zero, signal, _ = bs.fit(t.assign(z5=0.0, m=0.0, a=1.0), t)
    assert not zero.any() and signal.any()


def test_gradient_hessian_and_reference_solver():
    x = np.arange(-5, 5)[:, None] / 5
    y = (x[:, 0] > 0).astype(float)
    args = (x, np.zeros(10), y, np.ones(10) / 10)
    b = np.array([0.15])

    def loss(z):
        return bs.offset_loss(z, *args)[0]

    def grad(z):
        return bs.offset_loss(z, *args)[1]

    assert check_grad(loss, grad, b) < 1e-6
    np.testing.assert_allclose(
        (grad(b + 1e-5) - grad(b - 1e-5)) / 2e-5, bs.offset_loss(b, *args)[2][:, 0]
    )
    got = bs.solve(*args)
    assert got[0] == pytest.approx(minimize_scalar(lambda v: loss(np.array([v]))).x, abs=1e-6)


def test_failed_solver_invalidates_run(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        bs, "minimize", lambda *a, **k: SimpleNamespace(success=False, x=np.zeros(1))
    )
    with pytest.raises(ValueError):
        bs.solve(np.zeros((3, 1)), np.zeros(3), np.ones(3), np.ones(3) / 3)


def test_stabilize_paired_increment_and_exact_fallback():
    a = np.array([0.5, 0.6, 0.2, 0.3])
    g = np.array([[0.2, 0.0, 0.0, 0.1]] * 3)
    d = np.array([[0.03, 0.01, 0.0, 1e-7], [-0.02, 0.04, 0.0, 1e-7], [0.04, 0.02, 0.0, 1e-7]])
    base, full = bs.combine(a, g, d)
    assert full[0] == base[0] and full[1] > base[1] and full[2] == a[2] and full[3] == base[3]
    assert base[0] > 0.5  # Stable forecasts can still be wrong.
    g[1, 0] = np.nan
    with pytest.raises(ValueError):
        bs.combine(a, g, d)


def test_stopped_probability_screen_has_precedence():
    g = [dict(status="pass"), dict(status="unsupported")]
    assert bs.screen(g) == "inconclusive"
    assert bs.screen(g + [dict(status="fail")]) == "stop"
    assert bs.screen(g[:1]) == "continue"


def test_incremental_brier_and_opportunity_are_independent():
    f = fixture().assign(P=0.5, A=0.5, G=0.5, F=0.5, e1=True, e2=True, w=1.0, sell=0, flat5=True)
    f["F"] = np.where(f.y == 0, 0.6, 0.4)
    f["sell"] = np.arange(len(f)) % 2
    records = bs.probability_gates("earlier", "shown", f, 0.0)
    assert [r["metric"] for r in records if r["status"] == "fail"] == ["headroom"]
    records = bs.probability_gates("earlier", "shown", f.assign(G=f.F), 0.1)
    assert any(r["comparator"] == "G" and r["status"] == "fail" for r in records)
    f["e2"] = False
    assert bs.screen(bs.probability_gates("earlier", "shown", f, 0.1)) == "inconclusive"


def test_missing_features_and_deletion_support_have_distinct_fallback():
    t = fixture(3).assign(
        active=True, eligible=[True, False, True], e1=[True, False, True], e2=False
    )
    got = bs.initial(t)
    assert np.array_equal(got.F, got.G) and np.array_equal(got.F, got.A)
    assert got.F[1] == got.P[1] and got.F[0] != got.P[0]


def test_empty_target_features_never_mistaken_for_scored_frame(tmp_path):
    with pytest.raises(ValueError):
        bs.score(tmp_path, "../missing")
    with pytest.raises(ValueError):
        bs.score(tmp_path, "first")


def test_tiny_trust_region_step_still_certifies_stationarity():
    rng = np.random.default_rng(42)
    for _ in range(120):
        x = rng.normal(size=(500, 7))
        y = rng.integers(2, size=500)
        offset = rng.normal(size=500)
        w = np.ones(500) / 500
        beta = bs.solve(x, offset, y, w)
        assert np.max(abs(bs.offset_loss(beta, x, offset, y, w)[1])) < 1e-8
