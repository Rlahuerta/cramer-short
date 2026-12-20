# Long-history Markov implementation checklist

**Goal** — Determine whether a transition-based correction adds predictive value over a strong historical rate and matched controls. Follow the [reviewed protocol](markov-long-history-plan.md#6-recommended-implementation-order) in order. A failed gate ends the trial. This document contains examples for the proposed implementation. The production code is unchanged.

**Architecture** — Extend the offline Bun/TypeScript replay with dated input provenance and a paired matrix intervention. Compute priors and annual fits separately with Python, pandas, NumPy and SciPy in `cramer-research`. Leave public tool arguments unchanged. Run commands from the repository root. The review bundle includes the original archive contents under `evidence/` and new checks at the top level.

## 1. Lock schedules, data versions and populations

- [ ] Verify revision `25f07c6c75ec54f9c7a379382e24ca25775fc49d` and record the actual runtime revision separately. The frozen original `long-history-evidence.zip` has SHA-256 `e5ec5fbc5f74073e2711a93bd4253b0a2c09bd0c1e4b15b7d635c796d2ad643e`. Set `R` to the extracted **review** bundle's absolute path. Verify the bundle, its archived files and `evidence/inputs.json` fixture hashes. Run the independent review checks as follows. Regenerate the original replays only in a copy using `evidence/README.md`.

```bash
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd "$R" && sha256sum -c SHA256SUMS)
(cd "$R/evidence" && sha256sum -c SHA256SUMS)
python "$R/example_check.py" docs/markov-long-history-implementation.md
python "$R/review.py"
python -m pytest -p no:cacheprovider -q "$R/checks/test_examples.py"
bun test "$R/checks/example.test.ts"
python "$R/counterexample.py"
```

- [ ] In `src/tools/finance/backtest/direction-replay.test.ts` add cases for repeated and missing dates, a leap day, wrong currency, split discontinuity, a missing session, a candle still open, a vendor revision and BTC's W=251/252 switch. Verify that changing a pending **label**, future price or unavailable anchor leaves the snapshot unchanged. A known close through t affects the long hash even if its forward label is pending. A change inside W also changes the short hash. An old close before W changes only the long hash. Assert missing and extra keys are rejected.
- [ ] Keep `scripts/build-backtest-prices-long.ts` default output unchanged. Use `evidence/precision.ts` for a separate source-precision research export. Record original numeric quote, rounded reference, session and availability timestamps, venue, currency, instrument, provider, adjustments and vintage. Require overlap at fixture precision. Reject unexplained changes. Rebuild all three versions described in P0. Record corrections and never use a future adjustment as a contemporaneous observation.
- [ ] Extend the offline loader in `src/tools/finance/backtest/direction-replay.ts` and add separate manifest validation in `research/backtest/long_history.py`. The original `direction_study.py` validator expects a fixed panel list. Preserve it for earlier runs. Key the new schedule by panel, ticker, h, exact origin and settlement dates. Bind source version, cutoff, seed, W, horizon, short snapshot and ordered long-prefix digest independently. Require exact one-to-one pairing and matching inputs inside each version. Pass only W closes to the incumbent. Keep all data outside the repository.
- [ ] Run `bun test src/tools/finance/backtest/direction-replay.test.ts` before and after the change. Match P0 row and visibility counts, hashes, labels, P, decisions and baseline reruns. Include model-only, context-only, withheld, HOLD and active cases. Fail on omissions. Check the five schedules separately, including the two overlapping crypto replays.

## 2. Establish independent dated rates

- [ ] Start `research/tests/test_long_history.py` with this single-origin contract. The caller has verified the trading calendar and vintage. Require an exact session identity, independent of the short fixture's positional index.

```python
import numpy as np
import pytest
from research.backtest.long_history import rates

def test_gain_prefix():
    d = ["2020-02-27","2020-02-29","2021-02-26","2021-02-28","2021-03-01"]
    p = [1., 1.001, 1., 1.002, 1.]
    a = rates(d, p, d[3], np.int64(2))
    assert (a["L"], a["F1"], a["A"]) == (.5, 1., .625)
    assert a == rates(d[:-1], p[:-1], d[3], 2)
    assert a == rates(d, p[:-1]+[200.], d[3], 2)
    assert rates(d, [1.]*5, d[3], 2)["L"] == 0.
    assert rates(d, p, d[1], 2) is None
    assert rates(d, p, d[2], 1)["L"] == .5
    for bad in (0, True, np.bool_(True), 2.5):
        with pytest.raises(ValueError):
            rates(d, p, d[3], bad)
    with pytest.raises(ValueError):
        rates(d, p, "2021-02-27", 1)
    with pytest.raises(ValueError):
        rates([d[0]] + d, [1.] + p, d[3], 1)

def test_equal_loss_cannot_verify_pairing():
    p, y = np.array([.2,.7]), np.array([1.,1.])
    assert np.mean((p-y)**2) == np.mean((p[::-1]-y)**2)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(p, p[::-1])
```

- [ ] Run `python -m pytest -q research/tests/test_long_history.py` and confirm the missing estimator. Add this reference to `research/backtest/long_history.py`. Use canonical ISO session dates. An empty window returns an unavailable result.

```python
from datetime import date
from numbers import Integral
import numpy as np
import pandas as pd

def rates(dates, closes, origin, h):
    if (isinstance(h, (bool, np.bool_)) or not isinstance(h, Integral)
            or h < 1 or len(dates) != len(closes)):
        raise ValueError("Invalid dates or horizon")
    h = int(h)
    keys = list(dates)
    if any(date.fromisoformat(k).isoformat() != k for k in keys):
        raise ValueError("Noncanonical date")
    t = keys.index(origin)
    d = pd.DatetimeIndex(keys)
    v = np.asarray(closes[:t+1], dtype=float)
    if not d.is_unique or not d.is_monotonic_increasing or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Bad price history")
    if t < h:
        return None
    y = v[h:] > v[:-h]
    result = {"L": float(y.mean())}
    for years in (1, 3, 5, 10):
        first = d[:t+1].searchsorted(d[t] - pd.DateOffset(years=years))
        if first >= len(y):
            return None
        result[f"F{years}"] = float(y[first:].mean())
    base = result["F1"] + result["F3"] + result["F5"]
    return dict(result, A=(base+result["L"])/4, A10=(base+result["F10"])/4)
```

- [ ] Optimize with cumulative gains, `stop=t-h+1`, inclusive anniversary and `(prefix[stop]-prefix[first])/(stop-first)`. Compare every keyed L, F1, F3, F5, F10, A and A10 to the independent queues in `review.py`. Include real ties, sub-cent gains, a truncated prefix, insufficient history and first/last eligible targets. Never treat a missing price as a non-rise.
- [ ] Construct E and B from the explicit P1 starts, with B using only settlements strictly before its freeze. Compute the short controls on the original W. Reproduce the [common-date table](markov-long-history-plan.md#what-survives-a-common-date-comparison) and the original panel Briers. Test a reset at a forecast-year or BTC rerun boundary as an error.
- [ ] In `research/tests/test_long_history.py` make unequal publication rates a regression. The 2021–25 public P/A pair must round to .247379/.243607. Reweighting after filtering gives .247725/.244007 and must fail. Feed full-calendar weighted numerator and denominator columns to `direction_study.block_draws`. Avoid calling `contrasts` on an already filtered frame. Include empty days, a zero-denominator draw, no sector publications and overlapping 2026 keys across panels. Keep development cutoffs, subset masks and fallback counts in the result ledger.

## 3. Remove learned row dependence in one replay

- [ ] In `src/tools/finance/markov-distribution/transition.test.ts` import `marginalMatrix` from `./transition.js`. Start with a nonidentity matrix, a fractional weight, one absent origin state and no support. Run `bun test src/tools/finance/markov-distribution/transition.test.ts` to confirm the missing helper.

```ts
it('preserves the weighted next-state marginal without sharing rows', () => {
  const t = [[.7,.1,.2],[.1,.4,.5],[.4,.4,.2]];
  const rows = marginalMatrix(t, [1,.5,0]);
  for (const row of rows) {
    [.5,.2,.3].forEach((v,j) => expect(row[j]).toBeCloseTo(v,12));
    expect(row.reduce((a,b) => a+b, 0)).toBeCloseTo(1,12);
  }
  rows[0][0] = 0;
  expect(rows[1][0]).toBeCloseTo(.5,12);
  expect(t[0][0]).toBe(.7);
  expect(marginalMatrix(t,[0,0,0])).toEqual(t);
});
```

- [ ] Add the pure helper to `src/tools/finance/markov-distribution/transition.ts`. Supply validated origin masses in `REGIME_STATES` order, never transition destinations or smoothed row totals.

```ts
export function marginalMatrix(matrix: TransitionMatrix, mass: readonly number[]): TransitionMatrix {
  const total = mass.reduce((a,b) => a+b, 0);
  if (!total) return matrix.map(row => [...row]);
  const marginal = REGIME_STATES.map((_,j) =>
    matrix.reduce((sum,row,i) => sum + mass[i]*row[j], 0) / total);
  return matrix.map(() => [...marginal]);
}
```

- [ ] Add an internal replay-only flag in `src/tools/finance/markov-distribution.ts` with the same propagation through splits and reruns as `nonBtcBreak`. Extend `direction-replay.ts` with a separate marginal arm. Preserve all prior arms and the public schema. Instrument the actual selector. Ordinary learned rows use all origins except the last state with unit mass. Conditional rows use the environment at the origin and decay by position in that environment's ordered pairs. Sparse conditional fallback uses the actual pooled fit and its decay. Keep default matrices on short or break paths unchanged. Do not modify the separate entropy estimate.
- [ ] Test terminal-state exclusion, unsupported states, sparse conditional fallback, validation-only and full-window breaks, neutral sentiment, branch changes, BTC 1/2/3-step reruns and flag-off equality. Assert equal marginal rows after adjustments on each affected fit. Trace input hashes and random streams separately from induced variance, validation and eligibility differences. Save the internal T0 and P for each original opportunity. Assert identical P and T0 BTC rerun triggers. Mark an origin affected only if a learned matrix feeding the final distribution changes by more than 10⁻¹² in some entry. Exclude validation-only and no-op replacements. Derive this flag before scoring, independently of P−T0. Log mass, branch, split and rerun. Keep the gain-pooling intervention separate. Run both Bun tests and check `research/PARITY.md` for affected mirrors.

## 4. Test incremental information and reject leakage

- [ ] Add these tests to `research/tests/test_long_history.py`. Use two completed training years, a solution inside the coefficient bounds and exact train/test dates. Run pytest before adding the estimator.

```python
import pandas as pd
from research.backtest.long_history import fit_year

def sample(year):
    days = pd.date_range(f"{year}-01-01", periods=20)
    return pd.DataFrame(dict(panel="toy", ticker="X", h=1,
        date=days.strftime("%Y-%m-%d"),
        settle=(days+pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        A=.5, F1=.5, L=.5, rms_ratio_full=1., affected=True,
        p=[.7]*10+[.3]*10, T0=.5, y=[1]*6+[0]*4+[1]*4+[0]*6))

def test_pending_outcomes_and_true_signal():
    train = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    test = sample(2021)
    pending = test.iloc[:2].copy()
    pending["date"] = ["2020-12-30", "2020-12-31"]
    pending["h"] = 2
    pending["settle"] = ["2021-01-01","2021-01-02"]
    data = pd.concat([train, pending], ignore_index=True)
    scores, log = fit_year(data, test, 2021)
    assert log["n"] == 40 and log["beta"] == pytest.approx(.5/1.001)
    assert log["clips"] == [0,0,0]
    np.testing.assert_allclose(log["projection"], 0., atol=1e-12)
    assert np.mean((scores["C1"]-test.y)**2) < .25
    for i in [40,41]:
        changed = data.copy()
        changed.loc[i, "y"] = 1 - changed.loc[i, "y"]
        other, diag = fit_year(changed, test, 2021)
        assert diag == log
        np.testing.assert_array_equal(other["C1"], scores["C1"])
    with pytest.raises(ValueError):
        fit_year(sample(2020), test, 2021)

@pytest.mark.parametrize("case", ["inverted", "equal", "duplicate", "validation"])
def test_no_increment(case):
    train = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    test = sample(2021)
    for d in (train, test):
        if case == "inverted":
            d["T0"], d["p"] = 1-d.p, .5
        elif case == "equal":
            d["T0"] = d.p
        elif case == "duplicate":
            d["F1"] = d.p
        else:
            d["affected"] = False
    s, diag = fit_year(train, test, 2021)
    assert diag["beta"] == 0.
    np.testing.assert_array_equal(s["C1"], s["C0star"])

def test_asymmetric_fallback_cannot_earn_credit():
    p = np.array([.5, .5])
    y = np.array([1., 0.])
    restricted, candidate = np.array([.2,.5]), np.array([.1,.5])
    ok0, ok1 = np.array([True,True]), np.array([False,True])
    loss = lambda q: np.mean((q-y)**2)
    assert loss(np.where(ok1,candidate,p)) < loss(np.where(ok0,restricted,p))
    common = ok0 & ok1
    assert loss(np.where(common,candidate,p)) == loss(np.where(common,restricted,p))
    assert loss(candidate) > loss(restricted)

def test_validation_only_row_excluded_from_increment():
    tr = pd.concat([sample(2019), sample(2020)], ignore_index=True)
    te = sample(2021)
    te.loc[0,"affected"] = False
    s, diag = fit_year(tr, te, 2021)
    assert diag["beta"] > 0 and s["C1"][0] == s["C0star"][0]
    assert s["C1"][1] != s["C0star"][1]
```

- [ ] Add the following reference fit to `research/backtest/long_history.py`. Use validated finite frames with ISO dates, paired features and a preselected training panel. The `year` argument is the cutoff year, including 2021 for the frozen 2022 forecast and 2026 for the 2026 stress. The RMS feature is the recent/full ratio specified in P2. The original study's 60-return ratio is different.

```python
from hashlib import sha256
from scipy.optimize import lsq_linear

def fit_year(past, test, year):
    cutoff = f"{year}-01-01"
    tr = past.loc[past.settle < cutoff]
    if tr.date.str[:4].nunique() < 2 or (test.date < cutoff).any():
        raise ValueError("Invalid training or scoring dates")
    keys = ["panel","ticker","h","date","settle"]
    if tr.duplicated(keys).any() or (tr.date >= tr.settle).any():
        raise ValueError("Invalid training keys")
    w = 1 / tr.groupby(["ticker","h"]).ticker.transform("size").to_numpy()
    w /= w.sum()
    s = np.sqrt(w)
    def design(d):
        return np.column_stack([d.F1-d.L, np.log(d.rms_ratio_full), d.T0-d.A])
    x, xt = design(tr), design(test)
    y = (tr.y-tr.A).to_numpy()
    def ridge(penalty):
        m = len(penalty)
        xx = np.vstack([s[:,None]*x[:,:m], np.diag(np.sqrt(penalty))])
        fit = lsq_linear(xx, np.r_[s*y, np.zeros(m)], bounds=(-1.,1.))
        if not fit.success:
            raise ValueError("Calibration did not converge")
        return fit.x
    b = ridge([.001,.001])
    u2 = w @ (x[:,2]**2)
    c = ridge([.001,.001,.001*u2]) if u2 > 0 else np.r_[b,0.]
    def basis(d, features):
        return np.column_stack([np.ones(len(d)), d.A-.5, features])
    a = tr.affected.to_numpy(bool)
    g = basis(tr, x)
    d = (tr.p-tr.T0).to_numpy()
    gamma, rank = np.zeros(g.shape[1]), 0
    if a.any():
        gamma, _, rank, _ = np.linalg.lstsq(
            s[a,None]*g[a], s[a]*d[a], rcond=1e-12)
    z = a*(d-g@gamma)
    z2 = w @ (z*z)
    beta = 0.
    if a.any() and np.sqrt(z2/w[a].sum()) > 1e-12:
        beta = float(np.clip((w*z) @ (y-x@c) / (1.001*z2), 0., 1.))
    zt = test.affected.to_numpy(bool)*((test.p-test.T0).to_numpy()-basis(test,xt)@gamma)
    simple = test.A.to_numpy()+xt[:,:2]@b
    base = test.A.to_numpy()+xt@c
    raw = {"C0":simple, "C0star":base, "C1":base+beta*zt}
    scores = {k:np.clip(v,.001,.999) for k,v in raw.items()}
    diag = dict(n=len(tr), cutoff=cutoff, rank=int(rank), affected=int(a.sum()),
        keys=sha256(tr[keys].to_csv(index=False).encode()).hexdigest(),
        labels=sha256(tr[keys+["y"]].to_csv(index=False).encode()).hexdigest(),
        b=b.tolist(), c=c.tolist(), projection=gamma.tolist(), beta=beta,
        clips=[int((scores[k]!=v).sum()) for k,v in raw.items()])
    return scores, diag
```

- [ ] Re-run pytest. Check exact training keys against the P1 manifest, zero or absent support, orthogonal signal with zero projection, family exclusion, no feasible transfer, failed optimization, clipping and invariance to future price mutations. For the 2021 and 2022 frozen fits require the same 148,841 keys. For 2023/24/25 reproduce C0 on 50,516 / 83,051 / 115,829 training rows. Compare each year to `annual.csv`. In the full-precision version recalculate these checks on the rebuilt manifest. Hash all feature inputs separately.
- [ ] Apply P2 to the full schedules. Compare unguarded C1 with C0* and with all named rivals. Repeat using only pre-transform guards. Retain raw T0. Score fitted arms independently and repeat C1 vs C0* with both using P whenever either is ineligible. Require the common-mask comparison to pass. In a negative control let only C1 revert to P while C0* remains harmful. The matched test must reject the apparent gain. Preserve unavailable statuses. Stop on failure.

## 5. Conditional curve work and prospective verification

- [ ] Only after P2 passes, add tests beside `src/tools/finance/markov-distribution.tool-output.test.ts` and `src/tools/finance/backtest/live-config-benchmark.test.ts`. Keep `btc-live-short-horizon-policy.integration.test.ts` as a compatibility check. Add a dated, last-close case that actually changes q. Test manual spot, missing or open bars, all anchor routes including zero markets, unsupported decision variants, reruns, trajectories, q below floor and fallback-only runs.
- [ ] Implement the [P3 map and finalization](markov-long-history-plan.md#p3-replay-an-eligible-coherent-distribution-only-after-p2-passes) in the shared calibrated path. For p=.6 and q=.4, the three ordinates [.3,.6,.8] at the spot must become [.2,.4,.7]. Test band crossings of p away from the spot. Preserve 0/1 and return the original without inserting a knot for q=p. Require atomic fallback for duplicate strikes, boundary spot, missing quantile crossings, invalid probability, inconsistent action or changed visibility. Compare both `runMarkovTool` and `backtest/walk-forward.ts` outputs, including full versus rerun metadata. Re-score every scheduled opportunity, with both individual and common guards.
- [ ] Add decision tests for ties, one losing rival, a hidden-only gain, stress loss just above .001, insufficient calendar blocks, zero changed forecasts, missing ratios, disagreement across block sizes and one failed safeguard. Record every rejection. Validate the [P4 simulation and registration](markov-long-history-plan.md#p4-register-one-prospective-decision) before any later collection. Predeclare 10–20 blocks, scenario seeds, 2,000 replicates per duration and 5,000 new runs for final confirmation. For k promotions in n trials use the 95th percentile of Beta(k+1,n−k) for the upper limit, or 1 for k=n. Use the 5th percentile of Beta(k,n−k+1) for the lower limit, or 0 for k=0. Keep shadow results out of production and published track records.
- [ ] For an implementation run all checks below with parity and provider prerequisites configured. Report any skips. Re-run the affected price panels, 18-cell live settings comparison and BTC policy floors before considering promotion.

```bash
bun run typecheck
bun run depcruise
REQUIRE_PARITY=1 bun run test:unit --timeout 30000
bun run test:coverage
bun run test:integration
bun run test:e2e
python -m pytest -q research/tests
git diff --check
```
