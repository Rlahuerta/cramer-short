# Reliable non-rise probabilities and matched SELL timing — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** — Test whether information about broad market participation improves terminal direction over always up, always non-rise and the incumbent at comparable SELL exposure, with reliable probabilities in both the internal and shown populations.

**Architecture** — A research-only replay first reproduces the failure at `7efc604`, then checks one new probability forecast before applying the existing controllers. Separate scores, actions and adjudication. Only the capped breadth candidate can advance. No live changes, policy relaxations or model substitutions.

**Tech stack** — Python 3.12, pandas, NumPy, SciPy, pytest and the existing exchange calendar and archive tooling. Bun for compatibility and regression checks.

---

20 December 2026 · Reviewed revision · [Investigation and brainstorming](markov-sell-calibration-investigation.md) · [Last benchmark](markov-switch-results.md) · [Earlier decision rules](markov-gold-exposure-plan.md#p32--gate-matrix)

**Start with P0.** Keep the incumbent. A simple probability average improved historical Brier loss but changed **zero of 21,959 shown decisions**. Even with perfect hindsight, moving its probabilities by up to three percentage points could not beat always up on either main schedule under the existing ±2 controller. The next experiment asks whether knowing how many sectors moved together improves the timing of SELLs beyond a model that already sees the size and direction of the move.

### What the independent reviews changed

| Review | Finding checked against the archive or a counterexample | Revision |
|---|---|---|
| Forecasting and decision logic | A duplicated predictor can reduce the ridge penalty. Independently stabilized forecasts can differ even when the added signal is unstable. A later SELL can change solely because a prior action moved the balance. | Isolate the extra information, stabilize its own contribution and distinguish immediate decisions from carried effects. |
| Statistics | The anchor predicts 51.50% on shown SELLs with 39.62% correct. Gains over the incumbent alone could come entirely from the control model. A +0.50 pp scheduled gain can still lose to always up. | Check calibration on selected calls, repeat the concentration tests against the restricted model and size the whole prospective decision. |
| Engineering | Both archives verify, but the old switch validator binds the working path and HEAD. The old family-level join cannot represent a basket that excludes its target. BTC session dates and UTC fit quarters can differ. | Pin portable inputs and immutable stages, join by ticker and session, separate fit and publication clocks and rebuild the features twice. |

**Scope.** This is a new research protocol. The checks above used frozen inputs and synthetic examples. No new breadth data have been acquired or scored. The [literature](markov-sell-calibration-investigation.md#5-brainstorm-and-choice-of-experiment) provides indirect motivation, particularly weak for crypto. All historical panels, including 2026 stress, are development data. Freeze the entire design before acquiring new inputs. Thresholds below are proposed research choices. No model selection, live changes, data purchases or trading.

| Order | Output | Decision |
|---|---|---|
| P0 | Reproduction, independently tested bounds, frozen protocol | Reject corrupted or inconsistent evidence. Do not retry the old forecast with a new threshold. |
| P1 | One panel of synchronized lagged sector moves, fixed controls, supported windows | Stop before fitting if coverage or forced actions preclude the test. |
| P2 | Forecasts, calibration, robustness, score feasibility, diagnostic benchmarks | Only reliable incremental information with feasible predicted scheduling gains qualifies for P3. |
| P3 | One joint historical verdict under the same exposure and safety constraints | Retain incumbent on failure or insufficient evidence. |
| P4 | Separately approved product replay and prospective evaluation | Only fresh evidence can support a claim of consistency. |

Use one candidate F, one restricted size model G and a fixed anchor A. If a valid scientific gate fails, record every evaluable result and finish verification. A supported failure gives `stop`, otherwise missing required support gives `inconclusive`. Use `continue` only after full stage success. Invalid inputs, accounting errors and numerical failures exit nonzero. No fallback variant may advance in place of F.

## P0 — Make the failure reproducible and test feasibility

**Files** — Create `research/backtest/markov_calibration.py` and `research/tests/test_markov_calibration.py`. Reuse [switch study validation](../research/backtest/switch_study.py#L34), [block draws](../research/backtest/direction_study.py#L329) and [score accounting](../research/backtest/switch_decision.py). Leave old protocol files intact.

- [ ] **Start red.** Test ties and a reversed score, a perfectly calibrated constant, unequal cell lengths, no SELLs, all one outcome, ambiguous keys, changed bytes, a quarter crossing midnight UTC, a blocked action and different shown balances. Run `python -m pytest -q research/tests/test_markov_calibration.py` before implementing and again until green. Define unsupported slopes, AUC and precision explicitly. Never silently replace an undefined value with zero.

### P0.1 — Portable historical replay

- [ ] **Verify both full archives read-only.** Set `B` to the extracted `decline-replay.zip` root and `S` to the extracted `switch-evidence.zip` root. Check the exact file inventories, root manifest bytes and every entry before opening the data. Reject duplicate, missing, unexpected or out-of-root paths. Both compact archives are insufficient.

| Artifact | Verified SHA-256 |
|---|---|
| `B/SHA256SUMS`, 267 entries | `c3c2197cbf48c699ab70d08b188e1c1d1a2a6f5ba0a7430ad6e3ad50142cf1fa` |
| `S/SHA256SUMS`, 36 entries | `ab8f22b1398be91431d1e8bd2f23d5444223f90fef99bc8a1d8602997fdd419f` |
| `B/study/predictions.json` | `b3584c35c70e87cc33c1de61a2d11ce13ddfabe80d92f83ace95a7336bd773ef` |
| `S/study/hashes.json` | `98135660bf2c72b3409ba14b8fa9d53a9a5e130f60949e91587d2c8ef383c58e` |
| `S/study/first/hashes.json` | `23a5c026378d43e83aee4187b10d819a1e093bce3bfd4f48642e2f3ea43f38f1` |

- [ ] **Use a new reader for frozen results.** [The legacy switch check](../research/backtest/switch_study.py#L1022) reconstructs the original absolute base and current HEAD. Calling `verified_actions` directly rejects this checkout. Preserve the old validator. Record the original bases and pre-commit revisions `9599e5f` and `94ee841` as provenance. The four decline and twelve switch file digests match `7efc604`. Verify them and the package versions, use `verify_legacy(B)`, verify both switch seals, require a successful original preflight and bind `first/input.json.frozen` to the parent seal. Only `first` is archived. Its nested manifest omits scores and verdict, so root verification matters. Test moved roots, changed bytes, stale manifests and no writes to B or S.
- [ ] **Keep the full training frames.** Load the five `B/study/*-predictions.csv.gz` files with round-trip floats and UTC clocks. Reconstruct the old training pools before applying `evaluation`. Stream the old actions in earlier, history, sector, stress order using each evaluation length, verify `attach_actions` IDs and EOF. Anchors share the stress outcomes and have no extra action chunk. The archive omits intermediate caches.
- [ ] **Reconcile the census.** Join on ordered `panel,ticker,h,date,settle,snapshot` and check unique `panel,ticker,h,date`, labels, strictly increasing ledger clocks, incumbent signs, prefix, masks, support and fallback. Require 125,381/21,959 main and 85,161/16,876 earlier active calls, 240,001 sector internal, 2,178/1,815 stress, 180 supported family-quarters out of 182 and 1,406/980 earlier forced incumbent actions. Keep anchored 2026 results separate. Reconstruct primary predictions from the coefficients and compare all old metrics before adding features. Reject mismatches.
- [ ] **Implement weighted scores.** Use `D=1−y`, `P=1−p`, and per-period inverse scheduled cell sizes. Reconcile Brier by moments and weighted isotonic projection with ties pooled, recomputing projection in each reported slice. Add calibration slope and intercept, AUC with half ties, score spread, within/between covariance, observed frequencies by fixed 0.1 bands, and coverage. Use the evaluation-label fit for reporting only. Pin the [diagnostic tables](markov-sell-calibration-investigation.md) within rounding tolerance.

### P0.2 — Three different upper bounds

- [ ] **Implement the five-state recurrence.** For every ticker × horizon × original visibility stream start at zero. At each active origin consider both actions if eligible and only the incumbent otherwise. Carry balances through inactive rows. Track separate optima for forecast gain over up, true-label gain over up, and the negative count of SELLs with probability ≤.5. Keep each terminal state to evaluate both free endings and exact final counts. Use full-precision probabilities, and weight the ledger optima once. No label or hindsight optimum enters the model or live decision stream.

```python
def best_path(incumbent, allowed, reward, limit=2):
    best = {0: 0.0}
    for old, choices, gain in zip(incumbent, allowed, reward, strict=True):
        nxt = {}
        for bal, value in best.items():
            for sell in choices:
                end = bal + sell - old
                if abs(end) <= limit:
                    nxt[end] = max(nxt.get(end, -float("inf")), value + sell * gain)
        best = nxt
    return best

def test_forced_sell():
    ends = best_path([1, 1, 1], [(0, 1)] * 3, [-1., -1., -1.])
    assert max(ends.values()) == -1 and ends[0] == -3
```

- [ ] **Check independently.** Enumerate all paths on small examples including forced fallback, terminal ties and separate visibility. For actual old final counts, `gain=2r−1` gives maximum mean SELL probabilities **.426946/.475792** and `gain=−1[r≤.5]` requires **18,786/2,319** such SELLs. Perfect additions with retained outcomes give **.476849/.497486**. Match within 1e−6 and reproduce Brier differences +.009504/+.020455. The old model must fail this forecast consistency check. It is a regression case for the new trial.

The first bound optimizes **predicted** hits using future scores. The second optimizes **realized** hits using future labels with any legal actions. Neither tells us whether a small correction can change the decisions that matter. Use a third bound to answer that question.

- [ ] **Replay the anchor first.** On original eligible rows use `A = (P + 1−L)/2` where L is the expanding rise frequency. On unsupported rows set probability P and force the incumbent. Using each [original controller](../research/backtest/switch_study.py#L849), main internal changes total 77 across seven 90-day blocks, shown changes zero. Earlier shown changes total two. Main internal SELLs number 24,055 with mean A 48.9864% and precision 41.1255%. Shown SELLs number 3,917 with mean A 51.5002% and precision 39.6173%. The control must reproduce these failures on the old mask. Recalculate it on new support later.
- [ ] **Check the controller's range of action.** At each eligible row and *each entering balance*, call `decide` at both clipped endpoints of `A ± ρ`. Take the union of the two returned transitions. Monotonicity in the score at fixed balance covers every possible action in that interval. Unsupported rows allow only the incumbent. Update the best cumulative `s(2D−1)` at each end balance and take a free ending. Multiply by ledger weight, sum and divide by active weight. Test all short paths independently, including ties at the cost threshold and boundaries. A static list of allowed actions cannot implement this state-dependent bound.

| Historical ±2 best active gain vs up, pp | ρ = 0 | ρ = .03 | ρ = .04 |
|---|---:|---:|---:|
| Main internal | −3.378562 | −.299283 | +1.068383 |
| Main shown | −3.550112 | −.768857 | +.902753 |
| Earlier internal | −2.798221 | −.555886 | +.543247 |
| Earlier shown | −.828469 | +.625795 | +2.214420 |

These pins use old masks. The oracle can choose inconsistent movements across related calls. A negative maximum proves an obstruction within that envelope. A positive maximum says nothing about learnability. **Never widen probabilities to clear this test.** The radii are diagnostics, never fit parameters.

- [ ] **Write an immutable `freeze.json`** with the P0 result, new source and plan hashes, legacy manifests, versions, calendar, thresholds, training and scoring masks, controls, solver rules, seeds and all downstream gate definitions. Pin successful reproductions to this freeze. Write a decision on a scientific stop. Do not fetch before a successful P0.

## P1 — Test market breadth against the same move without breadth

**Files** — Create `research/backtest/breadth_inputs.py` and `research/tests/test_breadth_inputs.py`. Reuse [archived bar parsing, request receipts and XNYS sessions](../research/backtest/decline_inputs.py#L25). Never change the five earlier signal series.

- [ ] **Start red.** Test early closes, DST, Monday and holiday origins, crypto timestamps, same-day leakage, missing and stale bars, a split, a distribution, a constant series, constituent permutation, exclusion of the target and a future bar mutation. Run `python -m pytest -q research/tests/test_breadth_inputs.py`. A future mutation must leave all earlier features bit-identical.
- [ ] **Acquire one fixed basket** XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY. Use [acquire and parse_bars](../research/backtest/decline_inputs.py#L65) for these nine names in the new run only, 1998-01-01 to 2026-11-26 exclusive. Retain immutable raw bytes, request, identity, USD, exchange, timestamps, events, retrieval time and hashes. Verify both same-session open and close, including sign, against `B/archive/sector-bars.json` on the overlap. It covers 4,277 dates per sector from 1999 through 2015. Use `rtol=1e−6, atol=1e−8` after documented common split factors. Quarantine unexplained vintage or basis differences before scoring. No alternate basket.
- [ ] **Construct the correct join.** The old `normalized` and `prepare` target five other symbols and `attach` uses family and date. Instead, reindex onto expected XNYS sessions. For each panel, join many-to-one on **target ticker and origin session date**. Remove the target sector before any completeness check. Enforce the exact remaining eight or nine names. Verify incoming row order, count and keys. Missing, stale, nonpositive, nonfinite or mixed-basis data disable that feature with a reason. No imputation. Keep distributions flagged and use same-session price returns. Require verified common adjustment of both endpoints on split sessions or mark them unavailable.
- [ ] **Use two different clocks.** Select the last XNYS session strictly before archived `date` with the [four-calendar-day limit](../research/backtest/decline_inputs.py#L33). Require `source_close_utc < clock`, including half days. Use `clock` and `maturity` for training. At BTC session 2021-09-30 the correct source is 2021-09-29 and the fit is Q4 at 2021-10-01 00:00 UTC. Across history, using `date` for fits would misassign 134 active BTC calls including 70 shown. Calendar limits alone leave 243 scheduled sector rows without a source. Treat absence as fallback. Unknown receipt time is retrospective only. A prospective reading must have arrived by the decision clock.
- [ ] **Use a consistent measure of direction.** On each leg compute log(close/open) on the last 61 expected sessions ending at the source. Divide the last return by the population standard deviation of the preceding 60, clipping to ±3. Reject SD ≤1e−12. Do not subtract the trailing mean here, since the intended sign is the observed session direction. Let `m` be the mean scaled return, `a` the mean absolute scaled return and `b` the mean sign, flat counting zero. G sees signed size, average absolute size and aggregate direction. F alone adds participation. This improves the control but cannot rule out every nonlinear price explanation.

```python
import numpy as np

def breadth(legs, expected):
    if set(legs) != set(expected) or len(expected) not in (8, 9):
        return None
    r = np.asarray([legs[k] for k in sorted(expected)], dtype=float)
    if r.shape != (len(expected), 61) or not np.isfinite(r).all():
        return None
    sd = r[:, :-1].std(axis=1)
    if np.any(sd <= 1e-12):
        return None
    u = np.clip(r[:, -1] / sd, -3, 3)
    return u.mean(), np.abs(u).mean(), np.sign(u).mean()

def test_same_size_distinct_participation():
    names = list("ABCDEFGH")
    def derive(last):
        return breadth({k: [-1, 1]*30 + [v] for k, v in zip(names, last)}, names)
    assert derive([1.5]*4 + [-.5]*4) == (.5, 1., 0.)
    assert derive([1.]*6 + [-1.]*2) == (.5, 1., .5)
```

- [ ] **Measure effective coverage.** Count origins, unique source dates, source age, reuse and exclusions by family, year, horizon, visibility and training quarter. Main active BTC has 1,529 distinct origin dates mapped to 1,059 source sessions. 183 sessions serve three dates and 25 serve four. Require ≥95% feature coverage by active weight among originally eligible calls in each represented family and lane in each of main and earlier. Report BTC first-use-only and age ≤48 vs >48 hour results on the intact policy stream. First use is the first active origin per panel × ticker × horizon × source in clock order before lane filtering.
- [ ] **Lock the eligibility masks.** Preserve [original training pools](../research/backtest/switch_study.py#L23), gaps and cutoffs. Original support `E0` comes from the archived quarterly protocol. Use its pinned `check_eligibility` only for that replay. `E1` requires E0, valid complete features at the current origin and a complete-case training set with ≥252 unique origin dates and ≥30 distinct dates per outcome and per incumbent side. `E2` additionally requires the P2 deletion support, computable before any new fitting. Apply E0, E1 and E2 to **evaluation rows only**. Build training folds from all complete internal active rows in the prescribed pool and window, including 2016–17 and 2000–01 warm-up. Never condition training on historical evaluation eligibility. Record all three masks by evaluation row. Never overwrite archived rivals' own readiness or actions.

| Active call | New probabilities and controller | Contribution to evidence |
|---|---|---|
| Outside E1 | P for all arms, force incumbent action and leave balance unchanged | Full results only |
| E1 without E2 | A for all three, run each controller with its own balance | Full results and E1 checks, no breadth credit |
| E2 | A, G, F under the fixed rule below | Common comparisons, including zero incremental corrections |

Inactive calls retain HOLD. Insufficient required coverage is inconclusive. Apply [outcome ceilings](../research/backtest/switch_study.py#L375) on the whole chronology with the new forced rows. Use permissive E1 choices for necessary bounds, never assume that the estimator can achieve them jointly. Preserve entering balances on subwindows. Stop for a proven impossible required margin. Seal raw receipts, feature digests, windows, eligibility, coverage and `preflight.json` against the immutable P0 freeze.

## P2 — Demand probability quality and enough opportunities

**Files** — Create `research/backtest/breadth_study.py` and `research/tests/test_breadth_study.py`. Use the P0 reports and P1 seal. Implement the diagnostic score path and write immutable results before examining any new policy.

- [ ] **Start red.** Cover flat price, expired windows, strict maturity at the UTC cutoff, date mass conservation, row-order invariance, duplicate keys and unknown tickers, no-intercept offsets, zero variance, unsupported refits, a deliberately wrong stable forecast, quarter deletion spanning settlement and simultaneous BTC/ETF clocks. Change a future label and assert all earlier scores are unchanged. Test that changing only the SELL/repeat columns after eligibility cannot alter fitted features. Run `python -m pytest -q research/tests/test_breadth_study.py`.
- [ ] **Preserve the prediction clock.** For each UTC quarter start Q use original family training origins in `[Q−36 months,Q)` with `maturity < Q`. Train on internal active rows only, then score both lanes with one forecast. Save row digests, counts of unique dates, tickers, horizons, eligibility and training scales. No forecast uses a future feature, final period prevalence or validation calibration. Keep the previous incumbent and switch probabilities intact as benchmarks.
- [ ] **Use a fixed probability anchor.** For all training rows and supported evaluation calls set `A=(P + 1−L)/2` directly from archived P and L. Clip only for forming its logit to `[1e−6,1−1e−6]`. No fitted intercept, policy bits, recent frequency q, action interactions, extra Markov contrast or horizon-specific cutoff. P already contains information from the incumbent. This trial can establish incremental predictive value over P. It cannot attribute a gain to Markov transitions.

### P2.1 — Isolate one incremental signal

- [ ] **Fit by family.** Give each origin session date equal training mass, then each present ticker on that date equal mass, then each of that ticker's eligible horizons equal mass. Keep the original evaluation weights. Duplicating one ticker in a mixed family would change its share, so reject unexpected members. Report linked GLD and IAU results together and individually. `z` is the archived volatility-scaled five-step return clipped to ±3. Fit G with `X=[z,m,a,sign(m),z*m,z*a,z*sign(m)]`. A shared shift across horizons within one target and origin is intentional. Report 1–3, 5–10 and 14–30 separately without selecting a horizon.
- [ ] **Isolate information beyond size.** In each full and deletion fit, standardize X by its training-weighted means and SDs, dropping SD ≤1e−10. Project `U=[b,z*b]` onto `[1,X]` by weighted least squares with square-root weights and `rcond=1e−10`. Apply that training map to test data. Append residuals in listed order, projecting the second also on the first retained residual. Drop training residual RMS ≤1e−10 on both train and test. Keep their natural scale so weak residuals are not amplified. No independent ridge coefficient for a duplicate feature. Verify weighted orthogonality and test `b=m`, a constant feature, a duplicated feature, a validation-only residual and a nearly collinear case. Two copies of a ridge coefficient split in half would otherwise halve its squared penalty.
- [ ] **Use two nested offset fits.** Fit G against `logit(A)`, then freeze G's coefficients and fit only the residual columns against that fold's G logits. Denote the two raw logit corrections by `g_j` and `d_j` for refit j. If all G columns drop, skip the optimizer and set `g_j=0`. Still test for a nonconstant residual. Without residual columns set `d_j=0` and skip that optimizer too. Include both zero-dimensional cases in regression tests. Both use the same normalized training weights and .005 ridge penalty. G never sees b in its own fit. The full model's exact comparison is a residual correction over this fixed G, not proof of a causal breadth effect.

```python
import numpy as np
from scipy.special import expit

def offset_loss(beta, X, offset, down, w):
    eta = offset + X @ beta
    p = expit(eta)
    loss = w @ (np.logaddexp(0., eta) - down * eta) + .005 * (beta @ beta)
    grad = X.T @ (w * (p - down)) + .01 * beta
    hess = X.T @ ((w * p * (1-p))[:, None] * X) + .01 * np.eye(len(beta))
    return loss, grad, hess

def stable(shifts):
    x = np.asarray(shifts, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid fit")
    if np.all(x > 1e-6) or np.all(x < -1e-6):
        return float(np.median(x))
    return 0.

def test_increment_disagrees():
    g = np.array([.20, .20, .20])
    f = np.array([.23, .18, .24])
    assert stable(f) > stable(g) and stable(f-g) == 0.
```

- [ ] **Verify solves.** Zero-start `trust-exact` with `gtol=1e−9`, analytic Hessian and independent maximum absolute gradient <1e−8. Require success and finite outputs. Check gradient and Hessian by finite differences and a scalar reference optimum. A failed solve invalidates the run. Never silently accept the default tolerance or an earlier fit.
- [ ] **Perturb training outcomes only.** For the 12 preceding UTC quarters, exclude rows with `clock < end and maturity ≥ start`. Deduplicate identical nonempty omissions by training IDs. Require ≥4 distinct omissions, ≥126 remaining dates and ≥15 dates per outcome for every omission. With the old masks all 180 supported fits have at least six distinct omissions, with minima of 261 dates, 208 rise dates and 206 non-rise dates. Recompute after new coverage. Require E2 on ≥90% of E1 weight per main and earlier lane. Recompute training weights, scaling, projections and both fits for each deletion. P, L and rolling features stay frozen. This measures sensitivity to training labels, not erasure of a whole historical shock.
- [ ] **Stabilize paired increments.** Use the full fit plus all distinct supported deletions. Set `G = expit(logit(A) + stable(g))` and `F = expit(logit(G) + stable(d))` using the pre-sigmoid G logit for numerical stability. Return A or G exactly when its added shift is zero. In particular, if d changes sign, F equals G even when the total correction always has the same sign. The 1e−6 logit deadband is a numerical convention. Test unequal total gates, unstable increments, and exact agreement after dropping redundant columns. Save per-refit shifts and full-only predictions as diagnostic ablations.

### P2.2 — Measure forecast quality and headroom

- [ ] **Report pre-controller scores** for P, expanding `1−L`, A, G, F, full-only fits and the old primary on common E2, E1 and full active masks. Show empirical calibration loss, Brier, slope, AUC, score spread, within/between covariance, fixed 0.1 probability bins and independent dates. Break out incumbent BUY, SELL, repeats, flat5, family, horizon band, quarter and visibility. Compare F directly with expanding frequency. That control already beats A on internal Brier. A win over A alone cannot support a claim against frequency.
- [ ] **Apply these P2 gates** on unrounded values, separately on internal and shown. Use tolerance 1e−12 for strict and inclusive comparisons. Define Brier differences as candidate minus comparator, so negative is better.

| Gate | Required evidence |
|---|---|
| Main, information | F Brier strictly below both A and G on E2. F Brier and empirical miscalibration below P on E1 and on all active calls. F AUC >.50 and logistic slope >0 on E2. |
| Main, failure modes | E1 F minus P Brier ≤.001 separately on incumbent BUY, SELL and flat5. No deterioration >.001 in either leave-2022-out or leave-2024-out vs P. Delete by origin and separately by intersecting settlement interval, keeping original states and weights. |
| Earlier replication | Full F Brier ≤ P + .001, positive E2 calibration slope and lower E2 Brier than G. |
| Forecast opportunity | Main and earlier free-ending maximum of `Σw s(2F−1)` under ±2 strictly positive. Include forced actions at P. Show exact incumbent-count and unrestricted maxima, plus low-score counts. The actual decisions must also pass P3. |

- [ ] **Diagnose lack of movement.** At P2 calculate the ±2 controller bound with radius `abs(F−A)` per E1 row and unchanged forced actions. At P3 verify the realized **capped** F gain is below or equal to that maximum. This envelope applies only to the research controller. The penalty-only arm has a different limit and product vetoes can introduce additional fallback transitions. If necessary use the observed score as an endpoint to avoid rounding discrepancies. A nonpositive maximum rules out beating up at those movement sizes. If the bound clears zero but realized gain fails, investigate direction and timing. Neither maximum substitutes for a feasible replay.

- [ ] **Record the first failure and all other failures.** Never use a passed diagnostic as a substitute primary. Always finish the existing predictive benchmarks and report the two controller results for F as descriptive output if forecasts are valid, even after a P2 stop. Do not advance to product testing. If scores fail but unrestricted ordering looks promising, that is a separate question requiring a separately approved objective.

## P3 — Test directional accuracy and consistency

**Files** — Create `research/backtest/breadth_decision.py`, `research/tests/test_breadth_decision.py` and `docs/markov-breadth-results.md`. Reuse [the scalar controller](../research/backtest/switch_study.py#L849) and [the historical comparison definitions](markov-gold-exposure-plan.md#p31--fix-the-denominators-and-the-exposure-test).

- [ ] **Start red.** Build a small synthetic joint pass. Independently break exposure, retained-side timing, severe recall, a family deletion, a missing denominator, future data isolation and behavior after a P2 stop. Include a +11 raw win with negative weighted gain. Verify `python -m pytest -q research/tests/test_breadth_decision.py` fails before the fixes and passes afterward.
- [ ] **Keep the controller unchanged.** Run each of A, G and F through the old quadratic penalty-only and capped ±2 rules with separate zero-start streams by ticker, horizon and original visibility. Keep the original .05 balance coefficient and tolerance. No resets across years, gaps, disagreement or fallback. Missing forecasts reproduce the incumbent action without changing the balance. Validate every prefix against an independent scalar replay. Diagnostic direct sign, first eligible ±2, positive-gains-only and full-fit-only policies get independent ledgers. No outcome is visible at action time.

### P3.1 — Credit only the decisions the signal changes

- [ ] **Keep the [previous gate matrix and support scopes](markov-gold-exposure-plan.md#p32--gate-matrix)** for the new F pair. F takes the role of primary. Retain the old state, additive, S, primary, guarded ranks, raw ranks, delay and blind controls. Replace old price-interaction attribution with F vs G, retain the S agreement test and report old transition results separately. A and G join mandatory matched rivals. Require the previous pooled side support for A and G, not differences between A and incumbent. Use first-eligible at F's probabilities. No new parameter search.
- [ ] **Check the main hurdle in each population and variant.** Require ≥.005 more correct calls per full scheduled weight vs incumbent, strict active wins vs both constants and all corresponding mandatory rivals, BUY and SELL precision >50%, higher SELL precision than incumbent and no deterioration in active non-rise or scheduled severe recall. Keep the flat5 and exposure tests. At the observed 14.81% shown active weight the scheduled hurdle means about 3.38 active pp vs incumbent. Record minimum necessary precision at the **actual** volume for each comparator.
- [ ] **Separate path gains from local information.** Replay F and G with their own balances. At every origin additionally compute H once using F's score, eligibility and **G's entering balance**, discarding the returned balance. Use `sF−sG = (sH−sG) + (sF−sH)`. Multiplying by `w(2D−1)` separates immediate changes from gains carried over from prior decisions. H is never a feasible strategy rival. If F equals G, H must equal G's action. Test incumbent bits [0,1] with F probabilities [.60,.50] and G [.50,.50]. F and G differ on the second action solely because of the entering balance.
- [ ] **Require actual F vs G improvement** on E2 overall and on E2 incumbent SELLs for both variants on both main populations. For each mask require ≥100 differing actions across ≥10 disjoint 90-day blocks on E2 rows with distinguishable F and G forecasts (absolute difference >1e−12). Keep total path gains on the entire indicated mask. Also require positive immediate H vs G contribution on E2 incumbent SELLs with its own ≥100 changes across ≥10 blocks to claim direct SELL information. Missing support is inconclusive. Record first vs repeated separately. Retain the previous incumbent comparison where S agrees, restricted to supported, ready calls.
- [ ] **Check the controller identity.** On a complete zero-start ledger with N switches and end balance B, `Σ(s−i)(2F−1) > .05 B² + N × 1e−12` for N>0 up to summation error. The per-switch quadratic costs telescope. Predicted surplus vs incumbent follows mechanically. Test the invariant, then judge the actual policy against up and the realized labels.

### P3.2 — Require calibrated SELLs and robustness

- [ ] **Measure selection error.** On each actual F variant's own SELLs, compute weighted `mean(F)−mean(D)`, precision, Brier and forecast surplus vs up. Re-score P, A and G on this identical mask. In each main population require positive `Σ w sF(2F−1)` and absolute mean error ≤.05, separately per variant on the full active SELL set with side support. The five-point tolerance is a predeclared research limit, not a significance threshold. Report paired ranges and the same measures on earlier, E2, added, retained, blocked, repeated, changed, high-score and low-score sets. Use .50 and the fixed bins. No fitted tail thresholds. Keep the existing realized precision and recall gates.
- [ ] **Protect both the overall and incremental claims.** For each variant and main lane keep the original nonnegative family and strictly positive equal-family and deletion gains vs incumbent and always up. In addition require positive F vs G hits on all active earlier calls and lower E2 Brier in the pooled earlier replication. Here and on deletions the all-active hit comparison measures the whole policy, including carried effects outside E2. It cannot establish a direct effect on a single call. On every main deletion below require nonnegative realized F minus G hits on retained active calls and nonpositive F minus G Brier on retained E2 calls. An empty comparable population is unsupported. Report the surviving distinct origins, source sessions, blocks and changes. If no E2 forecast differences or no actual F/G differences survive a deletion, mark the corresponding incremental comparison inconclusive. These are influence checks. Do not copy pooled support minima to every deletion.
- [ ] **Run the same exclusions for all comparisons.** Remove each family, each calendar year, gold in 2023 and each aligned 90-day block individually. Time exclusions use the two original masks separately, by origin and by any closed origin-to-settlement interval intersecting the exclusion. Keep original training, weights and balances. Report BTC and the gold trusts separately. Both variants must beat incumbent and both constants on the earlier pooled replication. Preserve the 2022, 2008 sector, 2002–15 sector and 2026 BTC/ETH accuracy and severe-recall tests with original support rules. Apply exposure margins in main and earlier periods only. Verify prefixes on every complete ledger. Short stress slices keep entering balances and recalculate the named period's weights. Never count the two trusts or the two 2026 views as independent replications.
- [ ] **Report uncertainty and eligibility.** Recompute weighted ratios from shared daily totals, retaining empty days, using 10,000 circular paired draws at 45, 90 and 180 days with seed 1374. Report 95% ranges and undefined draws for direction, precision, coverage, selected-SELL mean errors and Brier differences. Preserve dependence. Never bootstrap exposure paths by concatenating fixed decisions. Point estimates are historical screens. One machine-readable decision lists status, denominator, support, distance and reason for every gate. Only a complete joint pass including P0–P2 may yield `eligible_for_product_replay`.

## Verification and release boundary

**Proposed interfaces.** Implement these within the named modules. Use the existing research environment with the [pinned calendar dependencies](markov-decline-plan.md) in `CALENDAR_DIR` if absent. B and S point to extraction **roots**, unlike the diagnostic bundle's `replay.sh` which reads their `study/` subdirectories. Keep generated data outside the repository. The only acquisition is the explicit P1 fetch.

- [ ] **Run the research regressions first.** Require the indicated new failures before each implementation and a complete pass afterward. Test protocol mutation, missing coverage, incomplete input, a scientific stop, a supported pass, evidence after interruption, deterministic gzip headers and reordered stream rejection. Independent code must rebuild sampled scores, both prefix streams and all gate totals from the stored inputs.
- [ ] **Verify stage boundaries.** P0 writes immutable `freeze.json` with its status. On P0 success, P1 writes a separately sealed `preflight.json` bound to the freeze. At either scientific stop write `decision.json` with evidence and run the independent compatibility checks. A failed implementation never receives a scientific pass. Refuse mismatched hashes at every stage.
- [ ] **Perform two replays.** Before each score trial, `--verify` must independently rebuild features, masks, support and coverage from sealed raw inputs in scratch space and compare with P1. No writes to frozen inputs. Emit the files listed below with deterministic gzip headers, stable row order and no varying output-directory names. Write P2 status in the sealed score outputs. Even on P2 scientific failure, generate descriptive controller comparisons with P3 advancement disabled.

```bash
set -euo pipefail
: "${B:?decline root}" "${S:?switch root}" "${OUT:?evidence parent}"
export PYTHONPATH="$PWD${CALENDAR_DIR:+:$CALENDAR_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import exchange_calendars as cal; assert cal.__version__ == "4.13.4"'
R=$(mktemp -d "$OUT/breadth.XXXXXXXX")
python -m pytest -q research/tests/test_markov_calibration.py \
  research/tests/test_breadth_inputs.py research/tests/test_breadth_study.py \
  research/tests/test_breadth_decision.py
python -m research.backtest.markov_calibration freeze "$B" "$S" "$R"
read_stage_status() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$1"
}
status=$(read_stage_status "$R/freeze.json")
if [ "$status" = continue ]; then
  python -m research.backtest.breadth_inputs "$R" --fetch
  status=$(read_stage_status "$R/preflight.json")
fi
case "$status" in
  continue)
    for trial in first second; do
      python -m research.backtest.breadth_inputs "$R" --verify
      python -m research.backtest.breadth_study score "$R" "$trial"
      python -m research.backtest.breadth_decision "$R" "$trial"
    done
    for f in input.json fits.json probabilities.csv.gz calibration.csv supply.csv \
      actions.csv.gz scores.csv intervals.csv decision.json hashes.json; do
      cmp "$R/first/$f" "$R/second/$f"
    done ;;
  stop|inconclusive) test -s "$R/decision.json" ;;
  *) exit 1 ;;
esac
```

- [ ] **Finish verification regardless of the historical verdict.** Run each command, record nonzero exits, warnings, skips and deferred tests, then run the [exact compatibility assertions and skill comparison](markov-gold-exposure-plan.md#p33--implementation-and-verification-commands) using the same `B` and `R`. The live rerun must reproduce 18 cells and 1,469 paired steps with zero errors and unchanged fields apart from generation time. Compare all 14 long-history skill files byte for byte. Publish negative findings, eligibility shortfalls and full benchmark counts as prominently as gains.

```bash
failed=0
python -m pytest -q research/tests || failed=1
ruff check research/backtest/{markov_calibration,breadth_*}.py \
  research/tests/test_{markov_calibration,breadth_*}.py || failed=1
bun run typecheck || failed=1
bun run depcruise || failed=1
bun run test:all || failed=1
bun run test:coverage || failed=1
live=src/tools/finance/backtest/live-config-benchmark.ts
bun "$live" run corrected "$R/live.json" || failed=1
bun "$live" compare "$B/live.json" "$R/live.json" || failed=1
python - "$B/live.json" "$R/live.json" <<'PYTHON' || failed=1
import json, sys
old, new = (json.load(open(path)) for path in sys.argv[1:])
for run in (old, new):
    run.pop("generatedAt")
    assert len(run["cells"]) == 18
    assert sum(len(c["steps"]) for c in run["cells"]) == 1469
    assert all(c["errors"] == 0 for c in run["cells"])
assert old == new
PYTHON
skill=src/tools/finance/backtest/long-history-skill.ts
mkdir -p "$R/skill"
for ticker in SPY QQQ VOO VTI DIA GLD IAU MSFT NVDA GOOGL AMZN AAPL TSLA BTC-USD; do
  bun "$skill" run "$ticker" "$R/skill" || failed=1
  cmp "$B/skill/$ticker.json" "$R/skill/$ticker.json" || failed=1
done
bun "$skill" report "$R/skill" || failed=1
test "$failed" -eq 0
```

### P4 — Only if the entire historical screen passes

- [ ] **Requalify the actual product separately.** Require new authorization. Carry forward the [prior product and distribution safeguards](markov-gold-exposure-plan.md#p4--conditional-product-and-prospective-protocol). Only capped F may enter product replay. Keep the penalty-only shadow. Preserve incumbent masks, rerun and visibility. Require distribution, expected return, confidence, vetoes and output to support every change. Fall back atomically and update the ledger once with the final action, including after retries or restarts. Replay P0–P3 on the exact product with fallback. Leave the research-only controller envelope as a historical diagnostic. Stop if scheduling or publication cannot meet the contract.
- [ ] **Preserve safety margins.** On common published forecasts allow at most .001 Brier deterioration, 2% relative mean log-price interval-score deterioration, and one pp worse absolute coverage error at each of 90%, 95% and 99%. On incumbent-public rise probabilities ≤.45, allow at most one pp worse absolute mean calibration error including fallback. Require ≥100 settled observations across ≥10 disjoint 90-day blocks in each such safety population. These are additional to the P3 SELL tests.
- [ ] **Size the joint decision before enrollment.** At historical weights the scheduled improvement vs incumbent needed just to tie up is `active mass × (accuracy_up − accuracy_inc)`, or **2.8684 pp internal and 0.5257 pp shown**. An alternative at +0.50 pp clears neither. Simulate alternatives strictly beyond every margin, including F vs G, from the same chronological paths. Recreate overlapping labels, correlated assets, late inputs, missing calls, shocks, rolling fits, masks, both controllers, product fallback and all gates. Preserve the accuracy/precision/exposure identities. Include coherent boundary nulls, not arbitrary independently shifted metrics.
- [ ] **Prespecify inference and stopping.** Use the [prior forward inference contract](markov-gold-exposure-plan.md#p4--conditional-product-and-prospective-protocol) with F and G in their revised roles. Two compound claims, internal and shown, require all registered components and both variants. Use one-sided .05/2 bounds on the inferential components at each of 45, 90 and 180 days. A compound claim requires every component at every length. This does not imply simultaneous coverage for every individual bound. Require lower bounds ≥.005 scheduled vs incumbent, positive vs both constants and mandatory rivals and for incremental gains. Use upper bounds for safety losses, the absolute SELL error limit via both signed bounds, and chronological checks for exposure. Validate joint type-I error and require ≥80% simulated probability of passing the **entire** decision under a defensible alternative. Publish directional-only power separately. If no feasible horizon or credible alternative exists, report detectable effects and do not enroll.
- [ ] **Separate point checks from resampled measures.** Retain P2 AUC, calibration slope, empirical isotonic loss, score headroom, support and the historical influence tests as point vetoes. No inference on these via daily totals. For the required hit, precision, recall, Brier, selected-SELL error and distribution comparisons, draw paired daily totals of the necessary numerators and denominators, recompute ratios and differences and reapply the stated limits. Preserve empty days and masks. Any undefined required draw makes that claim inconclusive. Require both the point vetoes and the inferential checks in joint power simulations.
- [ ] **Use fresh data only.** Before collection, register one fixed calendar end, at least ten 90-day blocks, full settlement lag, participants, horizons, entry and exit, seeded histories and retraining schedules. Record actual arrival times and preserve every decision in an append-only shadow log. Refit only from labels known by each quarter cutoff. [Delayed feedback](https://proceedings.mlr.press/v28/joulani13.html) matters because daily decisions arrive before many earlier labels. No optional stopping, variant substitution, automatic deployment or retrospective threshold changes.
