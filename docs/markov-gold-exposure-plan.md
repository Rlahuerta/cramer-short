# Directional accuracy under matched SELL exposure — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** — Test whether changing selected incumbent BUY and SELL calls improves directional accuracy on both internal and shown opportunities, at comparable SELL rates, outside any one asset family or episode.

**Architecture** — An offline replay reads the frozen schedules, fits one conditional probability model and records two decision streams per model. The ±2 capped primary is the only candidate for a later product replay. Its penalty-only counterpart must also pass the historical screen and remains a research control.

**Tech stack** — Python 3.12, pandas, NumPy, SciPy, pytest and existing research modules. Bun verifies the unchanged production implementation. No new market feed.

---

20 December 2026 · Reviewed revision · [Investigation](markov-gold-exposure-investigation.md) · [Earlier results](markov-decline-results.md) · [Prior protocol](markov-decline-plan.md)

**Next step — start with the P0 archive and feasibility checks.** The earlier S-only proposal set cannot beat always up on the internal repeat under ±2, even with hindsight. The broader action set clears this necessary ceiling check. Its actual accuracy is unknown. All 2016–26 histories below have influenced development. None is a sealed holdout.

## What changed after independent review

| Review | Finding checked against the archive or a counterexample | Revision |
|---|---|---|
| Forecasting and decision logic | The balance cost can reward a switch with negative expected hit gain. Winning against a first-eligible rule can reflect that credit. | Compare the same forecasts with and without credits. Replay with agreement switches disabled. Check probability quality before any controller. |
| Statistics | The 2018–20 gold incumbent sold in only nine 90-day blocks. Applying a ten-block test to every family rate would prevent a pass. Concatenating observed decisions also breaks the running balance. | Separate full-schedule rate checks from statistical support. Certify the exposure bound on the actual schedule. Reserve paired daily resampling for score uncertainty. |
| Execution | The archive omits intermediate caches. UTC timing and the proposed support rule force 1,406 earlier active calls back to incumbent. | Validate the actual archive, split original and eligible ceilings, specify the training clock, and verify benchmark files directly. |

**Scope of the next trial.** Only the listed primary may advance. Freeze the entire design, including P3, before comparing new scores. No tuning the window, penalty, guard width, support, universe or exclusions from the replay. A scientific stop ends advancement. Finish the integrity checks, benchmarks and negative report. No production edits, distribution overrides, track-record changes or new purchases of data.

| Order | Output | Exit condition |
|---|---|---|
| P0 | Verified archive, clock and eligibility ledger, feasibility bounds, frozen protocol | Stop on a proven impossibility or unavailable required historical support. Unknown model-dependent checks wait for P3. |
| P1 | Quarterly out-of-sample probabilities and fit logs | No future labels, unlogged fallback or inconsistent controls. |
| P2 | Penalty-only and capped decisions plus mechanism controls | Reconcile every prefix and every change. |
| P3 | One historical decision, two deterministic replays, compatibility checks | All applicable point, support and safety gates pass in both populations. |
| P4 | Separately approved product replay, sizing and prospective test | Only the exact registered package can qualify on fresh observations. |

### Files to create during implementation

| File | Responsibility |
|---|---|
| `research/backtest/switch_study.py` | Archive preflight, eligibility, bounds, freeze, features, fit, decisions and logs |
| `research/backtest/switch_decision.py` | Metrics, attribution, support, stability, uncertainty and verdict |
| `research/tests/test_switch_study.py` | Synthetic temporal, bound, forecast and controller regressions |
| `research/tests/test_switch_decision.py` | Denominators, support, vetoes, path dependence and verdict regressions |
| `docs/markov-switch-results.md` | Inputs, attempted runs, evidence, limitations and decision |

Keep the earlier plans, archived data and study code unchanged. Use separate reviewable checkpoints for P0, P1, P2 and P3. Store large outputs in a fresh evidence directory.

## P0 — Establish what can be tested

### P0.1 — Bind the archive and both clocks

- [ ] **Start red.** In `test_switch_study.py` add archive fixtures with a changed manifest and rehashed child, a truncated cache-free archive, reordered predictions, duplicated snapshots within a panel key, misaligned settlement prices, changed masks and a repeated anchor date. Require rejection of the corruptions and acceptance of legitimate cross-panel repeats. Run `python -m pytest -q research/tests/test_switch_study.py -k archive`. Confirm a missing validator fails first.
- [ ] **Validate the full `decline-replay.zip` extraction B.** Pin the SHA-256 of `B/SHA256SUMS` to `c3c2197cbf48c699ab70d08b188e1c1d1a2a6f5ba0a7430ad6e3ad50142cf1fa` before trusting its 267 entries. Reject duplicate or escaping paths and verify each referenced file. Pin `B/study/predictions.json` to `b3584c35c70e87cc33c1de61a2d11ce13ddfabe80d92f83ace95a7336bd773ef`. Verify the protocol, preflight, receipts, output hashes, old source files and `B/archive/SHA256SUMS` link. Preserve original study revision `9599e5f` separately from the reviewed checkout `94ee841` and new implementation revision.

```python
from research.backtest import decline_decision, decline_inputs, decline_study
from research.backtest.long_history_inputs import digest

def verify_legacy(B):
    if digest(B / "SHA256SUMS") != "c3c2197cbf48c699ab70d08b188e1c1d1a2a6f5ba0a7430ad6e3ad50142cf1fa":
        raise ValueError("unrecognized full archive")
    if len(decline_study.verify_archive(B)) != 267:
        raise ValueError("incomplete archive")
    study = B / "study"
    if digest(study / "predictions.json") != "b3584c35c70e87cc33c1de61a2d11ce13ddfabe80d92f83ace95a7336bd773ef":
        raise ValueError("wrong predictions")
    protocol = decline_study.check_run(study)
    if protocol["archive"] != digest(B / "archive" / "SHA256SUMS"):
        raise ValueError("wrong upstream study")
    decline_decision.validate_outputs(study)
    decline_inputs.prepare(study, False)
    return decline_study.source_panels(B / "archive")
```

- [ ] **Consume the generator completely.** [Reconstruct the five source panels](../research/backtest/decline_study.py#L132) using `B/archive`. The five intermediate `study/<panel>.csv.gz` files recorded in the old cache manifest are absent. Do not call `read_panel` on that directory. If checking cache hashes, reproduce the [old serialization](../research/backtest/decline_study.py#L336) before sorting, in scratch only. Read `study/<panel>-predictions.csv.gz` at round-trip precision. Verify predictions already follow archived order, sort only reconstructed rows by ticker, horizon and date, and compare the ordered `(panel,ticker,h,date)` keys, snapshots, prefixes, clocks, labels, closes, reruns, masks, P, T0 and feature provenance. Compare parsed numbers numerically. Verify archived training digests and availability flags. Permit documented missing scores and infinite zero/full quota cutoffs. Reject nonfinite required active features or invalid probabilities.
- [ ] **Reconcile 622,151 rows.** Earlier 148,841, history 148,364, sectors 318,474, stress and anchors 3,236 each. The anchor panel has 61 columns. The other four panels have 149. Verify their own keys and outcomes against stress, then keep the anchored output frozen. It contributes no training data, balances or independent evidence. Recover 125,381 internal and 21,959 shown active main calls. Reconcile shown S and incumbent SELLs (4,555 and 3,917), 5,638 blocked changes, +165 raw and −871 guarded hits vs up. Reproduce 2023 gold +430, the April–May upper bound of three and the within-month decomposition.
- [ ] **Separate time definitions.** Use archived session `date`, `year` and `settle` for reporting, evaluation masks, day blocks and interval deletions. Use UTC `clock` to assign each forecast to its fit quarter and strict `maturity < Q` for training at Q. In the main BTC data, 153 rows (134 active) have different session and clock quarters. There are 161 rows (126 active) maturing exactly at quarter start. The 30 June 2018 BTC session uses the 1 July UTC fit. Do not admit December 2017 sessions into the 2018–20 evaluation. Test each boundary and rerun archive tests.

### P0.2 — Determine support before fitting

| Evaluation panel | Scored session years | Permitted training panels within the trailing window | Initial balance |
|---|---|---|---|
| Earlier | 2018–20 | Earlier, including 2016–17 training | Zero at evaluation start |
| History | 2021–25 | Earlier and history | Zero at evaluation start |
| Sector | 2002–15 | Sector, including 2000–01 training | Zero at evaluation start |
| Stress | 2026 | History and strictly mature stress, never anchors | Zero at evaluation start |

- [ ] **Make one eligibility table.** For family and UTC quarter start Q use internal active rows from the permitted panels with `Q − 36 calendar months ≤ clock < Q` and `maturity < Q`. Count distinct session dates overall and separately for each incumbent action and each label. Require ≥252 dates overall, ≥30 dates for BUY, SELL, rise and non-rise each. Count a date once per category regardless of the number of tickers or horizons. No visibility-conditioned training. No borrowing across families.
- [ ] **Separate fallback from warm-up.** Pre-evaluation rows can train models. They never enter a balance or metric. On an unsupported evaluation row every new fitted arm keeps the incumbent, makes no balance change and remains in the denominator. The pre-controller probability fallback is `1 − P`. Exclude such rows from fitted-information claims. Keep old controls unchanged. For the archived S probability control require a finite S and the new eligibility mask. For agreement attribution also require a ready archived rank.

```python
import pandas as pd

def training_window(pool, Q):
    left = Q - pd.DateOffset(months=36)
    train = pool[pool.active & pool.clock.ge(left) & pool.clock.lt(Q) & pool.maturity.lt(Q)]
    counts = [train.loc[train[k].eq(v), "date"].nunique()
              for k in ("sell", "y") for v in (0, 1)]
    return train, train.date.nunique() >= 252 and min(counts) >= 30
```

- [ ] **Regression fixture.** Pass only the permitted family pool into `training_window`. Exactly two family quarters fail. Crypto in 2018 Q1 and Q2 has 477 and 566 active training dates, but only two and five SELL dates. Expect 762 and 644 internal fallbacks, including 497 and 483 shown, ending on 29 June. All 125,381 active main rows qualify. No sector or unanchored stress quarters fail this check. A different result requires diagnosis before proceeding.

### P0.3 — Separate replication from feasibility

- [ ] **Start red.** Test the bound against exhaustive enumeration of all binary sequences through five calls. Include no choice, both boundaries, flat outcomes, multiple years, a forced incumbent and a zero-reward date that can change the next balance. Run `python -m pytest -q research/tests/test_switch_study.py -k ceiling`.

```python
def ceiling(base, down, allowed, reward, K=2):
    # One active evaluation ledger. Each allowed[t] is a set of valid SELL bits.
    best = {0: 0.0}
    for i, d, choices, w in zip(base, down, allowed, reward, strict=True):
        nxt = {}
        for b, value in best.items():
            for a in choices:
                j = b + int(a) - int(i)
                if abs(j) <= K:
                    gain = w * int(a) * (2 * int(d) - 1)
                    nxt[j] = max(nxt.get(j, -float("inf")), value + gain)
        best = nxt
    return max(best.values())

def test_ceiling():
    assert ceiling([0]*3, [1]*3, [{0, 1}]*3, [1]*3) == 2
    assert ceiling([1]*3, [0]*3, [{0, 1}]*3, [1]*3) == -1
    assert ceiling([0]*3, [1]*3, [{0}]*3, [1]*3) == 0
    assert ceiling([0, 1, 0], [1]*3, [{0, 1}]*3, [1, 0, 1], K=1) == 2
```

- [ ] **Verify the two original ceilings before adding P1 restrictions.** For each active ledger use `{i,rank_S}` or `{0,1}`. Next repeat with both signs only on eligible rows, otherwise `{i}`. All figures below are unweighted net correct calls against always up at ±2. Weight each row by its full-schedule cell weight to check the accuracy gaps. Each maximum uses hindsight independently.

| Panel and population | Old S or incumbent | Either sign | Either sign with P1 fallback | Eligible maximum vs up in active pp |
|---|---:|---:|---:|---:|
| 2018–20 internal | −99 | +4,602 | +4,550 | +5.30034 |
| 2018–20 shown | +158 | +1,071 | +1,027 | +6.12698 |
| 2021–25 internal | +482 | +9,330 | +9,330 | +7.34681 |
| 2021–25 shown | +215 | +1,839 | +1,839 | +7.96277 |

- [ ] **Screen necessary conditions.** For fixed score gates run the eligible relaxation with K=2 for capped and K=10 for penalty-only. Allow either sign irrespective of the fitted scores. Use the same mask, weights and denominator as the gate. Set excluded rewards to zero and keep all state transitions. Subtract the rival's net on that same mask. Check strict wins and the scheduled minimum separately. Include full, balanced and leave-out comparisons, fixed support and denominators. Stop the new design only for its own impossible required target. Independent maxima do not prove simultaneous feasibility. Never tune or train on the hindsight decisions. Model-dependent rivals, actual disagreement counts and joint safety wait for P3.
- [ ] **Freeze and verify.** Store `protocol.json`, `eligibility.csv`, `bounds.csv` and `preflight.json`. Record hashes of both manifests, plan, scripts, tests and imported local dependencies. Bind the revision, package versions, ordering, clocks, training windows, masks, constants, controls, support rules, margins, seeds and output schema. Validate the same digests before each scoring and decision run. Use fresh directories, deterministic serialization and a separate run log for paths and timings. Rerun archive, eligibility and ceiling tests. Never overwrite an earlier run.

## P1 — Test the forecasts before applying a decision rule

**Numerical amendment before the replacement freeze.** The first two scoring attempts terminated in the January 2012 sector state fit. They are invalid. No policy comparisons were made from them. For the specific L-BFGS-B `ABNORMAL:` termination only, solve the identical standardized weighted ridge objective again from zero with the analytic Hessian and SciPy `trust-exact`. Require solver success and an independently recomputed maximum absolute gradient below 1e−9. Log the initial failure, solver and residual. An unresolved failure still invalidates the run. The old replay, rows, columns, weights, penalty, signs and gates are unchanged.

- [ ] **Start red.** Use synthetic pools, separate from archive tamper tests. Perturb a label settling exactly at Q and later outcomes. Fit hashes and earlier predictions must stay unchanged. A change to an observed close at Q may legitimately change contemporaneous return features. Test weekends, holidays, a 30-step horizon, a missing class, a zero-variance feature, one missing diagnostic, and a future-only ticker. Run `python -m pytest -q research/tests/test_switch_study.py -k forecast`.

```python
def test_forecast_excludes_equal_maturity():
    Q = pd.Timestamp("2023-01-01", tz="UTC")
    pool = pd.DataFrame(dict(active=[True, True], sell=[0, 1], y=[1, 0],
        date=["2022-12-29", "2022-12-30"],
        clock=[Q - pd.Timedelta(days=2), Q - pd.Timedelta(days=1)],
        maturity=[Q - pd.Timedelta(seconds=1), Q]))
    rows, ready = training_window(pool, Q)
    assert rows.index.tolist() == [0] and not ready
```

- [ ] **Fit once per family per UTC quarter.** Use the [prior ridge logistic implementation](../research/backtest/decline_study.py#L404) and its training-only scaling, unpenalized intercept and 0.005 penalty on squared standardized slopes. It fits non-rise D and returns P(up). Convert to `pD = 1 − returned_probability` exactly once. A one-class window fails support. A solver failure on eligible data invalidates the run. Keep the 36-month window and quarterly updates fixed. These choices reduce discontinuous fit changes and respect [delayed feedback](https://proceedings.mlr.press/v28/joulani13.html). No annual score pooling.
- [ ] **Keep the causal feature boundary.** Use only archived information observable at the origin. `i` is the incumbent SELL bit. `repeat` means SELL now and at the preceding scheduled origin in this panel, ticker and horizon. A HOLD breaks the run. Recompute it before dropping inactive rows. q and L can use the current observed close. Do not feed the model fold membership, future dates, labels, ranks, balance, eventual SELL rate or the candidate's earlier actions. Use identical fitting rows for nested arms.

| Arm | Add to preceding row | Purpose |
|---|---|---|
| State | `logh, q, L, i, repeat, vol_ratio, 1 − T0` | Incumbent action and common forecast |
| Additive | `z1, z5, z20, dd, neg, flat5` | Price history without side-specific slopes |
| **Primary** | `i × z5, i × z20, i × dd` | Conditional differences between incumbent BUY and SELL |
| Transition diagnostic | `J = T0 − P` | Incremental learned transition contrast only |

- [ ] **Audit adaptation.** Give equal total weight to each represented training ticker × horizon as in `weights(train)`. Log counts and effective mass per cell. Stress tests the updating rule. Q1 2026 has BTC training only. At Q2, 237 mature ETH rows across 74 dates receive 5/14 of training mass alongside 7,765 BTC rows. Report Q1 cold start and later adaptation separately. No backfill or alternative 2026 fit selected by outcome.
- [ ] **Separate prediction from policy value.** Log window, last maturity, row IDs and digest, support, coefficients, means, scales, fitted probabilities and fallback reasons in `fits.json` and the per-origin log. Check independent scalar reconstruction. Report primary minus additive Brier loss before decisions on common eligible active calls, overall and by incumbent side. A hit gain alone supports only a policy comparison. No claim for improved probabilities or learned transitions from this screen. T0 and the incumbent retain other information. A missing J affects only the diagnostic. No substitution for a failed primary. Rerun forecast tests.

## P2 — Isolate timing, exposure and balance credits

- [ ] **Start red.** Test positive and negative boundaries, both directions, ties, HOLD, fallback, full-year carry, independent hidden and shown ledgers, a first-eligible loss followed by larger opportunities and the credit example below. Run `python -m pytest -q research/tests/test_switch_study.py -k balance`.
- [ ] **Maintain one action per active evaluation row.** Sort within `(panel,ticker,h,incumbent shown)` by UTC clock. Start each ledger at zero, never reset it in January. Balance b is cumulative candidate SELLs minus incumbent SELLs. An inactive evaluation row has action −1 and no update. A forced incumbent keeps b. Both populations consume the same decisions. Use [the existing guard](../research/backtest/decline_study.py#L231) only on ordered active evaluation rows from one panel at a time, then scatter results back. No pre-evaluation guards enter [sign validation](../research/backtest/decline_decision.py#L29).
- [ ] **Apply the fixed rule.** Switching action changes expected correct signs by `(1 − 2i)(2pD − 1)`. Compare with the change in `0.05 b²`. Increasing imbalance by one from zero costs .05 expected hits and from one costs .15. Moving toward zero earns a credit. The coefficient is a proposed choice, fixed before scoring. With gain at most 1, moving from magnitude 10 to 11 costs 1.05. Thus **penalty-only has an implicit ±10 limit**. Only the direct sign is free of both constraints. This is a test of a simple controller inspired by [online allocation](https://proceedings.mlr.press/v119/balseiro20a.html), with no optimality claim.

```python
def decide(i, p_down, b, *, capped, positive_only=False):
    step = 1 - 2 * int(i)
    after = b + step
    if capped and abs(after) > 2:
        return int(i), b
    gain = step * (2 * p_down - 1)
    cost = .05 * (after**2 - b**2)
    if (positive_only and gain <= 1e-12) or gain - cost <= 1e-12:
        return int(i), b
    return 1 - int(i), after

def test_balance():
    assert decide(0, .56, 0, capped=True) == (1, 1)
    assert decide(0, .56, 1, capped=True) == (0, 1)
    assert decide(0, .70, 1, capped=True) == (1, 2)
    assert decide(0, .95, 2, capped=True) == (0, 2)
    assert decide(1, .56, 2, capped=True) == (0, 1)
    assert decide(1, .56, 2, capped=True, positive_only=True) == (1, 2)
    assert decide(0, 1., 10, capped=False) == (0, 10)
    assert decide(1, 0., -10, capped=False) == (1, -10)
```

### P2 controls and checks

Each arm runs its own balance from the same start. Fix all controls before scoring. Additional diagnostic runs cannot qualify.

| Replay | Definition | What the comparison measures |
|---|---|---|
| Penalty-only and capped | `decide` without and with hard ±2 for state, additive, primary, transition and archived `1 − S` | Required policy comparison and its capped version |
| Direct and first-eligible | On eligible primary rows switch only when expected gain exceeds `1e−12`, then separately guard that stream at ±2 | Pure sign and first-eligible timing |
| Positive-only capped | `decide(..., capped=True, positive_only=True)` | Versus first-eligible measures selectivity within the same proposals. Versus full capped measures effects of accepting nonpositive gains. |
| No change on agreement | Disable primary changes when eligible, ready `rank_S == i`. Recompute both entire paths. | Total effect of opening those opportunities, including downstream changes |
| Same prior balance | Evaluate additive and primary once at each additive pre-action balance for that variant, without feeding the primary answer back | Immediate decision effect versus the full policy path |
| Lag and blind | Delay incumbent by one and two active calls within each ledger, seed missing history with BUY. Keep the archived blind expected hit rule. | Timing and action-only controls |

- [ ] **Verify a credit counterexample.** For `i=(0,0,1)`, `pD=(.70,.70,.56)`, `D=(1,1,0)`, first-eligible and positive-only both sell three times. Full capped sells twice then cancels because −.12 exceeds −.15. The extra hit came from a credit, with no deferred opportunity. Reconcile this on fixtures and report separately the two kinds of changes. When the capped policy diverges from penalty-only, compare each with its own local uncapped proposal at the same pre-action balance. Do not use the other ledger's decisions as its feasible set.
- [ ] **Audit every transition.** Record input, readiness, proposal, forced/accepted/blocked reason, candidate and incumbent signs, gain, cost, credit, b before and after. Reconcile blocked value, accepted changes, SELL counts, false severe alerts and hit changes by switch direction. An earlier imbalance may cause a change on an agreement row. Report the signed subtotal and the no-change replay separately. Rerun balance tests and check both deterministic replays.

## P3 — One historical decision

### P3.1 — Fix the denominators and the exposure test

- [ ] **Start red.** In `test_switch_decision.py` test a single-family win, a single-block win, bad exposure, family support applied to a rate, a lost severe alert, zero denominator and a constructed joint pass. Change one gate at a time where algebra permits. Run `python -m pytest -q research/tests/test_switch_decision.py`.
- [ ] **Keep the [original denominators](../research/backtest/decline_decision.py#L42).** Within a named evaluation window w is the inverse scheduled row count of its ticker × horizon. Let A indicate active and, for shown, visible. Let s and i denote candidate and incumbent SELL bits, and P the incumbent rise probability. Use **all** scheduled rows in the selected window or family, including withheld and HOLD, in the scheduled denominator W. Set `W = Σ w` on this schedule. Keep the original cell weights for influence deletions and recompute W on retained rows.

| Measure | Formula |
|---|---|
| Scheduled improvement | `Σ w A (s − i)(2D − 1) / W` |
| Scheduled SELL-rate difference | `Σ w A (s − i) / W` |
| Active accuracy gain | Scheduled improvement divided by `Σ w A / W` |
| Non-rise recall | `Σ w A s D / Σ w A D` |
| Severe recall | `Σ w A s L5 / Σ w L5` with `L5 = 1[terminal return ≤ −.05]` on the entire schedule |
| Brier difference | Weighted mean `(pD − D)² − (1 − P − D)²` on supported active rows, plus full fallback-inclusive sensitivity |

Also show raw counts, precision for strict declines and for flat-or-lower, false large-loss alerts, publication-conditioned rates and active SELL share. A 0.50 pp minimum **per scheduled row** is about 3.38 active pp on the 14.81% shown main active mass. It is not a half-point active gain.

- [ ] **Certify exposure chronologically.** Over a complete zero-start ledger j with constant cell weight `w_j`, an increase cannot exceed `min(K, eligible incumbent BUYs)`, and a decrease cannot exceed `min(K, eligible incumbent SELLs)`. Sum each bound times `w_j` over the contributing ledgers and divide by W. For two policies, add opposite-direction bounds. Use each policy's actual eligibility. A loose bound is not a failed rate check. Use observed counts and the prefix invariant. For a contiguous subwindow use the actual entering balance or difference of endpoint balances. Never apply the zero-start formula to a filtered sequence.
- [ ] **Pin three regression cases.** Main shown gold capped vs incumbent has maximum absolute drift 0.186794 pp, and the historical guarded S reached it. Recombining 90-day chunks of observed decisions at seed 1374 gave [−0.784, +1.200] pp. Such concatenations violate the controller's feasible paths. For main shown overall the analogous maxima are 0.0338 pp capped and 0.1689 pp penalty-only. At the maximum possible penalty-only active SELL share of 18.23653%, beating raw S's +0.990137 active pp against up needs SELL precision above **52.7147%**. The capped arm faces guarded S. These are arithmetic checks, never fitted thresholds.

```python
def gain_vs_up(sell_share, sell_precision):
    return sell_share * (2 * sell_precision - 1)

def test_scheduled_hurdle():
    assert .0337 * .148090 < .005 < .0338 * .148090
    assert gain_vs_up(.182365306744, .52714) < .009901370791
    assert gain_vs_up(.182365306744, .52715) > .009901370791
```

### P3.2 — Gate matrix

Apply both variants in both populations. Strict improvement means a difference greater than `1e−12`. Inclusive margins allow `1e−12` numerical tolerance. Use the same action stream for all masks. For legacy policies, P means column `p`, and the decisions are `rank_<name>` and `guard_<name>`. Use `D = 1 − y`, where flat counts as non-rise. Do not select any alternative model when a required comparison fails.

| Gate | Mandatory comparisons |
|---|---|
| Both eras, exposure | Exact active, HOLD and shown masks. Each variant within 1 pp of incumbent SELLs per schedule overall and for each represented family. Enforce every ledger bound. In the main period also require the capped variant within 1 pp of each required capped or guarded rival overall and by family. Constants, lag and blind are performance controls only for this last check. |
| Main 2021–25, pooled hits | Each variant must gain ≥0.005 scheduled vs incumbent, beat both constant directions and both delays, and beat corresponding state, additive and S-probability controllers. Penalty-only must beat archived blind expected hits and raw ranks P, q, L, M0, C, V, S, R and M. Capped must beat the guarded versions of those nine ranks and first-eligible at primary probabilities. Preserve historical tie rules, availability and fallback. |
| Main, mechanism | For each variant also beat additive on common eligible rows. Require positive hit contribution vs incumbent on eligible, ready S/incumbent agreement rows. Show agreement-disabled, positive-only, direct sign, shared-state, transition and probability-loss diagnostics separately. A positive subtotal alone does not establish a causal or probability gain. |
| Main, declines and safety | BUY and SELL precision >50%, higher SELL precision than incumbent, higher non-rise recall in `flat5` (close ≥ close five steps ago), no decrease in active non-rise or scheduled severe recall. Primary pre-controller Brier deterioration ≤0.001 vs incumbent overall and in flat5. Report quiet-window results and both switch directions. |
| Main, concentration | Require nonnegative full-era gaps vs incumbent and always up in each represented family. Require strictly positive gaps vs both when averaging family active gaps equally, when removing each family, each calendar year, gold in 2023 and each aligned 90-day block individually. For time exclusions remove by origin and separately by any closed origin-to-settlement interval overlapping the exclusion. Keep state, training and original weights. Do not require a separate win in every short interval. |
| Repeat 2018–20 | Independently beat incumbent and both constants for both variants on pooled hits with the same masks and rate checks. Show remaining comparisons and family results descriptively. |
| Stress | No deterioration vs incumbent in active accuracy or scheduled severe recall in 2022 and 2026 BTC/ETH (internal and shown), 2002–15 sectors and 2008 sectors (internal only). Slice 2022 and 2008 after their full-panel replay, retaining entering balances. Recalculate cell weights and blocks for each named stress period. Report anchors separately. |

**Support is comparison-specific.** Count disjoint 90-calendar-day blocks from the first scheduled session of the relevant period, including the last partial block. `Side support` means ≥100 active calls of each sign and each sign in ≥10 blocks. `Change support` means ≥100 actually differing active decisions on the specified joint eligible mask spanning ≥10 blocks. Never count HOLD, fallback or a non-ready archived rank as an attributed change. Use expected blind hits without rounding. The following scopes supersede any implied cross-product of tests.

| Scope | Required support |
|---|---|
| Exposure, both eras | Full census on every represented scheduled denominator. No side or change minimum. No shown opportunities is structural N/A, never a zero score. |
| Main, each pooled population | Side support for incumbent, both primary runs and each mandatory fitted rival, including first-eligible and archived guarded ranks. No side requirement on constants, delays or blind. Brier and recall require positive supported denominators. |
| Main, attribution | Change support for primary vs additive, capped vs first-eligible and each variant vs incumbent where ready S agrees. Report smaller switch-direction subsets without separate claims. |
| Main, each represented family | Side support for each primary run and incumbent, plus change support vs incumbent. No family gate on rival side counts. Equal-family and removal checks are influence tests on retained calls with positive denominators. |
| Repeat | Side support only for pooled primary variants and incumbent in each population. Family rates are still mandatory. Earlier family performance and rival support are descriptive. |
| Stress | Each required comparison needs ≥100 supported changes, eligibility on ≥50% of active weight and positive denominators. No ten-block minimum for short stress windows. |

Regression cases include earlier gold incumbent SELLs in nine blocks in both populations (2,050 internal and 2,017 shown), earlier shown M0 in six, and main gold ranked L and M0 in eight and nine. None makes an exposure rate undefined. Main gold incumbent SELLs span eleven blocks, but the 25 severe hits come from twelve dates in four blocks. Report that concentration and make no standalone family severe-loss claim.

- [ ] **Quantify dependence.** For score sensitivity use whole daily vectors jointly across arms, horizons, assets and both populations. Preserve empty days. Use [10,000 paired circular draws](../research/backtest/direction_study.py#L329) per 45, 90 and 180 days, seed 1374, fixed weights and recomputed ratios. Report two-sided 95% ranges and undefined draw counts. Historical gates use point estimates. Do not resample ledger validity, exposure or support by stitching together fixed actions. Include offset checks, both funds singly and jointly, family-year results, the within-month decomposition and clearly labeled hindsight exact-count diagnostics. This is a stability screen motivated by [forecast comparisons under instability](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.1177).
- [ ] **Publish one machine-readable decision.** Invalid inputs or failed accounting invalidate the run. A failed supported gate gives `stop`. Otherwise absent required support or an undefined required point measure gives `inconclusive`. Only a complete pass gives `eligible_for_product_replay`. List all gate statuses, reasons, distances, sample sizes, effective dates, masks and comparator IDs. No threshold or variant substitutions. Retain the incumbent in every case.

### P3.3 — Implementation and verification commands

The `switch_*` modules are proposed interfaces. Use the repository root, the existing decline research environment with exchange-calendars 4.13.4, the extracted full archive B and writable evidence parent OUT. `freeze` writes `preflight.json` with `status` equal to `continue`, `stop` or `inconclusive`. The last two also write a final P0 `decision.json`. A valid scientific verdict exits zero and the status controls advancement. Malformed input, code drift or an inconsistent run exits nonzero. `score` and `switch_decision` independently reject an unverified protocol or a preflight other than `continue`.

```bash
set -euo pipefail
: "${B:?extracted decline-replay root}" "${OUT:?evidence parent}"
export PYTHONPATH="$PWD${CALENDAR_DIR:+:$CALENDAR_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d "$OUT/switch.XXXXXXXX")
python -m pytest -q research/tests/test_switch_study.py research/tests/test_switch_decision.py
python -m research.backtest.switch_study freeze "$B" "$R"
status=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$R/preflight.json")
case "$status" in
  continue)
    for trial in first second; do
      python -m research.backtest.switch_study score "$B" "$R" "$trial"
      python -m research.backtest.switch_decision "$R" "$trial"
    done
    for file in fits.json actions.csv.gz scores.csv changes.csv intervals.csv decision.json; do
      cmp "$R/first/$file" "$R/second/$file"
    done ;;
  stop|inconclusive) test -s "$R/decision.json" ;;
  *) exit 1 ;;
esac
```

- [ ] **Verify after any scientific verdict.** Score writes deterministic `fits.json` and `actions.csv.gz` with fixed row order, gzip timestamps and header name, plus file hashes bound to the protocol. Settle and score from the same immutable input and decision stream. Keep outcome columns out of the controller. Decision verifies those hashes and emits the other four tables above. Rebuild sample rows with independent scalar calculations. Record the first and all other failures in the report. An implementation bug requires a regression test and new frozen replay.
- [ ] **Run compatibility checks in the same shell even on scientific stop.** Record failures and finish independent verification. Require exact incumbent output outside the generation timestamp. The [live comparison command](../src/tools/finance/backtest/live-config-benchmark.ts#L196) alone does not enforce equality.

```bash
failed=0
python -m pytest -q research/tests || failed=1
bun run typecheck || failed=1
bun run depcruise || failed=1
bun run test:all || failed=1
bun run test:coverage || failed=1
live=src/tools/finance/backtest/live-config-benchmark.ts
bun "$live" run corrected "$R/live.json" || failed=1
bun "$live" compare "$B/live.json" "$R/live.json" || failed=1
python - "$B/live.json" "$R/live.json" <<'PY' || failed=1
import json, sys
old, new = (json.load(open(path)) for path in sys.argv[1:])
for run in (old, new):
    run.pop("generatedAt")
    assert len(run["cells"]) == 18
    assert sum(len(c["steps"]) for c in run["cells"]) == 1469
    assert all(c["errors"] == 0 for c in run["cells"])
assert old == new
PY
mkdir -p "$R/skill"
skill=src/tools/finance/backtest/long-history-skill.ts
for ticker in SPY QQQ VOO VTI DIA GLD IAU MSFT NVDA GOOGL AMZN AAPL TSLA BTC-USD; do
  bun "$skill" run "$ticker" "$R/skill" || failed=1
  cmp "$B/skill/$ticker.json" "$R/skill/$ticker.json" || failed=1
done
bun "$skill" report "$R/skill" || failed=1
test "$failed" -eq 0
```

- [ ] **Checkpoint the study.** Record actual suite totals, integration deferrals, skips, warnings, byte comparisons, hashes, durations and decision in `docs/markov-switch-results.md`. A compatibility failure prevents advancement. The unchanged product benchmarks are separate from the new research-policy score.

## P4 — Conditional product and prospective protocol

This is a later study requiring separate authorization and registration. It is not part of P0–P3. The cap, model specification, intervention and scheduled availability rules must be fixed before future collection. No automatic release.

- [ ] **Choose the product once.** Only the ±2 primary may enter product replay. Penalty-only stays a required shadow comparison. First compute and preserve the original incumbent to determine eligibility, ledger visibility and rerun state. Permit BUY↔SELL changes on eligible calls only if the new full distribution, expected return, confidence, vetoes and canonical output jointly support the new action. Otherwise fall back atomically and update the ledger with the actual final action. Require exactly one recorded state transition per ordered scheduled key, reproducible after retries, missing calls or restart. If live scheduling cannot supply this ordering, or if publication or HOLD masks change, stop for a new design.
- [ ] **Requalify the exact package.** Replay P0–P3 including actual fallback. Carry forward only the [named distribution safeguards](markov-long-history-plan.md#L250), BTC rerun protections and compatibility checks. The old identical-action requirement, frozen coefficients and S/M selection do not apply. On common published forecasts require Brier deterioration ≤0.001 and relative mean log-price interval-score deterioration ≤2%. At 90/95/99% require worsening of absolute coverage error ≤1 pp per level. For incumbent-public P≤.45, including fallback, require worsening of absolute mean calibration error ≤1 pp. Require ≥100 settled observations across ≥10 disjoint 90-day blocks in each such safety population. A changed production package needs paired baseline and candidate comparisons with the same schedule and no failed origins. Exact identity is only the P3 unchanged-product test.
- [ ] **Register the forward design.** Freeze code, participants, horizons, entry and exit, seeded histories, training window and quarterly updates, expected source and observation clocks, publication, deterministic tie rules, reference and all rival updates, failures, balance initializations, claims, support, effect sizes and missing-data rules. Store original input vintages and first-available timestamps. At Q admit only labels settled and actually available before Q. At prediction use only information then available. Unavailable inputs force recorded fallback. A missing required outcome or unverifiable denominator is inconclusive. Require full settlement. No interim selection.
- [ ] **Size the entire decision.** Simulate chronological correlated daily paths, derive overlapping outcomes and rerun the full fits, controller, product and decision. Include shared bullion shocks, drift changes, reversal, inverted or delayed predictors, recent entrant weight changes, late data, fallback and sparse large losses. Include feasible boundary nulls and combinations. Two algebraically linked gates cannot always fail individually. For example, `active gain vs up = SELL share × (2 × SELL precision − 1)`. Also, `scheduled gain vs incumbent = 2 × change in correct SELL mass − change in SELL rate` with both changes divided by the same scheduled weight. Check attained alternatives against every margin and the closest rival. Pilot actual computational cost including resampling before committing to duration.
- [ ] **Set sample size before enrollment.** Try 10–20 whole 90-day blocks, 2,000 replicates per scenario per duration. Choose the shortest with one-sided exact 95% binomial upper limits ≤5% false promotion for every null and lower limits ≥80% joint power on meaningful alternatives. Count incomplete and unsupported trials as non-passes. Confirm the selected duration once on 5,000 new replicates per scenario. Save seeds, achieved effects and costs. Failed confirmation or infeasible power ends sizing and leaves research status.

### Evaluate once

Apply the main point and support requirements to the future panel in both populations. Keep the historical repeat and stress results as prerequisites. Replace historical time deletions with each complete prospective year and aligned block. No special 2023 deletion. Treat concentration checks as influence vetoes. Use two compound claims, internal and shown. Each requires both variants and every required component. Use one-sided .05/2 paired bounds for each component on joint daily score vectors for all three registered block lengths. Publish two-sided ranges too. Any undefined required score ratio in a draw is inconclusive. Validate the entire inference rule under the chronological simulations before using it.

| Component | Forward criterion |
|---|---|
| Required scheduled hit contrasts | Lower bound >0 against each mandatory rival and ≥0.005 against incumbent. Apply positive lower bounds to required incremental contrasts on their own masks. |
| Side quality and decline recall | Lower bounds >50% for each side precision, >0 for SELL precision and flat5 recall improvements, ≥0 for overall and severe recall differences. Zero margin requires evidence against deterioration. |
| Brier, coverage, calibration and interval safety | Upper bound on each deterioration within its specified margin. |
| SELL exposure and balance | Require each realized scheduled rate difference in [−1, +1] pp. Check every chronological prefix and report the deterministic bounds. Use the fixed-schedule certificate where decisive. Otherwise report observed compliance only and calibrate pathwise failures in simulations. No confidence interval from rearranging observed ledgers and no unconditional future rate guarantee. |

One failure retains the incumbent. No alternative arm, looser matching contract or selected episode can rescue the registered trial.
