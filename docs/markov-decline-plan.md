# Improving Markov direction forecasts on declines · Revised implementation plan

20 December 2026 · Revision 2 after three independent reviews · [Investigation and pilot](markov-decline-investigation.md) · [Earlier criteria](markov-directional-performance-plan.md#p4--freeze-the-release-decision-before-collecting-new-outcomes)

**Decision.** First verify that the comparison can be won. Then test one lagged cross-market predictor against a fair magnitude-only control. Require better accuracy than the incumbent and both constant directions, with comparable SELL exposure and improved capture of non-rises. Test the incremental contribution of learned transition rows separately.

**Scope.** The product still decides when to publish and when to HOLD. Each model produces one offline direction per incumbent active opportunity. Score it internally and after applying the incumbent publication mask. No release, live collection, trade, new public alert or changed probability curve follows from this proposal.

| Order | Output | Stop when |
|---|---|---|
| P0 | Replay identity, rate feasibility and frozen protocol | Controls or denominators cannot be reproduced |
| P1 | Timestamped paired inputs and coverage | Primary input support fails |
| P2 | Out-of-fold scores and decisions | A leakage or alignment check fails |
| P3 | Historical verdict with every rival and fallback | The primary directional test fails or lacks support |
| P4 | Separately approved product replay, sizing and prospective verdict | Any required claim or safeguard fails |

## What the reviews changed

The statistical, engineering and market-signal reviewers independently identified an impossible comparison. I reproduced it using frozen controls at `9599e5f`. **These are checks of the design. No new predictor has been fitted.**

| 2021–25 control | SELLs per 100 scheduled internal opportunities | Conflicting decisions on 21,959 visible calls under separate histories | SELLs per 100 after the matched diagnostic |
|---|---:|---:|---:|
| Incumbent action | 16.170 | 0 | 16.170 |
| Ranked P, original rise probability | 15.295 | 21 | 15.988 |
| Ranked q, short-window gain rate | 17.684 | 411 | 16.171 |
| Ranked L, expanding gain rate | 26.553 | 380 | 16.198 |

These results use 2017 onward for warm-up, up to 252 earlier active scores with settlement strictly before the origin, minimum 60 and tie seed 42. Matching all four raw rates within one percentage point requires their range to be at most two points. The actual range is **11.258 points**. Allowing settlement at the origin still gives 11.202. The prior rule would reject any predictor regardless of its scores. Keep the failed test visible and preserve the incumbent limit. P2 supplies a separate comparison at matched exposure.

| Review | Finding | Revision |
|---|---|---|
| Statistics | A change in sensitivity to shock size could look like sign information. Many forecasts can hide very few changed decisions. | Match the size interactions, count actual disagreements across time and test the paired difference. |
| Engineering | Two cutoff histories gave different directions for the same forecast. A BTC session closes the following UTC day. | One history and one decision per model. Use actual timestamps, validated source inputs and two scoring masks. |
| Market signals | A flat or positive five-session return can include a decline today. BTC often reuses the same US session. | Separate market context from onset. Test a warning that can be defined at the origin and measure signal age and reuse. |

**The publication limit matters.** Only 25 of 126 cells showed actions, comprising nine horizons each for GLD and IAU and seven for BTC. Visible active rows account for 14.809% of scheduled weight. Gaining 0.50 percentage points per scheduled row requires 3.376 points on visible active calls. Even perfect visible classification reaches at most 14.70% of all non-rises and **7.19% of all terminal losses ≥5%**, up from 2.37% and 1.10%. Only 1,229 of 14,675 such losses had a visible active opportunity. Recovering withheld warnings needs a separate publication study.

## Why this experiment comes first

Repeats accounted for 81% of lost hits, yet first SELLs still trailed always up. Replacing learned transition rows reversed one shared call. Adding range, volume and session effects also fell short. Test whether a related market contains predictive information beyond the target's own path. At the observed internal SELL share, 45% precision still loses 1.91 pp to up. At 52% it wins by 0.76 pp if the share stays fixed.

### Research that changed the design

- Return-sign predictability can vary with volatility. A probability may vary without ever crossing the boundary that changes the optimal sign. Compare a signed predictor against its absolute size and score actual decisions. [Christoffersen and Diebold](https://www.nber.org/papers/w10009)
- Volume, liquidity and rebounds offer reasons a large fall might reverse. The evidence covers equity returns or momentum portfolios, so transferring it to a particular instrument and horizon is speculative. Our own bar pilot and the inconsistent repeat penalty argue against shipping a cooldown. [Campbell, Grossman and Wang](https://www.nber.org/papers/w4193) · [Nagel](https://www.nber.org/papers/w17653) · [Daniel and Moskowitz](https://www.nber.org/papers/w20439)
- Intraday patterns can change. A New York Fed follow-up reports that the earlier overnight drift faded. Separate the eras and keep the original predictor definitions after a failure. [Original study](https://www.newyorkfed.org/research/staff_reports/sr917) · [Follow-up](https://libertystreeteconomics.newyorkfed.org/2026/07/the-disappearing-overnight-drift/)
- Gold research motivates testing real-rate exposure. Evidence on crypto and traditional risk exposures changes across samples. Use separate families and score each separately. The papers do not establish next-session predictability for these proxies. [Chicago Fed on gold](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464) · [Liu and Tsyvinski](https://www.nber.org/papers/w24877) · [IMF working paper](https://www.imf.org/en/Publications/WP/Issues/2023/08/04/The-Crypto-Cycle-and-US-Monetary-Policy-534834)
- Buyer-initiated opening option trades have been studied as predictors. Ordinary total put/call volume lacks that identification. Do not spend the first iteration on a substitute of unknown value. [Pan and Poteshman](https://www.nber.org/papers/w10925)
- Compare against simple rules out of sample and account for the entire search. A better score obtained by predicting fewer difficult cases answers a different question. [Welch and Goyal](https://www.nber.org/papers/w10483) · [White on data snooping](https://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152) · [Selective prediction](https://proceedings.mlr.press/v97/geifman19a.html)

### Brainstorming and elimination

The ratings below are judgments of explanatory scope, mechanism, ability to explain several findings together, and simplicity, in that order. S, M and W mean strong, moderate and weak. They evaluate the reasoning behind an experiment, not evidence that a profitable signal exists.

| Hypothesis and inference | Mechanism and inputs | Falsifier and disposition | Ratings |
|---|---|---|---|
| A. Lagged markets add information. Abduction, combining evidence | A lagged signed shock may improve directions when the trailing five-session return is nonnegative. Pair prices with a fixed session clock. | Signed terms fail to improve hits over magnitude alone or fail to improve recall in that context. **First experiment.** | M/M/S/M |
| B. The apparent decline signal mainly detects volatility. Induction, exploratory | Risk rises on both sides after a shock. Compare signed and unsigned predictors, large rises and losses, by horizon. | Signed terms clear the direction tests after controlling for magnitude. **Mandatory control.** | S/S/S/S |
| C. A stale signal persists into rebounds. Analogy with liquidity reversals, exploratory | Previous SELL age and own five-session loss proxy for information already reflected in price. | A repeat penalty disappears across eras or the first SELL still fails. Both problems already appear. **Report strata, no hard cooldown.** | M/M/M/S |
| D. State dependence adds predictive information. Abduction, combinational | A transition contrast may improve decisions after accounting for the shared forecast and outside shock. | Nested model fails to beat its restricted pair on identical opportunities. **One secondary test.** | W/M/M/M |
| E. The useful target is move size. Induction, change of target | Predict a large terminal move or closing drawdown separately with a proper score and a fixed alert budget. | No gain over horizon-specific frequency and volatility controls on shown dates. **Separate future question if direction fails.** | M/S/M/M |

## P0 — Freeze the comparison before acquiring new bars

**Files** — Create `research/backtest/decline_study.py` and `research/tests/test_decline_study.py`. Use the same Bun and Python study stack as [the longer-history work](markov-long-history-results.md#reproduction). Keep all run data outside Git.

- [ ] **Start with arithmetic and feasibility.** Run `python -m pytest -q research/tests/test_decline_study.py -k hurdle` before defining the functions, then require a pass. The swap count is an unweighted lower bound assuming enough missed BUYs. The exposure test checks only the necessary intersection.

```python
from research.backtest.decline_study import hurdle, compatible_rates

def test_hurdle():
    assert hurdle(24130, 9924) == (-4282, 2142)
    assert hurdle(3917, 1553) == (-811, 406)
    assert hurdle(10, 5) == (0, 1)
    assert hurdle(10, 6) == (2, 0)
    assert not compatible_rates([.16170, .15295, .17684, .26553])
    assert compatible_rates([.15, .17])
```

```python
def hurdle(sells, correct):
    if not 0 <= correct <= sells or sells == 0:
        raise ValueError("Invalid SELL support")
    gap = 2 * correct - sells
    return gap, max(0, (-gap) // 2 + 1)

def compatible_rates(rates):
    return max(rates) - min(rates) <= .02 + 1e-12
```

- [ ] **Reconstruct the exact source panel.** Use the extracted full `decline-study.zip` root as `E`. Check its `SHA256SUMS`, including both compressed arms. Read `E/data/current/manifest.json`, select its 41 `source.*` identifiers and verify corresponding input digests. The same manifest references additional fixtures. Use [load_arm and attach_controls](../research/backtest/long_history_study.py#L54) with `audit=True` for `reference` and `marginal`. Recompute [prefix_keys and validate_pair](../research/backtest/long_history_inputs.py#L62). Separately verify equal rerun flags, version, snapshot and settlement, complete horizon schedules, and the strict rise label from paired closes. Reject missing, extra, duplicate or reordered rows, altered prefixes or labels. Do not use the older archive loader or assume the frozen study includes every decision curve.
- [ ] **Construct the row contract.** Preserve panel, version, ticker, h, session, settlement, close timestamps, snapshot, prefix, calibrated rise probabilities P and T0, original internal and emitted actions, publication and rerun flags. Reconstruct absolute t, spot, terminal close and width from the verified arrays. Derive q, log volatility, RMS ratio and full-history flag with [features](../research/backtest/direction_study.py#L36). Preserve BTC decay .98 for h=7,14 only. Use `L` for the expanding mature rate and `flat5` for the binary context. The existing `E` column is [another frequency](../research/backtest/long_history.py#L65).
- [ ] **Check the exit totals.** All panels together have 622,151 rows. Main 2021–25 has 14 tickers × horizons 1, 2, 3, 5, 7, 10, 14, 20, 30, with 148,364 rows, 125,381 internal calls, 24,130 SELLs and 9,924 hits on SELLs. Check 27,296 published, 21,959 shown active, 3,917 SELLs and 1,553 correct. T0, the replay with each learned transition row replaced by its weighted marginal, must disagree in sign once on 124,507 common internal calls and zero times on 21,560 common shown calls. The anchored 2026 run repeats price-only outcomes. Never train on it or count its observations twice.
- [ ] **Freeze one denominator.** Within each declared evaluation period assign `w = 1 / scheduled rows in ticker × h` before filtering. The scheduled denominator is the sum of all w, including HOLD and withheld, for both populations. For a family comparison use its entire schedule. Correct calls, SELL rate and coverage per schedule use that denominator. Active accuracy, side precision and conditional recall are ratios of weighted sums on their specified masks. Full-schedule downside recall counts withheld and HOLD as misses. Report published-only recall separately. Keep the original weights for nested subgroups and bootstrap draws.
- [ ] **Preflight the rank rule.** Reproduce the first table with no external data, use the same code for the P2 models, and show raw and matched rates by family and population. The old simultaneous condition must be reported as infeasible. Log the old separate-history disagreements as a regression fixture only. A discrepancy in ranks, masks or totals stops the run. Freeze the study text, model definitions, folds, fallback, tie and resampling seeds, controls, review history, code revision and hashes in `protocol.json`. Record any later change as a new development trial. These histories cannot become a sealed holdout.

## P1 — Establish the observation clock and test availability

**Files** — Create `research/backtest/decline_inputs.py` and `research/tests/test_decline_inputs.py`. Build XNYS from `1998-01-01` through `2026-12-31` with `exchange-calendars==4.13.4`. The [older calendar](../research/backtest/long_history_inputs.py#L105) stops in 2025. Validate at least 81 expected sessions before the first eligible origin to cover standardization and the lagged diagnostic. Extend the schedule for any later prospective period.

Use exactly one pair per family. For each proxy, compute the log close/open return of the most recent **expected** XNYS session strictly before the target's session date. This discards same-day evidence intentionally, including for BTC. Standardize with the previous 60 XNYS session returns, excluding the signal session, population standard deviation, clip each leg to [−3, 3]. Define X as half of the first standardized leg minus half of the second. Positive means a proposed bearish impulse.

| Target | First leg | Second leg | Interpretation and limitation |
|---|---|---|---|
| GLD, IAU | [UUP](https://www.invesco.com/us/en/financial-products/etfs/invesco-db-us-dollar-index-bullish-fund.html) | [TIP](https://www.ishares.com/us/products/239467/ishares-tips-bond-etf) | Dollar strength and weaker inflation-protected bonds. TIP has duration and fund-specific effects. |
| BTC, ETH stress | UUP | [QQQ](https://www.invesco.com/qqq-etf/en/about.html) | Dollar strength and weaker risk assets. Weekend staleness and unstable correlations may erase the effect. |
| Stocks, indices, sectors | [IEF](https://www.ishares.com/us/products/239456/ief-ishares-7-10-year-treasury-bond-etf) | [HYG](https://www.ishares.com/us/products/239565/hyg-ishares-iboxx-high-yield-corporate-bond-etf) | Treasury strength relative to high yield. Different durations prevent a pure credit-spread interpretation. [Evidence for economic forecasting](https://www.federalreserve.gov/econres/feds/credit-spreads-as-predictors-of-real-time-economic-activity-a-bayesian-model-averaging-approach.htm) motivates this proxy only indirectly. |

This mapping, lag and sign are research assumptions. A lead might be gone by the forecast time. Neither the papers nor the issuer descriptions validate these combinations.

- [ ] **Test the clock first.** Run `python -m pytest -q research/tests/test_decline_inputs.py` before and after the helper. Require Friday for Monday, a holiday weekend and an absent Friday to behave distinctly. Include early close, daylight-saving, UTC crypto weekend and late provider arrival tests. Do not silently search backward through missing expected sessions.

```python
from datetime import date
from research.backtest.decline_inputs import previous_session, mature

def test_previous_session():
    fri, mon, tue, wed = [date(2025, 1, n) for n in (17, 20, 21, 22)]
    sessions = (fri, tue, wed)  # Monday holiday
    assert previous_session(sessions, mon) == fri
    assert previous_session(sessions, tue) == fri
    assert previous_session(sessions, wed) == tue
    assert previous_session(sessions, fri) is None
    assert previous_session((fri,), wed) is None
    from datetime import datetime, timezone, timedelta
    cutoff = datetime(2021, 1, 1, tzinfo=timezone.utc)
    prior = cutoff - timedelta(days=1)
    assert not mature(cutoff, cutoff, cutoff)
    assert not mature(prior, cutoff, cutoff)
    assert not mature(prior, None, cutoff)
    assert mature(prior, None, cutoff, retrospective=True)
```

```python
from bisect import bisect_left

def mature(close, first_known, cutoff, retrospective=False):
    if first_known is None:
        return retrospective and close < cutoff
    return close <= first_known < cutoff

def previous_session(sessions, day):
    i = bisect_left(sessions, day)
    if i == 0 or (day - sessions[i - 1]).days > 4:
        return None
    return sessions[i - 1]
```

- [ ] **Build the two synchronized histories.** Input columns are symbol, session date, open, close, scheduled close UTC, available UTC, retrieved UTC, vintage and hash. Validate sorted unique expected sessions. Use the same price basis for both endpoints and flag splits or distributions. Use the last 61 expected sessions ending at the chosen session. A gap, stale leg, nonpositive price, zero variance or future timestamp disables both legs. Forward evaluation requires availability at or before the forecast timestamp for every input. An unknown historical release time is acceptable for clearly tagged retrospective analysis only. A revised vintage must never overwrite a stored forward decision.
- [ ] **Check the transformation.** Test an all-constant series, a known one-standard-deviation shock, saturation, missing input, NaN and a mutated future row. In the 61-return helper, return `None` for an unusable input.

```python
import numpy as np

def standard_shock(returns):
    x = np.asarray(returns, dtype=float)
    if x.shape != (61,) or not np.isfinite(x).all():
        return None
    sd = x[:-1].std()
    if sd <= 1e-12:
        return None
    return float(np.clip((x[-1] - x[:-1].mean()) / sd, -3, 3))
```

- [ ] **Use the session date for the lag and UTC instants for learning.** Read the verified `closeTimes[t]` and `closeTimes[t+h]`. BTC's December 31 session [ends at the next UTC midnight](../research/backtest/long_history_inputs.py#L193). Nine active BTC labels at exactly 2021-01-01 00:00 UTC must be excluded from a strict January 1 fit. Apply `mature` with timezone-aware instants to fitted labels and past cutoff histories. For historical trials the forecast clock is the target close. Today's own close is allowed in causal price features. A prospective run must record when each bar was available, the actual decision deadline, first usable quotes and any later revisions. Reject missing or late releases for live-equivalent claims.
- [ ] **Make acquisition reproducible.** Separate explicit `--fetch` from offline verification. Download daily open and close with split and distribution events only for the five declared symbols. Archive raw response bytes, sanitized request parameters, exchange, currency, timestamps, adjustment basis and hashes. Use per-date America/New_York conversion. Do not copy the pilot's single GMT offset or its skip-missing behavior. Match events to the session, flag them, and reject ambiguous basis changes. Never fill gaps from another day. Write a second immutable `inputs.json` bound to the protocol hash. Synthetic fixtures and saved files only in tests.
- [ ] **Verify effective support.** In 2021–25, 1,573 BTC origin dates use 1,081 prior US sessions aged 27–103 hours. Reproduce the 103-hour span from the July 3, 2025 early close to the July 7 BTC session close. Report age, distinct signal dates, and a first-use-only sensitivity per ticker × h. Do not treat repeated sessions as independent signals.
- [ ] **Stop on insufficient primary coverage.** Export `coverage.csv` by instrument, family, horizon, year, visibility, missing reason and age. Require ≥95% weighted availability of the paired feature on incumbent active rows by supported family and population in 2018–20 and 2021–25 separately. Report training coverage too. HYG launched on April 4, 2007. [iShares HYG](https://www.ishares.com/us/products/239565/hyg-ishares-iboxx-high-yield-corporate-bond-etf) All earlier sector dates and warm-up gaps keep the incumbent. A stress test dominated by fallback is unevaluable. Do not replace a failed pair or optimize the lag.

## P2 — Compare sign, magnitude and the Markov contribution

**Files** — Extend `research/backtest/decline_study.py` and `research/tests/test_decline_study.py`. The primary target D equals 1 for a flat or lower terminal close, 0 otherwise. Record strict losses separately. The auxiliary context `flat5` means the most recent five observed steps ended flat or up. On 34.18% of these rows the last step was already down. This is a market context, never a proven onset.

- [ ] **Test sign separation first.** Flipping X must leave the size features invariant in both contexts. Let J = T0 − P, with P and T0 measured as probabilities of a rise. Test exact equality for identical forecasts.

```python
def additions(x, flat5, p, t0):
    e = int(flat5)
    return (abs(x), abs(x) * e), (x, x * e), (t0 - p,)

def test_additions():
    for e in (0, 1):
        a, b, j = additions(2, e, 0.25, 0.50)
        a2, b2, j2 = additions(-2, e, 0.50, 0.50)
        assert a == a2 == (2, 2 * e)
        assert b == (2, 2 * e) and b2 == (-2, -2 * e)
        assert j == (0.25,) and j2 == (0,)
```

| Fit | Inputs | Comparison |
|---|---|---|
| C | log h, L, normalized 1/5/20-step returns, drawdown from the trailing 20-session high, log recent/expanding RMS, fraction of negative days in five and flat5 | Own price history |
| V | C plus absolute X and absolute X × flat5 | Both contexts can respond differently to shock magnitude |
| **S** | V plus X and X × flat5 | Primary test of the signed external predictor |
| R | S plus 1−T0 | Value of the common forecast after removing learned row dependence |
| M | R plus J only | Secondary test of the learned transition contrast conditional on the other inputs |

V needs the magnitude interaction. If X tends to be positive in one context, X × flat5 can act like absolute X × flat5. Omitting that control can falsely reward a magnitude-only process. Drop J × X. Bullish and bearish agreement produce the same sign of that product. M tests a narrower incremental claim. T0 retains break defaults, hidden states and state-conditioned gain calculations.

- [ ] **Fit identical supported rows.** Use the close feature equations in the archived `load_data.py`. Divide j-step log returns by √j times 20-step RMS and drawdown by √20 times that RMS. Compute expanding features from the prefix through t. Fit weighted ridge logistic D on active training rows, pooling horizons within each of stock, index, gold, crypto and sector. Set weights to equal training ticker × h totals and normalize to sum to one. Use training-only weighted mean and standard deviation, replacing a constant's scale by one. Minimize weighted mean log loss plus 0.005 times squared slope norm, excluding the intercept. No outcome rebalancing or grid search. Save coefficients, scales, reasons for fallback and training-key digests. Report the signed coefficient in the flat5 context as βX/sdX + βinteraction/sdinteraction. A nonpositive slope does not support the proposed bearish interpretation. Predictive utility and the economic explanation are distinct.
- [ ] **Lock time order.** Seed out-of-fold predictions in 2017 from 2016, expand annually for 2018–20. Freeze a 2016–20 fit for both 2021 and 2022. For 2023–25 expand annually from 2021. Group forecast years by target session date. Require labels strictly mature before January 1 UTC of the fit year. The previous pilot used session-date strings. Reproduce that result only as an archive check. Sector stress expands from 2000, scoring 2002–15 only when supported. For 2026 price-only crypto train on BTC from 2021 through 2025 with the same strict cutoff. No borrowing BTC's score history for ETH. Preserve all anchored decisions. If inputs, fit convergence or class support fail, retain the incumbent on the paired comparison. Report unsupported and usable results separately. Never let M's technical failure erase an S failure. If M alone cannot be evaluated, keep the S study unchanged and mark M unevaluable.

### One action, two scoring masks

- [ ] **Create exactly one proposed sign per model and origin.** Convert D scores to rise scores. Use the last 252 internal active out-of-fold predictions for that ticker and horizon whose labels were strictly available before this decision. Use only earlier predictions from eligible fits, including those used for warm-up. Never rescore the past with a later fit. Carry histories across the 2020/21 boundary and into BTC stress. With fewer than 60 usable scores keep the incumbent. Do not alter any HOLD or publish any withheld forecast. Score withheld calls internally with the same rule. On any visible call the internal and shown sign must be identical.
- [ ] **Use the prior active SELL fraction.** Pass prior rise scores and prior incumbent actions to [fit_cutoffs and apply_cutoffs](../research/backtest/direction_study.py#L233). With only BUY/SELL history the two boundaries coincide. Use the existing SHA-256 tie key `42|ticker|h|date|snapshot` and first eight bytes divided by 2⁶⁴. Never use completed-year ranks, future side counts or today's incumbent to force the primary decision. Report a separate fixed 50% policy, including all disagreements with the rank rule. No post-hoc switching.
- [ ] **Compare fair controls.** Use the same rule with P, q, L and M0. For M0 use the [prior specification](../research/backtest/direction_study.py#L261) with q, √h, log volatility, RMS ratio, training-only scaling and logistic `C=10/n` on the new folds. Keep these price-only controls available during proxy gaps. Compare both constant signs on the same calls and expected hits of the earlier blind control using `(1 + prior SELLs)/(2 + prior calls)` over up to 252 preceding internal active calls. Score that control analytically. Exempt constants and this expected-value control from two-sided support and rate matching.
- [ ] **Isolate attribution.** Use the same training rows, eligible score histories and fallback for C/V/S, and separately for S/R/M on their common mask. Require movements on actual supported rows as well as an improvement including fallbacks. For a stale-signal check keep V current and replace only S's signed terms by X lagged another 20 expected XNYS sessions, interacting with current flat5. Refit V, S and the stale comparator with identical availability, dates and history for this check only. A stale signal is a competing explanation, not a null distribution. If it equals or beats S on both primary populations, withhold a claim about timely information. Never promote it as an alternative.
- [ ] **Run the exposure-matched diagnostic separately.** Apply the following guard to each raw model and ranked control. Use one cumulative balance per model × ticker × h × original visibility, initialized to zero at each evaluation panel start. Assign each row to exactly one stratum. Do not reset within a period or let the guard feed back into scores. The current incumbent is known when the guard runs. Count independently chosen, blocked, inherited and changed actions.

```python
def matched_step(balance, proposed_sell, incumbent_sell):
    after = balance + int(proposed_sell) - int(incumbent_sell)
    if abs(after) > 2:
        return bool(incumbent_sell), balance, True
    return bool(proposed_sell), after, False

def test_guard():
    assert matched_step(1, True, False) == (True, 2, False)
    assert matched_step(2, True, False) == (False, 2, True)
    assert matched_step(-2, False, True) == (True, -2, True)
    assert matched_step(2, False, True) == (False, 1, False)
```

For P, q, L and the incumbent, the widest within-family or pooled spread under this guard was 0.310 pp in 2021–25 and 0.439 pp in 2018–20 across both masks and supported families. For L, it blocked 21.55% of 2021–25 internal decisions. A guarded win alone is insufficient. Verify the actual rate differences for every future comparison. No guarantee applies to short periods or sparse populations.

- [ ] **Regression checks.** Mutate a future price, label, release, feature, score and action independently. Earlier predictions and cutoffs must remain identical. Test 59/60/252/253 prior scores, zero and full prior SELL shares, exact ties, withheld gaps, strict midnight settlement, calendar seams, missing fit, failed input hash and a never-seen cell. Verify the prefix balance bound and both masks at every step. Compare the streaming implementation with a slow per-origin reference.

### Downside timing and false alerts

At flat5 origins the historical active non-rise rate was 41.50% versus 42.02% elsewhere, but SELL shares were 6.73% versus 36.61%. Moving more SELLs into flat5 can lift recall without adding skill. Compare S minus V net hits there, with false positives and a paired binary Brier difference on common supported active rows.

- [ ] **Keep the retrospective episode table separate.** Only 22 of 155 five-step episodes had an actionable shown origin at e−5. The quiet window ending at e−1 uses four days beyond that forecast. Never use it to qualify live predictions.
- [ ] **Add a causal warning diagnostic.** For h=5, require 20 consecutive scheduled trailing five-step returns through t all strictly above −5%. The target is a loss ≥5% from t to t+5. On 2021–25 the reference has 9,728 such rows and 328 losses, of which 1,790 rows and 43 losses were shown active. Just one of 296 shown SELLs in this subset reached that loss threshold. Report loss recall, precision and false alerts per 100 at-risk active calls. Overlapping rows remain clustered. Keep this rare-event diagnostic separate from the primary sign objective.
- [ ] **Reconcile gains.** Each BUY→SELL contributes 2D−1 and each SELL→BUY contributes 1−2D. Sum with frozen weights and check equality to the paired hit difference. Report first vs repeated incumbent SELLs, 1–3 / 5–10 / 14–30 step groups, flat5, individual years, gold vs BTC, severe rises and losses, each non-overlapping offset modulo h, and a sensitivity excluding IAU, VOO, VTI, QQQ and DIA.

## P3 — Apply the historical screen and stop on failure

**Files** — Create `research/backtest/decline_decision.py`, `research/tests/test_decline_decision.py` and `docs/markov-decline-results.md`. Reuse [block_draws](../research/backtest/direction_study.py#L329) on full calendars. Avoid `predict`'s older folds, `paired`'s interval requirements and recomputing weights on filtered rows.

- [ ] **Test the verdict first.** Reject a gain from eliminating SELLs, mutating HOLDs, losing a supported family, changing visibility, using a future cutoff, or choosing a guarded result after failure of the raw policy. Exercise an unmatched rival, an unavailable family, a zero denominator, a single-block difference and a sign-null example where only magnitude × flat5 predicts. A correct rejection of an unsupported claim should not crash the report.

```python
def matched_support(calls, sell_rate, ref_calls, ref_sell_rate):
    return abs(calls - ref_calls) <= 0.02 + 1e-12 and abs(sell_rate - ref_sell_rate) <= 0.01 + 1e-12

def test_rates():
    assert matched_support(.82, .17, .80, .16)
    assert not matched_support(.80, .00, .80, .16)
    assert not matched_support(.77, .16, .80, .16)
```

Use these proposed point checks for historical screening after freezing them in P0. Measure both the internal and visible populations. Only the raw policy can advance.

| Check | Requirement |
|---|---|
| Masks and exposure | Exact same active, HOLD and publication masks. Keep raw candidate coverage within 2 pp and SELLs per schedule within 1 pp of incumbent overall and in each supported family. Report the same differences per published opportunity for visibility into any dilution. Raw controls with different exposure still count as rivals for hits. Label those contrasts unmatched. |
| Main 2021–25 | S must beat incumbent, both constants, ranked P, q, L, M0, C, V and the blind control on the same calls. Gain ≥0.50 pp per scheduled row vs incumbent. Both side precisions above 50%, higher SELL precision, higher flat5 non-rise recall and no decrease in overall non-rise or severe-loss recall vs incumbent. |
| Signed information | Require positive raw S minus V net hits overall and within flat5. In the separate matched diagnostic require S to beat incumbent and every guarded ranked rival including C and V, with ≤1 pp SELL-rate difference overall and by supported family. Verify positive matched S minus V hits within flat5 and a lower S Brier loss there on common supported active rows. Report the context-specific exposure difference. Reserve a conditional timing claim for a ≤1 pp rate difference within flat5, measured against the flat5 scheduled weight. |
| Repeat 2018–20 | Independently require positive raw gains vs incumbent and both constants with the same mask and incumbent rate limits. Report the full comparator table. A family reversal prevents claiming a result for that family. |
| Incremental Markov contribution | Only after S passes, M must independently clear the S screens, plus beat both S and R on raw and matched hits, on the full comparison and common supported rows. Otherwise credit S alone if qualified. No selection of R or a favorable subset. |
| Stress and support | Report 2022, sector 2002–15 including 2008, and 2026 crypto separately. Show directional and severe-recall changes, fallback fraction, distinct changing dates and blocks. A supported deterioration vs incumbent in either metric blocks advancement pending a new design. Unsupported stress is inconclusive, never evidence of safety. |

- [ ] **Define support before looking at results.** Shown stocks, indices, sectors and BTC horizons 20 and 30 are structurally unavailable in the main replay. Mark them N/A. A missing required population is inconclusive. For each primary estimated policy require ≥100 BUYs and ≥100 SELLs, each side in ≥10 disjoint 90-calendar-day blocks starting at the first scheduled day. For directional attribution require ≥100 actually differing supported actions in ≥10 blocks for S/V and, when claimed, M/R and M/S, including their matched comparisons. Apply the same difference test to any claimed subgroup. Show the observed counts even on failure. For a stress comparison against the incumbent, use a point veto only with at least 100 differing supported decisions, at least half the active weight eligible and nonzero metric denominators. Otherwise mark that comparison unevaluable and report the reasons. Log this proposed support rule before testing.
- [ ] **Preserve dependence.** For each evaluation period resample the same joint daily totals for all arms, populations and horizons, including empty days. Use 10,000 paired circular 90-calendar-day draws with seed 1374, plus 45 and 180 days. Recompute weighted ratios, without retesting support counts inside draws. Any undefined required ratio makes that claim inconclusive. Report two-sided 95% intervals as historical sensitivity, never confirmation. Use fresh data for P4.

### Implementation and verification order

These are proposed command interfaces for the future implementation. Finish the study code before freezing a scored trial, and rerun from a fresh directory after any code change. The full evidence archive already supports `bash "$E/replay.sh"` from the repository root in the research environment. Keep the **revised** plan from this checkout when using the earlier archive. Set `E` to its extracted root. The study also needs scikit-learn and the calendar package, which is absent from the base research environment here. Point `CALENDAR_DIR` at a verified installation or install the pinned calendar dependency into the new run directory. Unit tests use offline fixtures.

```bash
set -euo pipefail
R=$(mktemp -d "$E/declines.XXXXXXXX")
printf '%s\n' "$R"
(cd "$E" && sha256sum -c SHA256SUMS)
if [ -z "${CALENDAR_DIR:-}" ]; then
  CALENDAR_DIR="$R/calendar"
  python -m pip install --target "$CALENDAR_DIR" --no-deps exchange-calendars==4.13.4 pyluach==2.3.0 korean-lunar-calendar==0.4.0 toolz==1.2.0 tzdata==2026.6
fi
export PYTHONPATH="$PWD:$CALENDAR_DIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import sklearn, exchange_calendars as cal; assert cal.__version__ == "4.13.4"'
python -m pytest -q research/tests/test_decline_study.py -k hurdle
python -m research.backtest.decline_study freeze "$E" "$R"
python -m pytest -q research/tests/test_decline_inputs.py
python -m research.backtest.decline_inputs "$R" --fetch
python -m research.backtest.decline_inputs "$R" --verify
python -m pytest -q research/tests/test_decline_study.py
python -m research.backtest.decline_study score "$E" "$R"
python -m pytest -q research/tests/test_decline_decision.py
python -m research.backtest.decline_decision "$R"
python -m pytest -q research/tests
bun run typecheck
bun run depcruise
bun run test:all
bun run test:coverage
bun src/tools/finance/backtest/live-config-benchmark.ts run corrected "$R/live.json"
```

`freeze` writes the protocol, reference metrics and feasibility checks. Acquisition and offline verification produce the input manifest and coverage report. `score` writes paired predictions, fallback reasons, coefficient and cutoff logs. The decision command writes `decision.json`, `scores.csv`, `changes.csv` and `intervals.csv`. Record every failed run and hash the final outputs. If a scientific gate fails, complete verification of the work done and stop advancement. The live-config command captures the incumbent only. A product change needs its own benchmark output and [paired comparison](../src/tools/finance/backtest/live-config-benchmark.ts#L196), which alone checks neither decline timing nor this plan's directional gates.

## P4 — Require a deliverable policy and unseen outcomes

- [ ] **Check product feasibility before enrollment.** All 24,130 incumbent SELLs had calibrated P(up) below 50%. Only 1,641 internal BUYs and 173 shown BUYs had P(up) below 50%, fewer than the 2,142 and 406 ideal swaps needed for a raw win at fixed counts. A simple requirement that all new actions agree with the unchanged probability sign would prevent correcting any wrong SELL. **A passing offline ranker cannot be pasted onto the existing output.** Stop at research status unless a separately specified, coherent product variant passes a new development replay. No override or silent curve change.
- [ ] **Replay the actual package.** [Archived P](../src/tools/finance/backtest/long-history-replay.ts#L80) is a calibrated probability. Recompute the complete [expected-return decision and vetoes](../src/tools/finance/markov-distribution.ts#L2800), [BTC rerun behavior](../src/tools/finance/markov-distribution.ts#L2939), [canonical output](../src/tools/finance/markov-distribution.ts#L5447), confidence, visibility, guards and fallback. Require the exact final policy to pass P3. A changed opportunity mask needs its own protocol. Retain the [earlier safeguards](markov-long-history-plan.md#L245) including Brier deterioration upper bound ≤0.001, mean log-price interval score increase ≤2%, at most 1 pp worsening of absolute coverage error at 90/95/99% and of low-P calibration error, plus BTC and compatibility checks.
- [ ] **Register one package.** Select S only if it passes. Select M instead only if it also clears the incremental tests. Freeze code, clock, participants, action logic, price basis, entry and exit dates, reference and rivals, training updates, support, claims and stop rules before collecting future decisions. The two primary direction claims are internal and shown. Add two incremental claims for M if selected. Thus K is 2 or 4. Flat5 is a required component of the directional claim. No separate early-warning, return, family or probability claim.
- [ ] **Size the whole procedure.** Follow the [earlier feasibility protocol](markov-long-history-plan.md#L255). Pilot cost first. Simulate correlated daily price paths, derive all overlapping horizons, and run every fit, cutoff, publication decision and guard in order. Include missing releases, revisions, repeated BTC shocks, changing drift, a magnitude-only process with asymmetric signs, late and inverted predictors, and nulls failing one required gate at a time. Verify a joint alternative actually clears every margin including both constant directions and the closest rival. Use 2,000 replicates per scenario for each duration from 10 to 20 whole 90-day blocks. Choose the shortest with one-sided exact 95% binomial upper bounds ≤5% false promotion for every null and lower bound ≥80% joint power. Confirm that duration once on 5,000 new replicates per scenario. Save seeds, achieved effects and costs. Failed confirmation or infeasible power ends sizing. Report detectable effects.
- [ ] **Evaluate once on fresh, fully settled dates.** Apply every P3 point, support and exposure condition applicable to the new sample. Use one-sided .05/K paired bounds for each required comparison. Require positive lower bounds for net hits against each applicable rival, matched incremental hits and SELL precision gain, both side precisions minus 50%, S minus V hits within flat5 and V minus S Brier loss there. For M also require positive incremental bounds against S and R. Apply upper bounds to safety losses. All 45/90/180-day analyses must pass. Preserve two-sided 95% intervals. Any missing required evidence, mixed result or failed safeguard retains the incumbent. A changed package needs new dates.

**If direction fails**, report the distance to the 50% SELL precision hurdle and separate the loss attributable to exposure from the timing result. Large-move alerts and publication changes remain separate research questions. Neither qualifies as success on directional accuracy.
