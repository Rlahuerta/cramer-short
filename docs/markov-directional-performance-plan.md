# Why Markov directional accuracy fell and what to test next

Reviewed research plan for `9d56f6c` against `2dbe0ed`. Sections 1–4 report historical evidence. [Section 5](#5-prioritized-plan) specifies the experiments and decision rules. The [execution report](markov-directional-performance-results.md) covers the label correction, completed development comparisons and decision to retain the reference.

## Decision

Keep the mathematical corrections. **The revised policy made 6,137 additional SELL calls on net at essentially unchanged, poor precision.** That explains almost all of the widening deficit against always predicting up. The largest contributor in this sample removed an artificial upward bias from the action curve. The previous version also trailed always up. Whether the model adds useful information about the timing of declines remains open.

**First priority.** Freeze the scoring population and reconcile training labels with realized closes. Then test probability estimation, directional decisions and next-state prediction independently. The primary directional question is whether a frozen rule adds correct calls over current and simpler forecasts on the same scheduled dates, at comparable coverage. Require later, untouched observations for promotion.

Three independent reviews of the statistics, implementation and release criteria led to the following changes.

| Original inference or proposal | Revised decision |
|---|---|
| A retrospective allocation suggests bad SELL timing | The same effect appears with independent returns. Compare with forecasts available at each origin. |
| Weighting gains by state shares tests pooling | Use identical mature origins and decay weights for a genuine unconditional control. |
| Breaks explain 88% of state loss | This depends on the window. The matched panel gives 78.10% of **excess** loss. Test non-BTC breaks first. |
| A favorable existing benchmark verdict is enough to rule out damage | Results depend on resampling. Retain the compatibility check and add synchronized date comparisons. |

## 1. Reconstruct the drop

I paired 148,364 forecasts by instrument, origin and horizon, checked the dates and realized prices against the [price fixture](../src/tools/finance/fixtures/backtest-prices-2021-2025.json), and verified every binary label. The panel covers 2021–25, 14 instruments, 1,663 distinct origin dates and horizons of 1, 2, 3, 5, 7, 10, 14, 20 and 30 observed price steps. It uses 83 closes for stocks and index funds, 174 for GLD and IAU, and 252 with the Xiphos settings for BTC. Forecasts are price-only, without market anchors. These are internal walk-forward recommendations. Live filters, anchored forecasts, fills and profit are outside this comparison.

| Measure | Before | Revised |
|---|---:|---:|
| BUY or SELL calls | 122,934 | 125,417 |
| HOLD share of all origins | 17.14% | 15.47% |
| Correct direction on calls | 55.56% | 54.70% |
| Always up on the same calls | 58.13% | 58.11% |
| Gap to always up | −2.57 pp | −3.41 pp |
| SELL count | 17,939 | 24,076 |
| SELL share of calls | 14.59% | 19.20% |
| Correct SELL fraction | 41.21% | 41.11% |
| Correct BUY fraction | 58.02% | 57.93% |
| Classify every origin by P(up) > 0.5 | 53.75% | 53.80% |
| Binary Brier on all origins, lower is better | 0.249321 | 0.249072 |

The [long-history scorer](../src/tools/finance/backtest/long-history-skill.ts#L141) treats a flat close as non-up, so a SELL gets credit. The [general scorer](../src/tools/finance/backtest/metrics.ts#L891) requires a strict decline. Excluding all 132 flats gives 54.73% versus 58.16%. Removing IAU, VOO, VTI, QQQ and DIA to reduce fund overlap leaves a −3.50 pp gap. Neither explains the result.

### Exact accounting

A BUY and an always-up prediction are identical. Each SELL wins one correct prediction relative to always up on a non-rise and loses one on a rise. Of 24,076 SELL calls, 9,897 won and 14,179 lost. The deficit is **4,282 correct calls**.

```text
gap to always up = SELL share among calls × (2 × SELL precision − 1)
change in accuracy = change in always-up hit rate + change in gap
                   = −0.0163 pp − 0.8143 pp (mix) − 0.0335 pp (precision)
                   ≈ −0.8640 pp
```

The symmetric decomposition uses the average of the two precisions for the share change, and the average of the two shares for the precision change. **96% of the widening gap** comes from the SELL share. Even the old rules were 2.57 pp behind. At fixed calls and SELL count, 2,141 more SELLs would need to land on non-rises just to tie always up.

- **Shared calls.** On 113,117 origins where both acted, accuracy fell from 55.66% to 55.28%, a net loss of 432 hits. Of 3,200 BUY → SELL flips, 1,843 rose. Of 422 SELL → BUY flips, 238 rose.
- **Changed coverage.** The 12,300 newly active calls scored 49.39%. The 9,817 dropped calls had scored 54.47%. In the smaller 18-cell live-settings replay, accuracy fell from 60.02% to 58.76% but was identical at 59.95% on 1,161 shared calls. The [existing gate](../src/tools/finance/backtest/live-config-benchmark.ts#L210) returned `no-harm` for the pooled 1,469 origins. It checks Brier and HOLD increases and has no directional requirement.
- **Where it fails.** The full-period decline appears for all 14 tickers and each of the nine horizons when aggregated separately. In 2022 accuracy improved from 40.93% to 41.70%, still below 43.99% always up and 56.01% always down. In 2023 it fell from 56.86% to 54.60% versus 60.75% always up. Just 27.76% of SELLs succeeded that year. SELL precision fell from 46.36% at one step to 35.84% at 30.
- **Timing within markets.** Randomly allocating the same SELL count among the same calls would average 41.89% correct SELLs. Holding SELL counts fixed separately in every ticker × horizon × year raises that expectation to 49.41%. The actual 41.11% trails that by 8.30 pp, with a deficit in every year. The final SELL counts depend on earlier outcomes in the same year. This arithmetic is descriptive. The independent-return experiment in section 3 shows why this comparison cannot establish mistiming.

**Uncertainty.** I resampled consecutive blocks of 90 observed origin dates, keeping all instruments and horizons together, and recomputed ratios in 4,000 paired circular bootstrap draws. The 95% interval for the accuracy change was [−1.51, −0.18] pp, for the current gap to always up [−5.81, −0.83] pp, and for the shared-call change [−0.80, +0.04] pp. Sensitivities at 45 and 180 dates are in the evidence. The panel contains overlapping returns, correlated instruments and previously tuned history. These ranges describe sampling sensitivity, with no protection against selection bias or future regime shifts.

**Live-settings sensitivity.** I verified all 1,469 short-panel labels against the fixture. They occupy 220 origin dates in 608 calendar days. With each cell resampled independently the [legacy comparator](../src/tools/finance/backtest/live-config-benchmark.ts#L191) gave a Brier change of −0.000562 and a 95% upper endpoint of +0.000909. Resampling all instruments and horizons together on the calendar grid gave upper endpoints of +0.001265, +0.001054 and +0.000786 for 45, 90 and 180 days respectively. These straddle the +0.001 limit. The earlier verdict is reproducible and sensitive to the sampling model. Such a short series cannot settle this comparison.

## 2. Which corrections changed the decisions?

An isolated replay toggled seven decision inputs in all 128 combinations, producing 18,990,592 decisions. All before and after decisions matched the archives. The reconstructed revised probability matched exactly on 147,690 rows without a short-window rerun. These include some detected breaks. The auxiliary price experiments exclude 674 BTC break reruns where the reported curve is re-centred. The decision attribution includes those rows.

The table allocates the change by averaging each toggle's marginal effect over all 5,040 orderings (Shapley decomposition). It is exact for these groups in the reconstructed price-only path. Interactions are shared across the groups. Agreement at both endpoints does not validate every hypothetical combination or isolate general market effects. The intervals use 2,000 paired 90-date block draws and are exploratory.

| Change to the decision path | Accuracy contribution, pp | 95% block range, pp | Net SELLs, rounded |
|---|---:|---:|---:|
| Probability floor operation and cap | −0.388 | [−0.796, +0.022] | +2,878 |
| Horizon-specific Student-t tails | −0.176 | [−0.277, −0.088] | +1,180 |
| Scaling the minimum action threshold | −0.102 | [−0.254, +0.088] | +1,668 |
| Symmetric transition prior | −0.082 | [−0.278, +0.072] | −581 |
| Weight gains by the origin state | −0.079 | [−0.368, +0.253] | +896 |
| Veto when odds strongly oppose the action | −0.027 | [−0.064, −0.003] | 0 |
| Cumulative variance correction | −0.011 | [−0.047, +0.018] | +96 |

**Why the first two matter.** The old action curve used daily tail parameters and added a constant probability deficit at every strike (`2dbe0ed`, `markov-distribution.ts`, lines 4348–4372). Residual mass near the high end of the grid lifted the computed mean. The revised [floor](../src/tools/finance/markov-distribution.ts#L3136) shifts the curve, and the [default decision](../src/tools/finance/markov-distribution.ts#L4569) uses the calibrated horizon distribution. The [action rule](../src/tools/finance/markov-distribution.ts#L2744) compares expected return with volatility-scaled thresholds. A change to the tails can therefore change BUY, SELL or HOLD even with similar probability at spot.

Those two corrections account for about **65% of the historical decline**. With the other six changes held fixed, the floor alone changed 4,286 decisions. There were 2,295 BUY → HOLD, 704 BUY → SELL and 1,287 HOLD → SELL changes. None had a calibration centre above the 0.80 cap. Of the 1,991 added SELLs, 58.97% rose, despite a mean decision probability of 45.15% up. The floor's allocated effect was +0.32 pp in 2022 and −1.15 pp in 2023. Restoring the upward distortion would reward a historical market mix and recreate the inconsistency between decisions and published probabilities.

## 3. Why the model trails simple baselines

### Probability quality and direction answer different questions

The [backtest](../src/tools/finance/backtest/walk-forward.ts#L522) scores probability on every eligible step and the recommendation only when active in the long-history report. At a 0.5 cutoff on every origin, revised accuracy edged up 0.05 pp but still trailed always up at 57.43%. The change in Brier was −0.000249 with a 95% block range of [−0.000950, +0.000391]. Even a comparison with fixed 0.5 (Brier 0.25) is inconclusive.

A descriptive isotonic decomposition of the final probabilities shows that the miscalibration penalty fell from 0.005840 to 0.005439 while the discrimination benefit fell from 0.000995 to 0.000842. The pooled area under the ROC curve (AUC) fell from 0.5241 to 0.5214. Mean AUC within ticker and horizon was only 0.5046. The smaller calibration penalty outweighed the loss of ranking ability. The decomposition fits the observed sample and provides no independent evidence for a new calibrator. This distinction follows [Dimitriadis et al. on forecast evaluation](https://arxiv.org/abs/2301.10803). The decision objective also matters. Expected return and the probability of a positive return can disagree, especially in skewed distributions. [Gneiting explains how to match the forecast to its loss function](https://arxiv.org/abs/0912.0902).

**The largest errors are on the downside.** On SELLs, average P(up) was 44.01% and the realized up fraction was 58.89%. Across the 2,722 forecasts with P(up) ≤ 40%, the corresponding values were 37.63% and 68.92%. Simply demanding stronger bearish probabilities could select worse calls. On 30-step SELLs without a rerun the [origin-conditioned gain rate](../src/tools/finance/markov-distribution/regime.ts#L236) averaged 27.17%, the final probability was 41.08%, and 64.16% rose. Calibration mitigated a large error already present upstream.

### Short histories exaggerate the evidence

At 30 steps an 83-close window supplies 53 unconditional overlapping gains. The [state estimator](../src/tools/finance/markov-distribution/regime.ts#L253) needs a preceding return to identify the origin state, leaving 52 mature starts before splitting by state. Adjacent outcomes share 29 returns. Across 2,000 simulated independent Gaussian log-return histories with daily mean 0.0004 and standard deviation 0.01, the variance of that unconditioned estimate equalled about **2.95 independent binary observations** (7.26 at 14 steps). This is a variance equivalence specific to the simulation. The effective market sample size is unknown.

Even with constant true gain probability, the simulated 30-step rolling predictor produced a mean within-path AUC of 0.404 over the 2022 calendar slice. Pooling all paths for that same slice yielded 0.4956. Across all fixture years the corresponding figures were 0.478 and 0.500. A past window can contain outcomes from earlier forecast dates in the same evaluation slice, inducing dependence across comparisons. Short-period reversal patterns do not justify flipping the signal. The experiment isolates rolling frequencies within a much larger pipeline. Cross-horizon dependence is also documented in [Boudoukh, Richardson and Whitelaw](https://academic.oup.com/rfs/article-abstract/21/4/1577/1565342).

**Counterexample to the timing claim.** On those same 2,000 simulated paths, issue SELL when the settled 30-step rolling gain rate is below 40% and BUY otherwise. Over all years SELLs scored 41.18%, close to the unconditional non-rise rate of 41.12%. Reassigning each path's realized yearly SELL count uniformly implies 48.91% precision, an apparent 7.74 pp deficit with independent returns. The 2022 slice alone gave 40.53% versus 48.37%. This shows a failure of the retrospective comparator. It cannot estimate how much of the observed 8.30 pp gap is spurious.

Across all 148,364 forecasts, an expanding up frequency for the same instrument and horizon, using only returns already settled at the forecast close, scored 0.247726. The model trailed by 0.001346 [−0.004464, +0.006815]. A short rolling frequency scored 0.263550. The expanding control has access to a longer price history than the capped production input. Any trial must distinguish the value of more history from the value of a better model.

### What changed when I removed individual inputs?

Each experiment changes one input to the reconstructed price path on the same 147,690 origins without reruns. Binary Brier uses every origin. Hit rate uses each variant's own calls.

| Experiment | Brier | Hit rate | Coverage |
|---|---:|---:|---:|
| Current | 0.249057 | 54.72% | 84.54% |
| Weight gain rates by window state frequencies | 0.248384 | 54.87% | 83.97% |
| Use state frequencies for every transition row | 0.249389 | 54.90% | 85.96% |
| Remove hidden Markov overlay | 0.249466 | 54.80% | 85.18% |
| Remove combined drift adjustment | 0.248356 | 54.50% | 78.50% |
| Use ordinary fitted matrix on breaks | 0.249072 | 54.67% | 84.35% |

The state-share variant lowered Brier in every year. It weights each state’s rate by its share of **all** window states, including recent origins whose gains have yet to mature. A true pooled rate uses eligible label weights only. The two estimators differ even without recency decay. The paired change was −0.000673 [−0.001153, −0.000185] before correcting for multiple trials. Yet SELL precision remained 41.03% and always up still scored 58.19% on the state-share policy's calls. Removing drift lost six points of coverage. Neither result supports a production change yet.

### Next-state forecasting has a different failure

Score the next bull, bear or sideways state using cutoffs estimated at the origin. Multiclass Brier sums squared errors across the three states. This diagnostic evaluates the transition matrix before price overlays and short-window reruns. It cannot establish price-direction or trading skill.

The original fixed-252-close diagnostic hard-coded 0.05 for IAU. The [policy resolver](../src/tools/finance/markov-distribution/live-policies.ts#L81) resolves IAU and GLD to the same one-step gold threshold of 0.12. Correcting three flags and then aligning the window lengths and first eligible origins gives two distinct comparisons. The archived price and decision results already used the production resolver and are unchanged.

| One-step study | Origins | Breaks | Chain Brier | State frequency Brier | Break share of excess loss |
|---|---:|---:|---:|---:|---:|
| Archived 252 closes, original threshold | 14,613 | 1,967 | 0.675447 | 0.662071 | 88.06% |
| Corrected 252 closes | 14,613 | 1,964 | 0.675429 | 0.662071 | 88.03% |
| **Matched 83 / 174 / 252 closes** | **16,614** | **1,245** | **0.671815** | **0.664583** | **78.10%** |

The matched study reproduced all one-step origin keys and full-window break flags from the price replay. Frequency means the state proportions in each origin's training window. The [default matrix](../src/tools/finance/markov-distribution/transition.ts#L164) assumes 60% repetition from a known state. BTC starts from a mixture. On flagged breaks, the results differ by group.

| Matched breaks | Count | Predicted / actual repetition | Current | Frequency | Ordinary symmetric fit |
|---|---:|---:|---:|---:|---:|
| Non-BTC | 1,013 | 60.00% / 34.55% | 0.763593 | 0.669868 | 0.668014 |
| BTC | 232 | 37.93% / 34.91% | 0.675128 | 0.679936 | 0.669418 |

Changing **only non-BTC breaks** to frequency or the ordinary fit yields whole-panel losses of 0.666100 and 0.665987. Their respective changes vs current are −0.005715 [−0.007876, −0.003622] and −0.005828 [−0.008047, −0.003732] using 4,000 paired 90-calendar-day draws. The difference between replacements was +0.000113 [−0.000222, +0.000454]. Both still trail using frequencies everywhere. The small BTC subgroup gives no basis for a blanket change. The earlier 0.662660 frequency-centred fit also replaced the break and BTC environment branches, so its score cannot identify the effect of the prior alone.

## 4. Small time-ordered trials

The first year supplied initial training data for the logistic pilot. For each later year the logistic models used only examples settled before January 1, with training-only standardization. Inputs were expanding gain rate, square root of horizon, log 20-step RMS volatility, its ratio to 60-step volatility, and standardized trailing 5- and 20-step returns. The additional feature was the Markov probability minus the expanding rate. The equal blend used no fitted weights. [Rapach, Strauss and Zhou](https://academic.oup.com/rfs/article-abstract/23/2/821/1604687) motivate testing combinations in a different equity forecasting problem. [Denk and Löffler](https://academic.oup.com/raps/article-abstract/14/4/545/7643730) give reason to test whether gains survive changing conditions.

| Binary Brier | 2022–25, 129,212 origins | 2026 BTC and ETH, 3,236 origins |
|---|---:|---:|
| Current | 0.249615 | 0.254233 |
| Expanding frequency | 0.247585 | **0.251301** |
| Equal probability blend | **0.247007** | 0.252258 |
| Regularized logistic | 0.256681 | 0.257582 |
| Logistic plus Markov residual | 0.257417 | 0.257875 |

The blend's 2022–25 change versus current was −0.002608 [−0.005396, +0.000279] and versus expanding was −0.000578 [−0.003757, +0.002415]. It worsened 2022 from 0.260743 to 0.261877. The logistic pilot failed to improve either period. The blend is a benchmark for a follow-up trial, with no executable action or interval results yet.

The separate crypto stress check uses 1, 2, 3, 7 and 14 steps, with outcomes through 25 November 2026. Revised direction improved from 44.97% to 46.97%. On its 2,178 calls always up scored 43.02%, always down 56.98%, and SELL precision was 54.43%. The blend's advantage over current was uncertain [−0.004955, +0.001149] using 28-date blocks. SELLs beat always up here, yet their 54.43% precision was below the 56.98% non-rise rate on all calls. This evidence supports testing both directions. Both fixtures have been examined before. Neither is a sealed holdout.

## 5. Prioritized plan

**Execution order.** Finish P0 first. Run P1, P2 and P3 separately against the same frozen reference. P2 is the main directional experiment and can proceed if P1 fails. P3 tests state forecasts and cannot qualify a directional change by itself. P4 evaluates one frozen package on new dates. The proposed numbers below are research design choices to register before use. They do not describe existing production guarantees.

| Step | Deliverable | Can it change the shipped model? |
|---|---|---|
| P0 | A reconciled label definition, deterministic replay and verified baseline counts | Assess any label fix separately |
| P1 | Probability comparison at identical sample sizes | Only after a probability test |
| P2 | Direction and SELL results at comparable coverage | Only after a directional test |
| P3 | One-step state and full downstream replay | Only after a state test and downstream safeguards |
| P4 | One prespecified decision on fresh data | Only if the complete package passes |

### P0 — Make the comparison reproducible and prevent leakage

**P0a. Lock two references.** Preserve `9d56f6c` unchanged for historical comparisons. Give any label correction its own diff and replay. If accepted, freeze that corrected reference for every subsequent arm and show the bridge to the archived results. Save a versioned manifest, expected origin list, per-origin output, paired scorecard and trial log. Record revision, data hashes, calendar and timezone, adjustment convention, seed, flags, model versions and skipped dates. Freeze scope, candidate set and the rules below before selecting a candidate.

| Panel | Purpose | Required reproduction |
|---|---|---|
| Long history, price only | Primary development panel | [All 14 tickers and nine horizons](../src/tools/finance/backtest/long-history-skill.ts#L20), stride 1, start at index W, end at N−h−1, seed 42. Check 148,364 rows, 125,417 calls, 24,076 SELLs and 113,117 shared calls on the archive. The built-in report filters to 5–30 steps. Read the underlying rows. |
| Live settings | Compatibility | [18 cells](../src/tools/finance/backtest/live-config-benchmark.ts#L50), stride 5, seed 42. Reproduce 1,469 pairs, zero errors and the original verdict. This replay bypasses the tool wrapper. |
| States | Transition diagnosis | Match all 16,614 one-step full-window keys and break flags. Keep the 252-close sensitivity separate. |
| BTC/ETH 2026 and reconstructed anchors | Stress tests | Reproduce 3,236 price-only origins, then separately replay available anchored origins. These panels have already informed development. |
| Actual tool output | Product claim | Replay point-in-time inputs through the wrapper offline. Count full, context-only and withheld outputs. A product claim requires a supported full-output sample. |

Build expected keys from the price calendar **before** calling either model. Use panel, ticker, origin timestamp, horizon, settlement timestamp and input snapshot ID. Prices and outcomes must match the source, including the point-in-time spot when it differs from the last close. Check both arms for duplicate or omitted cells, shifted dates, unexpected stride, invalid probabilities, errors and matching omissions. Fail closed even when both silently drop the same row. The [legacy comparison](../src/tools/finance/backtest/live-config-benchmark.ts#L158) checks indices and lengths but uses each arm's own labels. The [history writer](../src/tools/finance/backtest/long-history-skill.ts#L141) serializes successful steps only.

**P0b. Reconcile labels.** Define Y = 1 exactly when settlement price exceeds origin spot. A flat is non-up. Also publish strict-sign results excluding flats and preserve legacy scores separately. [Gain training](../src/tools/finance/markov-distribution/regime.ts#L253) sums log returns. Checking each archived target once with that arithmetic assigned positive signs to **48 of 132 flats**, with no other disagreements. SPY at index 629, h = 2, goes 439.66 → 438.55 → 439.66, yet the sum is +1.30 × 10⁻¹⁷. The 48 are potential label discrepancies, with the number of affected decisions still unknown.

Use original endpoint prices where available for training. Test exact flats, smallest genuine rises and falls, and missing state history in TypeScript and [Python](../research/models/markov/regime.py#L133). Preserve callers with log returns only and document their limits. Quantify changed training counts, probabilities, calls and scores before any pooling. Extend [the no-lookahead test](../src/tools/finance/markov-distribution/no-lookahead.test.ts#L71) to corrupt data **inside** a pending horizon. The forecast at t must remain unchanged when t < corruption date ≤ t+h, even if its label changes.

**P0c. Trace what the tool would actually say.**

- Capture unrounded calibrated survival at spot for Brier, raw and decision probabilities, rounded scenario inputs, state posterior, mature counts, calibration centre, floor shift, curve mean, effective [action thresholds](../src/tools/finance/markov-distribution.ts#L2783), initial recommendation, scenario override, veto and final action. The exposed zone thresholds and rounded scenario probability cannot reconstruct these quantities reliably.
- Replay [the wrapper](../src/tools/finance/markov-distribution.ts#L4844) with a frozen origin clock, deterministic random streams, stubbed price and anchor sources and network access disabled. Fewer than ten prices or an empty anchor list can trigger current fetches. Validate input availability through the origin only. [Archived anchors](../src/tools/finance/backtest/polymarket-anchor-history.ts#L13) use resolved markets, carried quotes and lifetime volume. [Live inputs](../src/tools/finance/markov-distribution.ts#L1673) use 24-hour volume. Until contemporaneous markets, quote times and volume are captured, label this reconstructed comparison a proxy. Mutate future anchor prices, volumes and metadata to test isolation.
- Read [canonical diagnostics and action](../src/tools/finance/markov-distribution.ts#L5316). A top-level `ok` can carry `context_only` and a null action. Record the actual anchor weight even for model-only output. Separate full BUY, SELL and HOLD, context-only, abstention and failure. A hint to another tool is a different output. Price-only equities may have no full calls. Mark that claim unevaluable.
- Test [BTC reruns](../src/tools/finance/markov-distribution.ts#L2920) with 251 and 252 closes, a spot distinct from the last close, 60/120/45-close reruns at 1/2/3 steps and no rerun at 14. The [wrapper](../src/tools/finance/markov-distribution.ts#L4898) requires 252 closes while [walk-forward](../src/tools/finance/backtest/walk-forward.ts#L374) uses a shorter size check. Preserve short-fit raw probabilities, expected return, recommendation and confidence, full-window validation, and the re-centred full-width curves, scenarios and levels. Check the default, raw and blended policies separately.

**P0d. Use common denominators.** Let N be the full scheduled, eligible population fixed from inputs. Eligibility cannot depend on model success, realized returns or future coverage. Use the same definitions separately for internal and emitted actions.

| Measure | Definition |
|---|---|
| Action coverage and SELL rate | (BUY + SELL) / N and SELL / N. Archived values are 84.53% and 16.23%. SELL share among calls is a different statistic at 19.20%. |
| Hit rate and precision | Correct calls / active calls, then correct predictions / predictions on each side. Compare both constant directions on exactly those calls. |
| Downside recall | Correct SELLs / all scheduled non-rises, including missed opportunities on HOLD or withheld dates. Archived value is 15.67%. Report BUY recall analogously and their mean. |
| All-origin probability and sign | Binary Brier and accuracy of P(up) > 0.5 on every internal row. Score public probabilities separately on their common available rows and report availability. |
| Incremental correct calls | For each origin use the policy's sign if active, otherwise the same causal fallback b. Subtract the hit indicator of b. HOLD and withheld outputs therefore add zero. Average over N. This is a scoring convention only. |

Compute b once per origin from the full input window, before any rerun. Use the unweighted fraction of the W−h mature gains, including the first close as a start. If W ≤ h use 0.5. Predict BUY above 0.5 and SELL otherwise. Report constant directions, fixed 0.5 probability, expanding frequency, shared calls, entries, exits, flips and the section 1 decomposition. Empty denominators are unavailable and cannot pass. Keep the [legacy three-class](../src/tools/finance/backtest/metrics.ts#L1018) and [selective coverage](../src/tools/finance/backtest/metrics.ts#L1290) helpers separate. A fixture with improved Brier and worse direction must flag the latter even when the legacy gate passes.

### P1 — Separate state information from sampling noise

**Hypothesis.** Noisy state-specific gain rates hurt calibration. The key comparison holds window, label availability and recency weighting constant. [Chen and Goodman](https://arxiv.org/abs/cmp-lg/9606011) motivate smoothing sparse contexts by analogy. [Heiner and Kottas](https://arxiv.org/abs/1906.10781) discuss shrinkage for Markov dependencies. Neither establishes that the financial signal exists.

For W closes and horizon h, take start indices j = 1 through W−1−h inclusive, where j identifies the close after the conditioning return. Count an up when price[j+h] > price[j]. Use the existing weight for each mature start, including [BTC decay of 0.98 at 7 and 14 steps](../src/tools/finance/markov-distribution.ts#L3530). An empty conditional state returns 0.5. If there are no eligible starts, return the existing neutral estimate and flag it.

| Input | Definition | Use |
|---|---|---|
| c | Current origin-posterior weighted mean of state-specific gain rates | Reference |
| s | Window state shares times the same rates | Reproduce section 3 only |
| q | Total weighted gains / total weights across those exact mature starts | Unconditional control and full pooling candidate |
| (c + q) / 2 | Fixed partial pooling | One alternative, no tuning |

Compute external q and all P2 features using the initial full history, independent of any policy-triggered rerun. Within P1, recompute c, s and q from the history passed to each fit, including a short rerun. In [the calibration centre](../src/tools/finance/markov-distribution.ts#L4223) substitute only the conditional term. Preserve the daily base rate, conditional weight, forecast tails, floor, policy overrides and any reruns. Score the final curves and raw q separately. Also score the unconditional W−h rolling fraction used for b, fixed 0.5 and expanding same-instrument frequency. The external 50/50 expanding blend is a longer-history research control only. Keep it outside the candidate set until equivalent historical data are available at prediction time.

**Exit.** Test the 52/53 distinction, constant prices, absent states, unequal decay, irregular calendars, tail monotonicity and bound ordering. Require lower development Brier than current and q, then apply P4. Prefer full pooling on a tie. If full pooling wins, attribute the gain to shrinkage. Do not claim incremental state information without beating the pooled curve.

### P2 — Test directional information at comparable coverage

**Primary hypothesis.** The Markov estimate adds sign information beyond a simple frequency and volatility model. [Christoffersen and Diebold](https://www.nber.org/papers/w10009) motivate one volatility interaction. The negative logistic pilot argues for a small, fixed comparison.

1. **Separate the decision rules.** Keep current expected-return actions as the incumbent. Score unthresholded signs from current probability, q and each classifier on all origins. Evaluate a separate selective sign rule for each score. Measure incremental correct calls from P0d against the incumbent, the frequency rule and the classifier without Markov inputs. A P1 result never selects a P2 feature on its own evaluation dates. Use the frozen P0 reference probability p throughout this experiment.
2. **Freeze the models.** Fit a pooled logistic control M0 with q, √h, log 20-return RMS volatility and the ratio v of 20- to 60-return RMS volatility. Use full-origin daily log returns before any short rerun, with a 10⁻⁶ floor on each RMS. M1 adds p−q. M2 adds (p−q) × v to M1. Compute interactions before training-only standardization. Use an unpenalized intercept and mean log loss + 0.05 times the sum of squared slopes, consistent with the earlier pilot. A flat feature contributes zero. If fewer than 61 closes are available, use q as the score for that row, exclude it from logistic fitting and record the fallback. Do not search other features or penalties in this round.
3. **Order the folds.** Use 2021 to initialize. Predict 2022–25 one year at a time, fitting with observations settled strictly before January 1 of that year. Compute all rolling inputs from data available by each forecast close. Within a fold, update settled frequencies only. Use past out-of-fold predictions to fit cutoffs, so 2022 initializes classifier cutoffs and 2023–25 form the common selective comparison. Keep 2026 crypto as a separate stress test. Alongside row-weighted reproduction, give each ticker × horizon equal total weight for decisions. Show 1–3 and 5–30 steps, asset families, 2022 stress, downside periods and staggered non-overlapping origins. For strict transfer hold out the five index funds together, then GLD/IAU together, using pooled cutoffs per horizon from retained families only. Transfer tests are descriptive.
4. **Freeze two cutoffs.** In each ticker × horizon cell, use prior settled, out-of-fold scores to target the incumbent's SELL fraction in the bottom tail and BUY fraction in the top tail. Break equal scores deterministically with a fixed hash of the origin key, learned boundary fractions and a published seed. Never rank the completed holdout or use its side counts. For emitted comparisons fit on prior full-output opportunities, keep the production eligibility gate and count all scheduled origins in the denominators. A zero training allocation for a side emits none for that side. Report actual side frequencies, threshold crossings of 0.5 and error versus coverage. [Selective classification](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) motivates measuring this tradeoff.
5. **Choose or stop.** Rank the selective rule on current p, M1 and M2 by development incremental correct calls. Prefer the simpler rule on ties. Require improvement over incumbent, selective q and M0 on the primary score and matched SELL precision. M2 must also beat M1 to justify the interaction. If no rule qualifies, end this branch. A rank-based sign classifier is a research output. Any proposed replacement of a BUY/SELL action must be replayed with actual overrides, vetoes and abstentions. Never present a ranked decline as a calibrated probability or expected profit.

### P3 — Test the break fallback independently

**Hypothesis.** Excess persistence on non-BTC breaks is avoidable. Compare the current default with two alternatives on flagged non-BTC windows only. Give every row the training-window state proportions, or apply the ordinary [symmetric-prior fit](../src/tools/finance/markov-distribution/transition.ts#L92). Use unconditional state frequencies everywhere as the external control. Freeze BTC, explicit experimental overrides and short-history defaults. Leave the frequency-centred prior experiment out of this round. It changed several branches at once.

Change the default break branch of [matrix selection](../src/tools/finance/markov-distribution.ts#L3590) only. Leave the shared default builder intact. Compute proportions from the states passed to **each** [validation split](../src/tools/finance/markov-distribution.ts#L2015). Preserve the detector, state mixture, volatility rules and interval widening. Verify row sums, absent states, deterministic switching, a final break with ordinary splits and an ordinary final fit with a break in a split. An ordinary matrix at the same inputs must remain equal. Validation R², confidence and emission can change when a split uses the new fallback. Require identical whole outputs only if no fit, split or rerun is affected, using matched random seeds.

**Exit.** Select the lower development multiclass loss on the matched panel, preferring the simple frequency replacement on a tie. Evaluate the flagged subset, full state panel, complete price path and wrapper. Keep the 252-close sensitivity and BTC subgroup visible. Align [Python validation](../research/models/markov/validation.py#L60) and any affected transition or gain mirror using [the parity manifest](../research/PARITY.md). The TypeScript wrapper and some calibration policies have no full Python equivalent.

### P4 — Freeze the release decision before collecting new outcomes

**Design.** The following are proposed screening margins, chosen to make the experiment falsifiable. The repository already has a +0.001 Brier no-harm ceiling and a +2 pp HOLD limit on the live-settings benchmark. Keep that test intact. The other thresholds need a feasibility check on development data and must be fixed in the manifest before forward collection.

| Claim | Primary comparison on later dates | Required evidence |
|---|---|---|
| Better direction | Equal-cell mean incremental correct calls per scheduled origin vs incumbent, selective q and M0 | Lower bounds above zero for all three and at least +0.5 pp observed gain vs incumbent. Require a positive lower bound on SELL precision gain vs incumbent at matched rates, no observed drop in downside recall, and lower bounds above 50% for both side precisions. |
| Better probability | All-origin binary Brier against current, matched q and the ordinary rolling frequency | Upper bounds below zero and at least 0.0005 observed reduction vs current. Include expanding frequency for any claim using longer history. |
| Better state fallback | Matched one-step multiclass Brier vs current, both overall and on non-BTC breaks | Upper bounds below zero and at least 0.001 observed reduction overall. A separate claim of incremental Markov skill requires beating unconditional frequencies everywhere on the whole panel. |

**Support and weighting.** Apply these proposed minimums to the original evaluation sample, once per claimed population. Use disjoint 90-calendar-day blocks starting at the first scheduled date. Support is necessary and cannot replace a power calculation.

| Evaluation | Minimum observations | Minimum time coverage |
|---|---:|---|
| Direction and action safeguards | 100 BUYs and 100 SELLs per compared active policy | Each side appears in at least 10 blocks |
| All-origin probability | 100 settled probability forecasts | At least 10 blocks |
| State fallback | 100 affected breaks | At least 10 blocks with affected breaks |

Give each scheduled ticker × horizon cell equal total weight and divide its weight equally among scheduled rows. Compute every conditional proportion as a ratio of weighted sums. For example, SELL precision divides weighted correct SELLs by weighted SELLs. Under these weights, beating both constant directions on active calls is equivalent to both side precisions exceeding 50%. For matched directional claims require absolute differences of at most 2 pp in coverage and 1 pp in SELL rate against each comparison policy, overall and by asset family. If rates diverge, report unmatched performance only. Zero-support populations stay unevaluable.

**Safeguards.** For any change to a published distribution, require an upper bound on Brier deterioration ≤ +0.001, and on relative change in the [mean log-price interval score](../src/tools/finance/backtest/crypto-interval-coverage.ts#L263) ≤ +2%. Use the literal central 90%, 95% and 99% limits. Reject an increase over 1 pp in observed absolute coverage error at any level. On the same fixed reference rows with p ≤ 0.45 require the absolute difference between mean predicted probability and observed up fraction to worsen by at most 1 pp. Report width, tail misses, large-decline capture, BTC floors and rerun behavior. Keep per-strike sensitivity bands separate from predictive intervals. For a change that touches recommendations without claiming better direction, require the lower bound on incremental hits vs current ≥ −0.5 pp and the same coverage safeguards. A material safeguard failure blocks adoption. Quantify output changes separately on full canonical calls. Internal-only evidence cannot authorize a user-facing switch.

**Inference and stopping rule.**

1. Log every development trial. Choose at most one variant from each branch. If combining P2 with P1 or P3, first regenerate out-of-fold p from that exact upstream combination, then refit classifiers and cutoffs chronologically. Replay the combined package with every override and gate. Continue to score against the unchanged P0 reference. Freeze one package, the incumbent, controls, claims, populations, model weights, cutoffs, adjustment rules and evaluation dates. Drop unsuccessful components only before the freeze. After opening the holdout, require all registered adoption claims and safeguards to pass together. For mixed results, retain the incumbent. Any reduced package needs new dates. This limits the [selection risk described by White](https://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152).
2. Use 10,000 paired circular resamples of 90 **calendar** days, seed 1374, including dates with zero observations. Keep all tickers, horizons, model arms and outputs together. Resample the original row weights with their dates and recompute weighted ratios and subsets in each draw. Run 45 and 180 days as sensitivities. Report unstable conclusions as inconclusive. The [choice of block length depends on the estimation problem](https://academic.oup.com/biomet/article-abstract/82/3/561/260651). Resamples do not create independent information.
3. Treat each declared claim and population as a conjunction of its required bounds. For K frozen claims use a one-sided 0.05/K Bonferroni level for each required bound, taking the corresponding lower or upper bootstrap percentile. Keep compatibility intervals two-sided at 95%. Use all scheduled rows with weights fixed by the panel design. Do not repeat the original support floors inside bootstrap draws. A required ratio with a zero denominator in any draw makes that claim inconclusive. Never silently discard such draws. Breakdowns are descriptive unless registered as claims.
4. Before collecting forward outcomes, simulate the complete selection and decision procedure on development-based panels. Preserve asset co-movement, calendars, overlapping horizons and delayed labels. Include independent returns, a no-directional-signal volatility process, known conditional declines and a known state transition change. Test always-BUY, always-SELL, always-HOLD and inverted known-signal controls. Verify the retrospective placebo failure in section 3. Include boundary cases in which only one necessary condition fails. Estimate false promotion across the entire process.
5. Simulate feasible **joint** alternatives. At the archived row weights and fixed active dates, matching always up alone needs 4,282 / 148,364 = 2.89 pp more correct calls per scheduled origin. A +1 pp gain would still fail. As a calibration example, moving SELL precision to 55% at fixed calls and side counts by swapping missed rises for non-rises would gain about 4.51 pp and lift BUY precision to about 61.2%. Use this as a feasibility check, never as a trading rule. For power, generate data with an observable predictor of declines and run all policies prospectively. Verify simulated coverage, both precisions, recall and gains over **every** control before sizing. For probability and state claims start with reductions of 0.001 and 0.002 respectively, also satisfying their other gates. Register the shortest feasible whole-block sample achieving ≤5% false promotion and ≥80% power for the complete package, with simulation uncertainty reported. If infeasible, retain research status and publish the detectable effect.
6. Collect strictly later dates in shadow mode with no influence on user outputs. Held-out tickers in known periods test transfer only. Wait for every settlement and evaluate once. Preserve all rows, errors, manifests and decisions. Report failed and inconclusive results alongside the simple benchmarks. No further tuning on those outcomes. Claims about profitability require a separate execution and cost study.

**Engineering checks before a change ships.** Add regression cases beside the existing [benchmark](../src/tools/finance/backtest/live-config-benchmark.test.ts), [metrics](../src/tools/finance/backtest/metrics.test.ts), [tool output](../src/tools/finance/markov-distribution.tool-output.test.ts) and [parity](../research/tests/test_markov_parity.py) tests. Run `bun run typecheck`, `bun run depcruise`, `REQUIRE_PARITY=1 bun run test:unit`, `bun run test:coverage`, `bun run test:integration`, `bun run test:e2e` and the Python research suite. Re-run every affected panel, including [BTC policy floors](../src/tools/finance/backtest/btc-live-short-horizon-policy.integration.test.ts) and fixed-window BTC cells. Regenerate the [call track record](../src/tools/finance/backtest/long-history-skill.ts#L208) and guides only for a promoted policy using the matching replay. Its base rates currently describe all steps in an asset/horizon group, distinct from always-up accuracy conditional on calls.

## Reproduction

The reviewed evidence archive contains the original paired histories and 128-way outputs, both versions of this plan, scripts, checksums and instructions. Run from the repository root at `9d56f6c` with the research environment active and `E` set to the extracted archive's absolute path.

```bash
bun "$E/review_labels.ts"
bun "$E/state_review.ts" fixed
bun "$E/state_review.ts" matched
python "$E/review_checks.py"
```

The first command audits flat labels. The next two regenerate the corrected state panels. The last checks one-step alignment, the SELL placebo, coverage, state contrasts and the live-settings resampling sensitivity. See `README.md` in the archive for the original experiment commands. The research scripts are external to the checkout. The repository contains the shared source and price fixtures.
