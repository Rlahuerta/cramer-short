# Why the Markov forecast misses declines

20 December 2026 · Development audit of `9599e5f` · [Proposed next experiment](markov-decline-plan.md)

**The model often turns bearish after prices have fallen, when large moves in either direction are common. It has little ability to identify which of those moves will be down.** In the 2021–25 replay, 79.3% of SELLs followed a five-session loss, yet 55.8% of non-rises began after five sessions that were flat or positive. Of 155 distinct sharp declines by instrument, the model was already on SELL before just 14. It was on BUY before 119.

There is a second, more specific result for the implementation. Removing the dependence of the learned transition probabilities on the previous state changed the direction of **one** of 124,507 shared active forecasts. All 2,723 strongly bearish SELLs survived. Another round of transition smoothing has a weak justification unless a new experiment shows that it changes which dates get a SELL.

**Decision.** Leave the deployed model alone. Test one source of information that can arrive before the asset's own decline. Score the timing of the change in direction directly. Require an incremental win over a version without the learned transition rows before attributing any improvement to them. No candidate tested here beat the relevant constant direction consistently.

## 1. Match the baseline to the decision

A hit means BUY and a higher close after h observations, or SELL and a flat or lower close. The peer for each active call always predicts up or always predicts non-rise on **that exact date, instrument and horizon**. HOLD is inactive. Internal includes suppressed calls. Shown uses the offline tool's original publication decision. On these replays, publication and having an action including HOLD coincided. Never treat an abstention as a successful forecast.

| Development sample | Active calls | SELLs | Correct SELLs | Accuracy | Always up | Always non-rise | SELL precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016–20 internal | 131,494 | 13,661 | 4,904 | 59.35% | 62.35% | 37.65% | 35.83% |
| 2016–20 shown | 22,886 | 4,053 | 1,789 | 52.73% | 54.97% | 45.03% | 43.97% |
| **2021–25 internal** | **125,381** | **24,130** | **9,924** | **54.90%** | **58.29%** | **41.71%** | **41.13%** |
| **2021–25 shown** | **21,959** | **3,917** | **1,553** | **54.39%** | **57.94%** | **42.06%** | **39.62%** |
| 2000–15 sectors, internal | 266,626 | 65,120 | 28,953 | 52.91% | 55.62% | 44.38% | 44.46% |
| 2026 crypto stress, internal | 2,178 | 970 | 528 | 46.93% | 43.00% | 57.00% | 54.43% |
| 2026 crypto stress, shown | 1,815 | 702 | 391 | 46.30% | 41.88% | 58.12% | 55.72% |

Counts are literal. Percentages give each ticker × horizon equal initial weight across its full schedule, then divide weighted totals on the indicated subset. This prevents a longer trading calendar from dominating and preserves the effect of abstention. The 2026 stress sample covers four short blocks. It beats up in a falling market and trails constant non-rise. The anchored rerun on those same outcomes scores 45.62% internally versus 55.32% constant non-rise. Count those outcomes once.

Only **GLD, IAU and BTC** had shown calls in the main panel. Of 148,364 scheduled rows, 27,296 had a published action including 5,337 HOLDs. The shown shortfall was 811 raw hits, 478 in the two gold funds combined and 333 in BTC. No public equity, index or sector accuracy can be inferred. GLD and IAU are closely related exposures.

**Reconciliation.** On source-precision closes, ordinary row counts give 68,589 hits vs 72,871 always up, or 54.704% vs 58.120%. Shown counts give 11,813 vs 12,624. The [earlier fixture report](markov-directional-performance-results.md) used cent-rounded prices and gave 125,371 active, 24,146 SELL and a 4,288-hit gap. Both the price precision and the weighting matter. The [longer-history study](markov-long-history-results.md) also reported 53.97% vs 57.62% when thresholding the probability on **all** opportunities. That is a different question from scoring the emitted actions.

## 2. Most of the loss comes from forecasting a minority outcome without enough lift

BUY always agrees with the up baseline. A correct SELL earns one extra hit, an incorrect one loses one. Let s be SELL share among calls, π the non-rise rate among SELLs, and d the non-rise rate among all active calls.

```text
accuracy − always up = s(2π − 1) = s(2d − 1) + 2s(π − d)
2021–25 internal     = −3.388 pp  ≈ −3.165 pp  − 0.222 pp
2021–25 shown        = −3.550 pp  ≈ −2.716 pp  − 0.834 pp
```

At a 19.10% internal SELL share, even sampling SELLs blindly in this market would lose about 3.17 percentage points. The actual precision of 41.13% is slightly **below** the 41.71% prevalence. The two-sided 90-calendar-day resampling interval for the difference is [−6.09, +4.52] pp. The accuracy gap to up is more clearly negative [−5.80, −0.98] pp. Both 45- and 180-day sensitivities also place the gap below zero. This supports a failure to overcome the imbalance. It does not establish a stable inverse signal.

- To win against up, SELL precision must exceed 50%. The odds calculation requires a SELL to be more than 1.397 times as likely on a non-rise as on a rise, using this sample's base rate. The realized likelihood ratio was about 0.976. To beat constant non-rise, BUY precision must also exceed 50%.
- On raw counts, 9,924 correct SELLs and 14,206 incorrect ones cost 4,282 net hits. Moving a wrong SELL to a missed non-rise currently called BUY gains two hits. At fixed side counts, **2,142 perfect swaps** would win by two hits, 2,141 would tie. Shown needs 406. These are arithmetic lower limits on net successful swaps. A feasible policy also makes mistakes.
- Strictly lower closes give 41.09% SELL precision. Removing IAU, VOO, VTI, QQQ and DIA still gives a −3.46 pp accuracy gap. Neither ties nor duplicate funds explain the deficit.

**Can timing beat a blind rule?** At each active origin, estimate the probability of SELL using only the preceding 252 active actions in that ticker and horizon, with one pseudo-count per side. Compare the expected hits of this randomized policy to the actual calls. Its SELL share was 20.02%, so this is an approximate exposure control. The model gained 0.10 pp [−2.28, +2.47] internally and lost 1.46 pp [−4.44, +1.06] on shown calls. Never use final yearly SELL counts to set earlier cutoffs. The [prior null experiment](markov-directional-performance-plan.md) explains how that can manufacture apparent mistiming.

## 3. The decline often starts before the SELL

The prior five sessions end at the forecast origin. Only the outcome looks forward. Recall includes missed events on HOLD. Among published opportunities, SELLs captured 12.93% of all non-rises and 12.30% of losses of at least 5%. Across the **entire** schedule, counting withheld forecasts as missed warnings, the visible SELLs covered just **2.37%** and **1.10%** respectively.

| 2021–25 internal outcome | Share starting after flat or positive five sessions | SELL recall after flat or positive | SELL recall after a loss | Overall recall |
|---|---:|---:|---:|---:|
| Flat or lower terminal close | 55.83% | 5.55% | 28.51% | 15.69% |
| Terminal loss ≥5% | 52.23% | 8.36% | 33.15% | 20.20% |

Of 14,675 terminal losses of at least 5%, 2,931 had a SELL, 9,315 a BUY and 2,429 a HOLD. The weighted shares were 20.20%, 63.36% and 16.43%. On the published schedule the corresponding SELL recall was 12.30%, falling to **1.68%** after flat or positive prior prices. Only 8.26% of incorrect internal SELLs had even a temporary 5% drop in a subsequent daily close through settlement. This check cannot see intraday lows.

### A separate test at a fixed five-session horizon

Let e be the first day with a trailing five-session loss of at least 5% after 20 scheduled sessions without that condition. Require the complete window through e+5. In 2021–25 this gave 155 episodes across 108 dates. Each column counts SELLs for the same instrument using the forecast available at the indicated time.

| Panel | Episodes | e−5, before the measured loss | e−1 | e, loss already visible | e+5 |
|---|---:|---:|---:|---:|---:|
| 2016–20 | 161 | 0 | 11 | 20 | 21 |
| 2021–25 | 155 | 14 | 32 | 37 | 43 |
| 2000–15 sectors | 268 | 50 | 88 | 103 | 100 |

Only the e−5 forecast targets e. At that origin the main panel showed 22 BUYs, two HOLDs, 131 abstentions and zero SELLs to users. Among the 37 internal SELLs at e, only 12 finished flat or lower five sessions **later**. The design selects events retrospectively, so it diagnoses lead time and cannot measure precision across all possible alerts. Related instruments can fall together.

### The model detects larger moves more reliably than their sign

| 2021–25 terminal move | After SELL | After BUY | Mean SELL minus BUY within ticker × horizon |
|---|---:|---:|---:|
| Loss ≥5% | 12.05% | 8.92% | +2.27 pp |
| Gain ≥5% | 22.50% | 13.59% | +8.08 pp |
| Either | 34.55% | 22.51% | +10.35 pp |
| Any non-rise | 41.13% | 41.85% | −1.18 pp |

The last column averages the 126 within-cell differences with at least ten calls per side. In 110 cells, large absolute moves were more frequent after SELL. In 116, large **gains** were more frequent. The analogous public loss rate was 4.18% after SELL vs 4.78% after BUY. Only two of 25 supported public cells had a higher severe loss rate after SELL. This rules out describing SELL as a verified public crash warning. Risk, sign and economic return require different tests.

## 4. Persistence and apparent conviction

| SELL at the same ticker and horizon | Raw calls | Correct | Weighted precision | Net hits vs up |
|---|---:|---:|---:|---:|
| First in an observed run | 8,085 | 3,638 | 44.95% | −809 |
| Second or later | 16,045 | 6,286 | 39.19% | −3,473 |
| Sixth or later, subset | 6,213 | 2,197 | 35.37% | −1,819 |
| P(up) ≤40%, overlaps both groups | 2,723 | 847 | 31.07% | −1,029 |

A run continues only if the previous scheduled session also said SELL. Repeats accounted for 81.1% of the raw deficit. Their precision trailed first SELLs by 5.75 pp [−9.82, −1.45] and was lower in 95 of 126 cells. Requiring consecutive **shown** SELLs yields 2,555 repeats, 37.77% precision and 623 of the 811 lost hits. However, the internal repeat penalty was just 0.28 pp in 2016–20 and 0.51 pp in the sectors. In 2026 crypto, repeats were 6.91 pp better. A universal cooldown has poor support. Simply deleting repeats still leaves first calls behind.

**Strong bearish forecasts were particularly misleading.** Mean implied non-rise probability on all SELLs was 56.03% vs 41.13% observed. At P(up) ≤40% it was 62.38% vs 31.07% [16.59, 43.87]. These calls span 417 dates. 93.70% followed recent losses and 78.91% were at horizons of at least 14 observations. In the 64 cells with at least ten such SELLs and ten other SELLs, their average precision disadvantage was still 8.74 pp. The comparable differences were −2.54 pp in 2016–20 and −4.39 pp in sectors. Shown strong SELLs scored 22.86% across 272 calls on 92 dates. This is an exploratory cut, unsuitable for selecting a rule that inverts the advice.

**Where the deficit concentrates.** The 14, 20 and 30 step group accounts for 2,217 of 4,282 net misses, with precision of 36.79% versus 44.60% at one to three steps. All five years trailed always up. Even in 2022, when 56.05% of active outcomes were non-rises, 13,054 SELLs scored just 48.00%. In 2023 the 3,841 SELLs scored 27.73%, losing 1,709 hits. The year, horizon, age and conviction groups overlap. Do not add their contributions.

## 5. What the code and the matched intervention tell us

1. [State construction](../src/tools/finance/markov-distribution.ts#L3602) classifies observed returns into three adaptive regimes. The [transition estimator](../src/tools/finance/markov-distribution/transition.ts) uses substantial shrinkage in the ordinary branch. Break defaults and conditional branches have separate behavior. Volatility, drift, state mixtures and recent price movements affect the distribution through several routes.
2. [Calibration](../src/tools/finance/markov-distribution.ts#L4290) mixes the last up-to-120 daily signs with an h-step gain estimate conditioned on the **origin** state or mixture. The latter already targets h steps, so the use of state weights at time zero is intentional. The [floor](../src/tools/finance/markov-distribution.ts#L4374) can lift overly low rise probabilities. Changing the transition matrix alone leaves substantial price-history dependence in place.
3. [Action selection](../src/tools/finance/markov-distribution.ts#L2744) integrates the distribution for expected return and compares it with volatility-scaled thresholds. The ordinary scales are 0.08 for BUY and 0.06 for SELL, with minima and a common multiplier. A short crypto scenario rule, vetoes, reruns and publication checks can intervene. Mean return and probability of a positive sign are distinct targets. In this sample all internal SELLs also had P(up) below 50%. A pure sign cutoff on fixed active dates scored just 54.87%.

**Intervention.** Compare P to [T0](../src/tools/finance/markov-distribution/transition.ts#L129), which replaces each learned row of T with the same weighted next-state distribution, recomputing affected validation splits and reruns. This preserves the selected transition marginal. It leaves break defaults, the hidden-state model and state-conditioned gain calculations in place. It tests one mechanism, not the removal of all Markov structure.

| 2021–25 | P active | T0 active | Both active | Opposite directions on shared calls | P accuracy | T0 accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Internal | 125,381 | 125,391 | 124,507 | **1** | 54.901% | 54.923% |
| Shown | 21,959 | 21,967 | 21,560 | **0** | 54.394% | 54.399% |

Accuracy here uses each policy's active set. Of 1,759 internal recommendation changes, 874 were active only under P and 884 only under T0. Mean absolute change in P(up) on P's calls was 0.083 percentage points. **All 2,723** P SELLs with P(up) ≤40% remained SELLs under T0. The evidence points to the common forecast components. A specific allocation of blame among them would require further controlled interventions.

**Ranking.** AUC asks how often a non-rise gets a higher downside score than a rise, with half credit for ties. Pooled internal AUC of 1−P was .5207. A frozen pre-period frequency, constant within every ticker and horizon, reached .5306. Within each cell, P averaged .5010, T0 .5010, the bearish contrast T0−P .5004, and the frozen frequency .5000. Just 65 of 126 cells exceeded .5 for P. The public P average was .5107 in 25 cells. These comparisons are descriptive. A later score can contain an earlier outcome even with correctly ordered forecasts. The sequential hit test is more informative for deployment.

**Trace cross-check.** The earlier cent-price fit trace matched its own 148,364 archived rows. The initial expected-return, pre-veto and final SELL sets were identical, using the final traced fit. Excluding 674 reruns, all 2,724 strong fixture SELLs already favored non-rise in the raw curve and in the calibration target. Average non-rise estimates were 62.06% raw, 68.11% at the calibration target, 63.31% before the floor and 62.38% final, vs 31.06% observed. The target is an input to calibration. These are measurements on a set selected by the final result, not causal estimates of removing a stage. The veto and floor do not explain the entire pattern.

## 6. A new chronological pilot failed to close the gap

I tested whether the path into a move separates continuation from a rebound. A close-only logistic model used horizon, expanding mature frequency, normalized 1/5/20-step returns, distance from a 20-session high, recent vs expanding volatility and the fraction of negative days. The bar model added close location in the range, relative volume, two return interactions and session return minus overnight return. The last feature was zero for continuous crypto. Nested models added T0 and then P−T0. No parameter grid or winner selection.

| 2021–25 rule, identical active opportunities | Internal SELL share | Internal accuracy | Shown accuracy |
|---|---:|---:|---:|
| Always up | 0% | **58.29%** | **57.94%** |
| Incumbent action | 19.10% | 54.90% | 54.39% |
| Rank by 1−P, track incumbent rate | 19.29% | 54.91% | 54.42% |
| Close only, track rate | 19.17% | 54.43% | 54.21% |
| Add range, volume and session, track rate | 19.20% | 54.45% | 54.17% |
| Add T0, track rate | 19.21% | 54.64% | 54.12% |
| Add P−T0 as well, track rate | 19.20% | 54.69% | 54.13% |
| Bar model at 50%, no rate constraint | 16.80% | 55.11% | 52.68% |

Adding the bars gained 0.025 pp [−0.162, +0.215] over closes. The transition contrast gained 0.051 pp [−0.016, +0.118] over the restricted fit. Neither gain approaches the shortfall. On 2023–25 the bar rule tracking the rate scored 57.49% vs 61.83% up. On 2018–20 it scored 57.97% vs 60.92% and on 2002–15 sectors 53.96% vs 56.41%. The 2023–25 result is part of 2021–25.

**How the pilot worked.** Each family had a pooled-horizon fit across internal active training examples, with equal cell weights, training-only scaling, unpenalized intercept and 0.005 times squared slope norm. Only labels settled before January 1 entered each fit. Expand annually from 2016 for 2018–20, freeze 2016–20 for 2021–22, expand from 2021 for 2023–25, and expand from 2000 for 2002–15. The short crypto stress used the historical BTC fit. ETH lacked a prior action history and retained its incumbent rate-tracked actions. Never train on archived market quotes.

The rate diagnostic uses each current score's percentile among up to 252 past active scores and the corresponding smoothed SELL share. At each annual boundary rescore the last 1,000 internal active rows per cell under the fit, then filter to the appropriate lane and take up to 252. Within each lane and cell, retain the current action whenever a proposed switch would take the cumulative SELL count more than two away from the incumbent. This forced 20.86% of internal bar decisions. It can hide both useful and harmful changes. The independent 50% rule also failed. Neither diagnostic is a proposed production rule.

## 7. Evidence and limits

The analysis uses the [long-history replay](../src/tools/finance/backtest/long-history-replay.ts) from the work committed in `9599e5f`, with the frozen reference manifest at `25f07c6`. The paired inputs cover 622,151 rows including the two versions of the same 3,236 stress outcomes. I checked input hashes, aligned snapshots, ordered prefixes, outcomes, settlement dates, reruns and exact closes. The new Yahoo Finance daily bars matched all 26 instrument and date-range series. Retrieval URLs and times are in the evidence. There were no missing scored bar features. Split-adjusted closes exclude dividends. Historical data revisions, selected instruments and repeated exploration prevent a clean out-of-sample claim.

All bracketed ranges are two-sided descriptive 95% percentiles of 10,000 [paired circular resamples](../research/backtest/direction_study.py#L329) of 90 calendar days, seed 1374, including empty days and preserving joint instrument and horizon outcomes. They condition on the fitted histories. Overlap, cross-asset dependence, adaptation, selection and regime changes limit inference. The 5% events, age bands and conviction cuts are diagnostics. No trading return, cost model, new product behavior or untouched confirmation period is implied.

The companion local evidence bundle contains `scope.md`, the six analysis and verification scripts, `replay.sh`, daily bars, frozen row inputs, fitted coefficients, 14 result tables and a compressed per-fit trace. See `transition.csv` for the matched intervention, `age.csv` and `event-rows.csv` for timing, `risk-within.csv` for within-cell severity, and `pilot.csv` and `paired.csv` for the trial. The [next plan](markov-decline-plan.md) records the source research, proposed experiments and stopping rules.
