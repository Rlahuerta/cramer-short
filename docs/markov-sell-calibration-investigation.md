# Why SELL precision stayed below 41% and calibration worsened

20 December 2026 · Source `7efc604` · [Matched benchmark](markov-switch-results.md) · [Next experiment](markov-sell-calibration-plan.md)

**Keep the incumbent.** The challenger inherited most of its incorrect SELLs. Even perfect results on every new SELL would leave it behind always up on both weighted schedules. The probability model made a different mistake. It learned relationships from a few market episodes and applied them in quarters when they reversed. This was especially costly on internal BUY opportunities in 2022 and on shown gold in 2024. The running exposure limit restricted when the model could act, but it never entered the probability calculation.

The main implication is to test **whether a forecast carries enough reliable information to support the required number and timing of SELLs** before spending another round on thresholds. A better probability score alone can coexist with worse directional decisions.

## What was measured

I reconstructed the archived opportunities, fit logs and actions from the two full replay archives, without fetching prices or changing the product. I checked manifests, ordered keys, settlement signs and all seven panel/population totals. Active counts, SELL counts, precision, accuracy and Brier differences reproduce the prior report to absolute tolerance 1e−13. All 180 supported family-quarter primary fits reproduce the saved probabilities to 3e−14. A second run from the frozen files reproduced all 19 tables and the chart byte for byte. Two early unsupported crypto fits fall back to the incumbent. The new refits and deletions below are exploratory. The archive uses session dates for reporting and UTC instants for fitting.

- `D = 1` means the terminal close is flat or lower. A SELL scores when `D = 1`. The incumbent also uses expected returns and vetoes, so an action and the sign of a probability can differ. The [live decision](../src/tools/finance/markov-distribution.ts#L2800) and the [research challenger](../research/backtest/switch_study.py#L757) are different objects. No change in the live Markov transition matrix is implicated by this comparison.
- `P = 1 − p` is the incumbent non-rise probability, `L` denotes the archived expanding **rise** frequency, `q` the short matched **rise** frequency and `r` the new non-rise probability. Scores precede the controller. An active row has an incumbent BUY or SELL. “Shown” preserves its original publication mask.
- Each row gets `w = 1 / scheduled rows in its ticker × horizon`, including inactive rows in that divisor. Normalize on the relevant subset for active scores and precision. Counts and raw net hits are unweighted. Both lanes use the same decisions. The 21,959 shown active calls are part of 125,381 internal calls from May 2021 through December 2025. Only gold and BTC are represented on the shown side. Overlapping horizons and the two gold trusts share much of their information.
- All periods have been examined repeatedly. The [earlier controls](markov-decline-investigation.md#5-what-the-code-and-the-matched-intervention-tell-us), [long-history study](markov-long-history-results.md) and [gold study](markov-gold-exposure-investigation.md) helped choose these questions. None of the comparisons below is a fresh validation or a return estimate.

| Active main sample | Internal | Shown |
|---|---:|---:|
| Unconditional non-rise rate | 41.71% | 42.06% |
| Incumbent SELL precision | 41.13% | 39.62% |
| Capped challenger SELL precision | **40.66%** | **39.50%** |
| Challenger SELL share | 19.09% | 17.23% |
| Correct SELLs / SELLs, raw | 9,811 / 24,113 | 1,562 / 3,939 |
| Directional accuracy, challenger / incumbent / always up | 54.72 / 54.90 / **58.29%** | 54.33 / 54.39 / **57.94%** |

## 1. Most of the loss comes from incumbent SELLs that survived

On identical calls, the gain over always up is `SELL share × (2 × SELL precision − 1)`. A call set below 50% loses for **any** positive share. At the observed volumes, clearing the old +0.50 percentage point (pp) scheduled improvement over the incumbent alone would require 42.67% internal and 49.50% shown precision. Always up is a higher hurdle in both.

| Why the capped rule sold | Internal calls | Precision | Net hits vs up | Shown calls | Precision | Net hits vs up |
|---|---:|---:|---:|---:|---:|---:|
| Kept incumbent SELL without proposing cancellation | 13,570 | 35.90% | −3,808 | 1,962 | 33.48% | −632 |
| Wanted to cancel, blocked by running cap | 7,592 | 48.95% | −188 | 1,188 | 44.74% | −146 |
| Added SELL with positive predicted gain | 1,230 | 41.03% | −214 | 493 | 51.91% | +13 |
| Added SELL to reduce the count imbalance | 1,721 | 41.15% | −281 | 296 | 39.20% | −50 |
| **Total** | **24,113** | **40.66%** | **−4,491** | **3,939** | **39.50%** | **−815** |

The rule [compares a change in predicted hits with a balance cost](../research/backtest/switch_study.py#L849). A cancellation may pay a penalty even when it would improve expected hits. A credit can pay for a new SELL below 50%. The blocked cancellations actually did better than the unchallenged SELLs. Removing the cap alone is poorly supported. The previously tested direct probability sign achieved just 38.23% and 39.09% precision.

**Generous repair bound.** Fix the 21,162 and 3,150 retained SELLs and their outcomes. Give every added SELL a hit, preserving its weight. Maximum precision becomes **47.6849% and 49.7486%**, still −0.884 and −0.087 active pp from up. The raw margins are −1,045 and **+11** hits. Using raw counts changes the shown conclusion. This bound only applies with retained decisions and new SELL mass fixed. A viable replacement must also improve the retained set.

**Persistence matters.** Repeated incumbent SELLs retained by the challenger account for 62.09% and 58.84% of its SELL weight and cost 3,309 and 610 raw hits. Their precision was 38.98% and 36.92%. First SELLs were also weak at 44.47% and 39.96%. Repetition uses the previous scheduled decision within the original ticker and horizon. One-step precision was 47.11% and 49.42%, falling to 34.73% and 27.27% at 30 steps. A cooldown would change exposure and cannot by itself establish better timing.

## 2. Forecasts and the timing constraint conflict

A ledger tracks cumulative candidate minus incumbent SELLs for one ticker, horizon and original visibility stratum. It starts at zero and must stay in [−2, 2] after every action. Of actual SELL weight, **81.71% internal and 63.94% shown had `r ≤ .50`**. The higher-scored minority did even worse, with precision of 34.71% and 35.53%.

I solved two finite scheduling problems on each observed score path. At balance `b` and incumbent action `i`, try `s ∈ {0,1}`. Move to `b + s − i` if allowed. Minimize `Σ s 1[r ≤ .5]` or maximize `Σ s(2r − 1)`. Keep the best value at each balance. First require the same final count as the challenger, then allow any legal ending. Weights are constant within a ledger.

| Score-only hindsight diagnostic | Internal | Shown |
|---|---:|---:|
| Minimum SELL weight at or below .50, final counts only | 56.18% | 3.69% |
| Minimum with every running limit as well | **77.89%** | **57.15%** |
| Ledgers needing at least one such SELL even with free ending | 142 / 151 | 25 / 25 |
| Highest mean predicted probability on SELLs, final counts only | 51.49% | 64.30% |
| Highest mean with every running limit as well | **42.69%** | **47.58%** |
| Best predicted gain vs up, running limit with free ending | −2.79 pp | −0.83 pp |

These optima use future **scores** and schedules. They show that even a clairvoyant scheduler maximizing the model's own predicted hits would expect to lose under the cap. They are **not bounds on realized precision**. Calibration on the full sample would not guarantee calibration after this selection. The [outcome oracle](markov-switch-results.md) has positive headroom. It sees outcomes that a forecaster cannot.

Timing also underperforms a descriptive reshuffle. Uniformly scattering the same number of SELLs within ticker × horizon × visibility gives expected precision of 42.25% and 42.52%. Fixing counts also by year raises these to 49.36% and 49.90%, and fixing counts by month gives 47.49% and 46.06%. This suggests that exposure concentrated in harder years for BUYs, but the selected dates within those years were poor. Realized counts depend on earlier outcomes. Reshuffling breaks the ledger and uses hindsight, so these figures are neither valid trading controls nor randomization tests.

## 3. Calibration deteriorated and the ordering weakened

Brier loss measures mean squared probability error. To separate its components, I pooled ties and fit a weighted nondecreasing isotonic regression of `D` on the saved probability. The [CORP decomposition](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594/) gives `Brier = miscalibration − discrimination + uncertainty`. Miscalibration is the loss recovered by this **in-sample** monotone fit. Discrimination is the improvement of that fit over the observed prevalence. The fitted curve is a descriptive reference and never makes a decision. AUC measures ranking with half-credit for ties. The slope comes from a weighted logistic fit with an intercept on the logit of the forecast. This follows the complementary diagnostics in [Evaluating Probabilistic Classifiers](https://arxiv.org/abs/2301.10803).

| Main sample | Mean forecast | SD | Brier ↓ | Miscalibration ↓ | Discrimination ↑ | AUC ↑ | Slope, ideal 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Internal incumbent | 43.59% | 8.90 pp | .248529 | .006173 | .000775 | .5207 | +.183 |
| Internal primary | 41.44% | 9.31 pp | .258033 | .014942 | .000040 | .4657 | −.320 |
| Shown incumbent | 44.72% | 7.05 pp | .246682 | .004699 | .001706 | .5290 | +.276 |
| Shown primary | 46.69% | 12.43 pp | .267137 | .023663 | .000215 | .4734 | −.177 |

The empirical miscalibration term accounts for **92.3% internal and 92.7% shown** of the increase in Brier loss. This is a sample decomposition, not an estimate of achievable out-of-sample recovery. The incumbent also overstates its confidence. An intercept update cannot recover lost ordering. For example, the primary's below-25% group actually had 56.14% non-rises internally and 47.87% shown. Its 65–75% group had only 33.41% and 35.17%.

A second calculation uses the exact identity `BS = Var(D) + (mean(r) − mean(D))² + Var(r) − 2 Cov(r,D)`. Unlike the monotone projection, this requires no fitting.

| Contribution to primary minus incumbent Brier | Internal | Shown |
|---|---:|---:|
| Squared mean error | −.000346 | +.001432 |
| Forecast variance | +.000747 | +.010483 |
| Negative twice the covariance | +.009103 | +.008540 |
| **Total** | **+.009504** | **+.020455** |

The internal average moved closer to the truth while the forecasts moved the wrong way across periods. On shown calls the extra spread was just as consequential. These two decompositions describe the **same** loss and should never be added together.

### Where and when

- **Incumbent BUYs account for 96.6% internal and 87.0% shown** of the total Brier increase vs incumbent. The [prior observation](markov-switch-results.md#why-the-screen-failed) about shown SELLs concerns the much smaller **increment vs additive**. The different comparators reconcile the two findings. At horizons 14–30 the loss increase was .01701 and .03548, vs .00338 and .01129 at 1–3.
- **Internal 2022** averaged 36.30% predicted vs 56.05% realized, for +.05041 Brier vs incumbent. Removing 2022 origins changes the full gap from +.00950 to **−.00020**, and AUC to .5035. Excluding every origin-to-settlement interval touching 2022 gives −.00114. Yet SELL precision falls to **32.18%** after the origin deletion. This explains why fixing aggregate calibration and fixing SELLs require different checks.
- **Shown gold** carried 78.55% of the weight and 98.8% of the excess Brier loss. In 2023 its mean was 45.71% predicted vs 52.28% realized. In 2024 the pair was **60.50% vs 35.14%**, then 42.23% vs 28.41% in 2025. Removing gold leaves +.00114 Brier loss on shown BTC. Removing 2023 instead worsens the pooled shown deficit to +.02991. No rows were removed from the actual benchmark.
- Internal covariance of `r` and `D` is −.003113, comprising −.003033 between family-quarter averages and −.000080 within them. Shown covariance of −.002924 combines **−.005528 between and +.002604 within**. Even within ticker × horizon × quarter × incumbent side, the shown component is +.001925. Reversing the full forecast could destroy conditional information. Earlier internal AUC was .5102, sector .5077 and 2026 crypto .5309. An inverted sign has no stable justification.

### Two distinct failure mechanisms

The [quarterly fit](../research/backtest/switch_study.py#L117) uses eligible active rows from the preceding 36 months with settlement strictly before the UTC boundary. It standardizes features in training and applies [ridge logistic regression](../research/backtest/decline_study.py#L405). I replayed feature removals on the very same training IDs, weights, intercept convention and solver policy. These comparisons isolate model dependence, without establishing market causality.

| Main model or diagnostic refit | Internal Δ Brier vs P | Shown Δ Brier vs P |
|---|---:|---:|
| Full primary | +.009504 | +.020455 |
| Without side × path interactions, identical to additive | +.008847 | +.018717 |
| Without path or interactions, identical to state | +.007388 | +.015351 |
| Without expanding L | +.009236 | +.020888 |
| Without matched q | +.006761 | +.014953 |
| Without incumbent action, repeat or interactions | +.007527 | +.015645 |
| Without q, L, shared forecast, action, repeat and interactions | +.000745 | +.005455 |
| Average of primary and P | +.000443 | +.004060 |
| **Average of P and expanding non-rise frequency** | **−.004681** | **−.001232** |

**A. The model learned reversals that failed when trends continued.** The short frequency [q](../research/backtest/direction_study.py#L37) uses overlapping mature rises. A positive conditional coefficient predicts more future non-rises after more recent rises. It was positive in 16 of 18 gold fits and 13 of 19 index fits. In Q3 2024 gold, q averaged .637 vs .524 in training. The model forecast 61.87% non-rises vs 24.99% observed. In Q2 2022 index funds, q fell to .379 vs .665 in training. The model forecast 23.47% vs 63.62% observed. In both cases the coefficient stayed positive after every single-quarter deletion. Stability alone can preserve a wrong relation.

**B. Repeated SELLs amplified a recent episode.** Of 868 shown retained SELLs above .50, only 245 were correct. On the 512 repeats, mean `r` was 61.93% vs **22.14%** weighted precision. Holding that selected subset fixed, removing q raised the forecast to 62.75%, while removing action, repeat and their interactions reduced it to 49.55%. The high-confidence repeat problem has a different driver from the overall Brier gap.

Gold in Q4 2022 accounts for 330 of those 512 repeats, across only 33 dates, with **57 hits**. Of 850 gold training SELL rows, 441 came from Q3 alone and 288 of those hit. The remaining 409 supplied 134 hits. Removing every training interval touching Q3 reduced the Q4 mean forecast across **all** active gold from 57.20% to 26.46%, close to 28.15% observed. Removing Q1 instead raised it to 71.83%. The omission is a sensitivity test. Picking which quarter to omit after seeing Q4 would leak outcomes.

I repeated the deletion test across all 74 main family-quarter fits, one preceding calendar quarter at a time, refitting after removing every overlapping training interval. There were 828 nonempty deletions. The q coefficient took both signs in 36 fits. Including the original fit, the predicted side of .50 varied at least once on 26.26% of internal and 39.96% of shown active weight, rising to **91.76% and 94.41%** of high-scored retained repeats. These are unions across many perturbations, not the chance of a future flip. Scores were reevaluated on the same calls without recomputing the ledger.

**Why use an anchor as a control?** The equal average `A = (P + 1 − L) / 2` improved Brier in all seven evaluated lanes with incumbent fallback on unsupported rows. Yet its best predicted mean under the fixed-count running cap was just **48.99% internal** and 51.48% shown. Its 2026 crypto AUC was below .45 in both lanes. It is a useful diagnostic chosen after inspection. It has not earned promotion. [Ranjan and Gneiting](https://rss.onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-9868.2009.00726.x) explain how even averaging calibrated probabilities can require further calibration.

## 4. How strong is the evidence?

I recomputed ratios from paired daily totals across all tickers, horizons and policies, including empty days. These are descriptive 95% ranges from 10,000 circular 90-calendar-day block draws, seed 1374. The bundle includes 45- and 180-day sensitivities. These draws condition on the fitted paths. They cannot validate an exposure limit or account for model selection. [Boudoukh, Richardson and Whitelaw](https://www.nber.org/papers/w11841) illustrate why overlapping horizons can share so much apparent predictability.

| 2021–25 measure | Internal range | Shown range |
|---|---:|---:|
| Challenger precision | 33.16% to 47.50% | 32.29% to 47.14% |
| Precision difference vs incumbent | −1.41 to +0.56 pp | −3.03 to +2.79 pp |
| Precision difference vs unconditional rate | −6.78 to +4.33 pp | −9.16 to +4.35 pp |
| Brier difference vs incumbent | −.00096 to +.02284 | +.00452 to +.03784 |
| Forecast–outcome covariance | −.00650 to +.00044 | −.00924 to +.00315 |

The strongest conclusion is the failure to clear **50%**. The small additional precision loss relative to the incumbent is unresolved. The shown Brier deterioration persists across the three block lengths. The internal deterioration is concentrated in 2022 and the covariance ranges cross zero. The [stress report](markov-switch-results.md#replication-stress-and-large-declines) shows why improving directional accuracy while losing severe-loss recall is unacceptable.

## 5. Brainstorm and choice of experiment

Scores give a qualitative assessment of explanatory scope, mechanism, ability to explain both failures and simplicity, in that order. S, M and W mean strong, moderate and weak. These are research judgments.

| Hypothesis and reasoning | Prediction, test and falsifier | Assessment and choice |
|---|---|---|
| A. Only the base rate drifted. Deduction, simple calibration | Recentering would largely recover Brier and leave a useful ordering. Squared mean error actually **improved** internally and the AUC fell below .5. | W/S/W/S. Reject as the main explanation. Keep the low-variance average as a control. |
| B. A small number of episodes dominate the fit. Induction, combine shrinkage with training perturbations | Deleting one settled quarter often changes signal direction. Test a correction only when its direction survives all deletions. Compare against a full-fit-only ablation. Stable wrong signs in 2024 would defeat this alone. | S/S/M/M. Use as protection against unstable fits. |
| C. A move isolated to one asset differs from one shared across markets. Analogy, new information | Test whether the number of sectors moving together, conditioned on the size of their move and the target's path, improves both probability loss and timely SELLs. Fail if a size-only model does as well, or improvement depends on a single family or episode. | M/M/M/M. One new input hypothesis, low prior confidence. |
| D. The timing constraint alone ruins the edge. Deduction, change the feasible decision set | Direct sign or the penalty-only policy should already win. Both lost. Test score feasibility before attributing a result to the controller. | M/S/W/S. Keep the matched requirement and report the unconstrained counterfactual. |
| E. The model forecasts magnitude better than direction. Abduction, change the target | A separately scored severe-move probability might help where sign fails. It cannot satisfy the current sign objective. | M/M/W/M. Separate research question only if the directional trial stops. |

**Why breadth is worth one test.** [The market breadth study](https://www.sciencedirect.com/science/article/pii/S0264999319312982) relates participation to subsequent portfolio returns across equity markets. [Nagel](https://www.nber.org/papers/w17653) finds that short-term equity reversals vary with liquidity conditions. [Baur and Kuck](https://www.sciencedirect.com/science/article/pii/S1544612319301448) find that gold can respond to extreme equity losses very quickly. These motivate separating broad shocks from isolated ones and allowing family-specific effects. The evidence is indirect. A lagged nine-sector measure could arrive too late, and none of these papers establishes a BTC or GLD directional advantage at our horizons. [Christoffersen and Diebold](https://www.nber.org/papers/w10009) also explain how conditional volatility can carry sign information. The restricted comparator must absorb shock magnitude and recent target behavior.

The [previous bar experiment](markov-decline-investigation.md#6-a-new-chronological-pilot-failed-to-close-the-gap) already tried range, session and volume. The [cross-market study](markov-decline-results.md) tried lagged external pairs. The new comparison asks about **participation conditional on size**, with a fixed universe, the action and repeat bits removed from the fit, and a matched ablation. It is an attempt to falsify one new hypothesis. No result here demonstrates consistent outperformance.

## Evidence map

The accompanying `sell-calibration-evidence.zip` includes a scope note, reproducible scripts, checksums and the diagnostic figure. The study inputs are the `study/` directories of the existing full `decline-replay.zip` and `switch-evidence.zip`, extracted separately. Run `B=/path/to/decline/study R=/path/to/switch/study bash /path/to/evidence/replay.sh` in the research environment from checkout `7efc604`. No network or pickle downloads are required.

| Evidence | Contents |
|---|---|
| `sales.csv`, `inventory.csv`, `timing.csv` | Decisions, subdivisions, exact-count expectations |
| `supply.csv`, `ledgers.csv`, `ceilings.csv` | Probability maxima, low-score minima, perfect-addition thought experiment |
| `reliability.csv`, `variance.csv`, `deciles.csv`, `sensitivity.csv`, `influence.csv` | Proper scores, ranking, temporal decomposition and uncertainty |
| `ablations.csv`, `coefficients.csv`, `folds.csv`, `anchors.csv` | Same-support refits, additive allocations, training windows and diagnostic mixtures |
| `instability.csv`, `deletions.csv`, `retained.csv`, `gold_training.csv` | Quarter deletions, selected cohorts, concentrated training evidence |

For coefficient accounting, allocate the probability displacement from the intercept in proportion to each centered logit contribution, using the sigmoid derivative at zero displacement. Multiply each allocated displacement by `r + center − 2D` to reconcile squared error. The intercept contribution uses the difference from P. This accounting depends on the chosen center. The separate refits measure what happens when the other coefficients adapt. Neither establishes that deleting a predictor will improve future accuracy.
