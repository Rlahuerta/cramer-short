# Sector breadth and Markov SELL timing

20 December 2026 · [Reviewed plan](markov-sell-calibration-plan.md) · [Calibration investigation](markov-sell-calibration-investigation.md) · [Matched exposure benchmark](markov-switch-results.md) · Base `7efc604`

**Stop at P2 and retain the incumbent.** The new forecast failed 12 of 40 probability checks. Replacing the previous challenger reduced internal Brier loss, but a simple average of incumbent and long-run probabilities did better still. On shown calls the new forecast also lost to the incumbent on Brier loss. The matched policy missed always up by **3.56 percentage points internally and 4.04 on shown calls**. The decisions below are the required diagnostic replay after the stop. No product replay, prospective enrollment or live settings change followed.

## Main benchmark

| 2021–25 rule | Internal accuracy | Shown accuracy | Internal SELL precision | Shown SELL precision |
|---|---:|---:|---:|---:|
| Always up | **58.29%** | **57.94%** | — | — |
| Always non-rise | 41.71% | 42.06% | 41.71% | 42.06% |
| Incumbent | 54.90% | 54.39% | 41.13% | 39.62% |
| Previous matched challenger | 54.72% | 54.33% | 40.66% | 39.50% |
| Probability average A, ±2 | 54.91% | 54.39% | 41.12% | 39.62% |
| Size model G, ±2 | 54.76% | 53.93% | 40.74% | 38.30% |
| **Sector breadth F, ±2** | **54.72%** | **53.90%** | **40.66%** | **38.28%** |

The main sample contains 125,381 internal active decisions, including 21,959 shown. F changed 5,053 internal and 1,094 shown decisions relative to the incumbent. It got 9,814 of 24,103 internal and 1,524 of 3,945 shown SELLs correct in raw counts. Rates in the tables use the registered schedule weights. The 50% SELL precision hurdle follows from `gain vs up = active SELL share × (2 × SELL precision − 1)`.

## Why probability quality failed

| Main forecast, including fallback | Internal Brier ↓ | Shown Brier ↓ | Internal miscalibration ↓ | Shown miscalibration ↓ | Internal AUC ↑ | Shown AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent | .248529 | .246682 | .006173 | .004699 | .5207 | .5290 |
| Previous challenger | .258033 | .267137 | .014942 | .023663 | .4657 | .4734 |
| Expanding frequency | **.243232** | .247305 | **.000939** | .003863 | **.5274** | .4996 |
| A | .243874 | **.245379** | .001611 | **.003692** | .5253 | .5270 |
| G | .244620 | .247419 | .002171 | .004384 | .5232 | .5097 |
| **F** | .244869 | .247413 | .002358 | .004353 | .5219 | .5129 |

**Internal.** F improved Brier loss by .003660 against the incumbent. On the 124,435 fully supported calls, F lost by .001002 against A and by .000251 against G. Even the best assignment of F scores with future knowledge of those scores would predict a loss of 0.19 active pp against up under the ±2 limit. Those were the three failed internal checks.

**Shown.** On the 21,721 fully supported calls, adding participation improved Brier by only about .000006 against G and still lost by .002056 against A. On the full shown sample, empirical miscalibration decreased slightly vs incumbent but discrimination weakened. Brier worsened by .000731. The remaining failures include incumbent BUYs, the flat-or-higher five-step context, and comparisons after excluding 2022 and 2024 individually. All eight earlier probability checks passed.

**Selected calls.** F assigned an average non-rise probability of 48.96% to its actual internal SELLs and 51.25% to its shown SELLs. It overstated the observed rates by 8.30 and 12.97 pp respectively. Both exceed the five-point limit. A pooled calibration improvement can mask large errors on the decisions the user actually sees.

## What the decision replay adds

- The mean absolute incremental movement from G to F was 0.68 pp internally and 0.92 pp shown. Even with hindsight of every label, choosing any score within the observed row-specific distance from A could achieve at most −0.59 active pp vs up internally and +0.07 pp shown under the capped controller. This calculation measures how much the scores can change the actions. It gives the model impossible knowledge of outcomes.
- The capped F policy changed 2,112 internal and 356 shown decisions relative to G. Net raw hits changed by −38 and zero. Among shown calls, BTC contributed +14 and the two gold trusts −14. Weighting puts F slightly behind G. Every represented main family trailed always up.
- Among supported incumbent SELLs, F gained 27 raw internal hits over G. Testing F once at G's entering balance instead lost 36 hits. That internal subtotal depended on the earlier sequence of actions. On shown incumbent SELLs the corresponding totals were +30 and +44, but the improvement did not carry over to all shown calls. The registered comparison keeps the two populations separate.

The year-by-year comparison keeps the original weights and entering balances and groups by origin year. Figures are changes in active accuracy, in percentage points. The 2021 segment starts in May. The shown improvement vs G in 2023 and 2024 disappeared in 2025. Neither population beat up in any of the five years.

| Year | Internal F vs G | Internal F vs up | Shown F vs G | Shown F vs up |
|---|---:|---:|---:|---:|
| 2021 | −0.06 | −2.33 | −0.17 | −5.79 |
| 2022 | −0.02 | −2.33 | −0.01 | −8.02 |
| 2023 | −0.01 | −6.92 | +0.28 | −5.47 |
| 2024 | +0.01 | −1.98 | +0.23 | −1.96 |
| 2025 | −0.11 | −3.74 | −0.52 | −1.34 |

## Replication, uncertainty and safety

| Capped F minus comparator, active accuracy | Internal pp | Shown pp |
|---|---:|---:|
| Always up | −3.56 [−6.10, −1.12] | −4.04 [−7.35, −1.52] |
| Incumbent | −0.18 [−0.50, +0.13] | −0.49 [−1.54, +0.50] |
| G | −0.03 [−0.13, +0.05] | −0.02 [−0.29, +0.24] |

Ranges are the central 95% of 10,000 paired circular 90-calendar-day draws of joint daily totals, seed 1374. They include zero against the incumbent and G. The evidence against always up is clearer. These ranges condition on the learned paths and repeated historical exploration. The evidence also reports 45- and 180-day sensitivities. The corresponding selected-SELL error ranges are +1.35 to +16.10 pp internally and +5.50 to +20.62 pp shown.

**Volume and safety.** All 144 registered exposure comparisons passed. Gains against the incumbent per scheduled row were −0.150 pp internal and −0.073 pp shown, below the required +0.50 pp. Scheduled severe-loss recall rose slightly from 20.20% to 20.26% internally and from 1.10% to 1.17% shown. These are 2,944 vs 2,931 and 211 vs 197 raw hits on terminal losses of at least 5%. An unconstrained sign decision reached 56.69% internal accuracy while cutting severe recall to 6.97%. This is a material tradeoff.

| Active accuracy by window | Incumbent | Capped F | Penalty-only F | Always up |
|---|---:|---:|---:|---:|
| Main internal | 54.90% | 54.72% | 54.72% | 58.29% |
| Main shown | 54.39% | 53.90% | 53.89% | 57.94% |
| 2018–20 internal | 58.05% | 58.20% | 58.19% | 60.92% |
| 2018–20 shown | 54.25% | 54.32% | 54.31% | 55.07% |
| 2022 internal | 41.86% | 41.68% | 41.68% | 43.91% |
| 2022 shown | 40.73% | 39.67% | 39.67% | 47.64% |
| 2002–15 sectors | 53.69% | 54.00% | 54.04% | 56.41% |
| 2008 sectors | 46.97% | 47.80% | 47.80% | 43.94% |
| 2026 crypto internal | 46.93% | 46.24% | 46.24% | 43.00% |
| 2026 crypto shown | 46.30% | 45.69% | 45.69% | 41.88% |

Each named stress window recalculates its scheduled weights while preserving entering balances. The sector history has no shown calls. The 2026 comparisons are under-supported, with only 99 internal and 83 shown changes by capped F. The separate anchored 2026 data share the same outcomes. In 2008 and 2026, always non-rise also exceeds the reported capped model. The diagnostic report records 291 passes, 913 failures and eight unsupported comparisons across 1,212 overlapping checks. They are dependent checks of a single protocol. The P2 failure is binding.

## What changed in the experiment

**A** averages the incumbent probability of a non-rise with its expanding historical frequency. **G** adjusts A using the target's five-step return, the size and direction of the prior US sector move and interactions. **F** adds the part of sector participation unexplained by those controls. Both adjustments require a consistent sign across the full training fit and each supported quarter deletion. An unstable incremental adjustment returns G exactly. The incumbent also uses expected returns and vetoes, so an action need not agree with the sign of a probability.

The experiment kept the old BUY, SELL and HOLD opportunities and original visibility. A SELL scores when the terminal close is flat or lower. Each ticker × horizon receives one unit of weight across its full schedule. Active accuracy, SELL precision and probability loss normalize on their respective masks. Scheduled improvement divides by the full schedule, including HOLD and withheld opportunities. The shown sample overlaps the internal sample. Only gold and BTC have shown calls in the main window. Neither the two gold trusts nor overlapping horizons count as independent replications.

The capped policy tracks the cumulative difference from the incumbent's SELL count in each ticker, horizon and visibility stream, always within ±2. The penalty-only comparison retains the quadratic cost. Both use the same forecasts and settled-label cutoffs. The same-score comparison at G's entering balance isolates the effect of a current correction from an earlier change in the balance. It cannot be used as a tradable strategy.

### P0 and P1 checks

- The two original full archives contained 267 and 36 manifest entries. The portable reader verified their digests, reconstructed the 180 supported historical fits and reproduced all 736 earlier gate decisions. The original score, change and interval tables matched byte for byte.
- Using the historical eligibility masks, A changed 77 of 125,381 internal decisions and zero of 21,959 shown decisions. Even knowing all outcomes, the best capped choices with probabilities confined to A ±3 percentage points would still trail always up by 0.30 and 0.77 active percentage points. This is a feasibility calculation on the old schedule. It does not set a minimum move for the new model.
- The nine fixed sector series matched both opening and closing prices on the 4,277 overlapping historical sessions per series. The feature calculation uses the last XNYS date strictly before the origin date, excludes the target sector, and requires complete 61-session windows. An independent calculation matched all 68,137 complete ticker-date vectors out of 69,406 to within 4.6 × 10⁻¹⁴. Split dates, missing or stale observations and incomplete windows can cause fallback. Actual historical release times are unknown.
- The P1 screen passed 786 checks. The lowest main or earlier feature coverage by family and population was 98.63%. Every otherwise supported row qualified for deletion testing. Unsupported active calls retain the original probability and decision.

| Internal sample | Active | Old fit support | New feature and fit support |
|---|---:|---:|---:|
| 2018–20 | 85,161 | 83,755 | 83,755 |
| 2021–25 | 125,381 | 125,381 | 124,435 |
| 2002–15 sectors | 240,001 | 240,001 | 239,863 |
| 2026 crypto | 2,178 | 2,178 | 1,709 |

**Numerical verification.** Before sector acquisition, a synthetic fit exposed a trust-region termination at a maximum gradient of approximately 2.52 × 10⁻⁹. The attempted freeze rejected the code change. The revised solve computes the change from zero-slope loss in extended precision, preserving the objective up to an additive constant, zero start, ridge penalty, optimizer and stationarity requirement. The regression and 360 synthetic problems passed. A fresh code freeze preceded acquisition.

## Reproduction and verification

The [verification commands](markov-sell-calibration-plan.md#verification-and-release-boundary) describe the two input archives, package versions, CLI and order. The accompanying evidence README explains how to replay the stored sector receipts offline. The trial uses Python 3.12.13, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1 and exchange-calendars 4.13.4. The earlier forecasts use historically revised data. No period is a sealed holdout.

**Attempt history.** A dry run caught a bridge ordering mismatch. Training IDs must enumerate the current panel before its historical bridge. The source-change guard then rejected a freeze during the numerical correction described above. The next protocol passed P1 and both P2 runs matched. One interrupted feature verification was repeated. Decision reporting stopped when pandas supplied a read-only array to a family filter. The fix constructs a new mask and uses the existing interval columns `lo` and `hi`. Regression tests exercised both failures. The final freeze reused the identical raw bytes and produced the same fits, forecast rows, calibration tables and score bounds as before the reporting fix. No window, threshold, universe or model was changed in response to results.

**Tests and compatibility.** The 50 new regressions passed. Python passed 1,042 tests with ten warnings. Bun passed 6,352 unit, 491 integration and 97 end-to-end tests across all 13 end-to-end files. The 13 cases deferred in the unit tier all passed in integration. The first sandbox attempts blocked local test servers, temporary Git operations and two live BTC input checks. Complete reruns with the needed access passed. Type checking, Ruff checks and formatting on the eight new Python files passed. The targeted coverage test passed 444 cases and measured 25.28% on its configured files. The dependency check reported zero errors and 22 warnings.

The separate live-settings check matched all fields except the generation timestamp, with 18 cells, 1,469 paired steps, zero failed origins and zero Brier or abstention change. All 14 incumbent long-history output files matched byte for byte. That compatibility benchmark used cent-price fixtures, 5–30-step horizons and row weights. It again scored 55.6% vs 59.6% always up, which has a different denominator from this study.

All findings concern terminal direction on the archived schedule. They do not measure trading returns or costs. The historical comparison did not qualify for prospective testing.

Both final replays independently reconstructed the P1 inputs and produced byte-identical results across all 13 files per trial. A separate audit reconstructed 1,260 predictions from the coefficients across 180 family-quarter fits, checked 2,716,326 actions across three models and two controller variants, checked 90 aggregate measures, and reconciled the statuses of all P2 and decision comparisons. The [calibration code](../research/backtest/markov_calibration.py), [input builder](../research/backtest/breadth_inputs.py), [estimator](../research/backtest/breadth_study.py) and [decision checks](../research/backtest/breadth_decision.py) are confined to research.
