# Markov directional study results

**Decision on 2026-12-20. Keep the existing forecasting and action policies with the endpoint-label correction.** None of the three experiments cleared the [reviewed plan](markov-directional-performance-plan.md#5-prioritized-plan). The price-only model still trails always predicting a rise. The strongest state result does not translate into better price forecasts.

## P0. Reconcile the labels and reproduce the reference

The archived `9d56f6c` run contains 148,364 forecasts across 14 instruments and nine horizons in 2021–25. The comparison with `2dbe0ed` reproduced 113,117 shared calls. The new comparison starts from `9d56f6c`. Rows use fixture closes as supplied, observed steps and the same seeded training windows. There are no skipped scheduled origins.

A rise requires the settlement price to exceed the origin price. Summing floating-point log returns changed the sign on 48 of the 132 distinct flat outcomes. Counting repeated appearances in rolling windows and 674 BTC reruns, 6,678 training labels changed across 5,719 of 149,038 fits. With original prices available, both implementations now compare endpoints. Callers with log returns alone retain the approximate sign. The change affected 2,067 probabilities, 2,067 sets of interval endpoints and 186 recommendations.

| Row-weighted measure | Archived | Corrected |
|---|---:|---:|
| Internal BUY or SELL | 125,417 | 125,371 |
| Correct calls | 68,603 | 68,572 |
| SELL | 24,076 | 24,146 |
| Correct SELL | 9,897 | 9,929 |
| Accuracy on calls | 54.6999% | 54.6953% |
| Always up on the same calls | 58.1141% | 58.1155% |
| All-origin binary Brier, lower is better | 0.2490720 | 0.2490773 |

The correction costs 0.0047 percentage points of accuracy. Excluding flats yields 54.7244%. The corrected forecast loses 4,288 hits against always up, exactly the difference between 14,217 unsuccessful and 9,929 successful SELL calls. SELL precision is 41.12%. The model identified 15.72% of all non-rises and 19.96% of the 14,674 drops of at least 5% (a descriptive cutoff). BUY recall was 68.82%. Calling every origin by P(up) > 0.5 scored 53.80%.

The 18-cell live-settings comparison paired 1,469 forecasts with no errors and no change in HOLD rate. Its Brier difference was +0.0000180, with the original two-sided 95% block interval [−0.0000102, +0.0000469]. The compatibility verdict was `no-harm`. The separate BTC policy checks passed at 1, 2, 3 and 14 steps. The fixed-window settings and the BTC policy test use different history rules.

### What the tool would have shown

The offline tool replay matched all 148,364 corrected internal probabilities and recommendations exactly. It used the real emission rules with a frozen clock, provided history and explicit offline market snapshots. The diagnostic weights now show zero market contribution when no anchors blended, including on abstentions. The SELL track record now credits both declines and flat closes explicitly. The active table and the two guides use only the corrected reference. Their aggregate summaries cover 5–30 steps.

| Panel | Scheduled | BUY | SELL | HOLD | Context only | Abstained | Accuracy on shown calls | Always up on those calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021–25 price only | 148,364 | 18,042 | 3,917 | 5,337 | 0 | 121,068 | 53.80% | 57.49% |
| 2026 BTC/ETH price only | 3,236 | 1,113 | 703 | 968 | 0 | 452 | 46.37% | 41.91% |
| Same dates with reconstructed markets | 3,236 | 598 | 1,309 | 956 | 0 | 373 | 45.57% | 44.36% |

All price-only stock and index-fund forecasts were withheld. User-facing accuracy on those families is unknown. The short crypto sample also trails always predicting a non-rise on both sets of shown calls. Both 2026 panels are development stress tests. Archived markets have carried quotes, resolved-market selection and lifetime volume. They cannot reconstruct live quotes and 24-hour volume exactly.

## P1. Test pooling

Each ticker and horizon receives the same total weight for decisions. Raw row-weighted accuracy is included for continuity. Each probability uses only information available at the origin. The matched frequency uses 52 mature starts for 83 closes and 30 steps. The ordinary rolling control includes the first start and has 53. BTC retains its 0.98 decay at 7 and 14 steps.

| Forecast | Equal-cell Brier | Change vs corrected | Row-weighted accuracy on internal calls | Decision |
|---|---:|---:|---:|---|
| Corrected | 0.248868 | — | 54.70% | Reference |
| Full pooling | 0.248176 | −0.000692 | 54.86% | Stock SELL rate fell 1.166 pp, beyond the 1 pp limit |
| Half pooling | 0.248378 | −0.000490 | 54.82% | Below the 0.0005 minimum improvement |
| Weight by state share | 0.248189 | −0.000678 | 54.84% | Diagnostic only |
| Matched frequency alone | 0.264178 | +0.015310 | — | Control |
| Ordinary rolling frequency | 0.263678 | +0.014810 | — | Control |
| Fixed 0.5 | 0.250000 | +0.001132 | — | Control |
| Expanding frequency | 0.247598 | −0.001270 | — | Uses extra history |

Full pooling reduced Brier in the historical panel, with a 90-day block range of [−0.001107, −0.000279]. The gain is consistent with reducing noise in small state samples. On the 27,291 rows where both models published a distribution, Brier **worsened by 0.000096**. The all-origin result provides no basis to claim improved public forecasts. A 50/50 blend of the corrected model and expanding frequency scored 0.246757 with row weights, versus 0.249077 for the model. This control uses more data than the live input window and was excluded from selection.

## P2. Test directional information

Training used only outcomes settled before each forecast year. The 2022 out-of-fold predictions initialized cutoffs. The common selective evaluation spans 96,560 scheduled rows in 2023–25. Ties use a SHA-256 hash of seed 42, ticker, horizon, date and input digest. Public comparisons fit cutoffs only on prior full outputs. The two constant comparators use each rule's own active dates.

| Internal rule | Coverage | SELL / scheduled | Hit rate | Always up | SELL precision | Extra hits / scheduled vs rolling fallback |
|---|---:|---:|---:|---:|---:|---:|
| Current action | 87.63% | 10.13% | 57.85% | 61.82% | 32.83% | +2.03 pp |
| Matched frequency | 88.75% | 8.16% | 57.73% | 61.87% | 27.48% | +1.23 pp |
| Current probability with learned cutoffs | 87.66% | 9.73% | 57.91% | 61.75% | 32.69% | +2.10 pp |
| M0, frequency and volatility | 86.53% | 33.79% | 53.49% | 62.02% | 39.07% | −1.11 pp |
| M1, add Markov residual | 86.53% | 33.80% | 53.48% | 62.02% | 39.07% | −1.10 pp |
| M2, add volatility interaction | 86.46% | 33.79% | 53.47% | 62.02% | 39.07% | −1.11 pp |

The best selective rule gained only 0.066 pp of incremental hits over the incumbent, reduced SELL precision and lowered downside recall from 8.64% to 8.26%. The classifiers missed the coverage-matching requirement on SELL rate. In the 2022 sign-only comparison M1 was right 43.92% of the time. The scorecards also include separate short and long horizons, falling trailing prices, held-out index funds and gold, staggered non-overlapping rows, 2026 stress, and accuracy versus coverage. No candidate qualified for a replacement action replay.

## P3. Test the fallback after structural breaks

All 16,614 matched one-step origins and break flags agreed with the price replay. There were 1,245 breaks including 1,013 eligible non-BTC cases. The candidates changed the matrix on each affected fit and validation split only. BTC retained its original policy.

| Three-state Brier, row-weighted | Current | Frequency on breaks | Ordinary refit on breaks | Frequency everywhere |
|---|---:|---:|---:|---:|
| All matched origins | 0.671815 | 0.666100 | 0.665987 | 0.664583 |
| Matched non-BTC breaks | 0.763593 | 0.669868 | 0.668014 | 0.669868 |
| Matched BTC breaks | 0.675128 | 0.675128 | 0.675128 | 0.679936 |
| Separate 252-close sensitivity | 0.675429 | 0.663593 | 0.664310 | 0.662071 |

The refit won the matched comparison. Its equal-cell loss change was −0.005997 [−0.007890, −0.004174] overall and −0.095318 [−0.111452, −0.078756] on eligible breaks. Unconditional frequency still scored better overall. The fixed-window sensitivity reversed the ordering of the two candidates.

On prices the refit changed 1,186 recommendations and 281 canonical outputs. Equal-cell binary Brier rose to 0.248897 and row-weighted accuracy slipped to 54.65%. Historical safeguards passed. In the reconstructed market replay the mean log-price interval score deteriorated 0.850%. The upper bounds were **2.154%, 1.931% and 1.699%** for 45, 90 and 180 days. The first exceeds the 2% limit. Both stress panels also lacked ten 90-day blocks. This is insufficient evidence of safety. The selection rule prevents substituting the runner-up after inspecting this result.

## P4. Stop before forward collection

The scorecards use 10,000 paired circular resamples of calendar days, seed 1374, fixed row weights and synchronized assets, horizons and policies. Quoted development ranges use the 5th and 95th percentiles for one claim at a time, with 90 days primary. They are exploratory. Dependence, historical tuning and selection prevent interpreting these as independent validation. All three groups failed at least one development criterion. No combined package was frozen for deployment or sent to live shadow collection.

- The 2,000-path independent-return placebo reproduced 41.18% SELL precision versus 48.91% under retrospective yearly reallocation. Matching future counts can create spurious evidence of mistiming.
- With the reference as the true conditional probability, the pooling comparison passed its probability criteria 0/100 times. At the midpoint between the reference and full pooling it passed 5/100 times. Half pooling has a small real advantage under that midpoint. A synthetic full-pooling gain of 0.001 passed 91/100 times (95% interval 83.60–95.80%). This required extrapolation beyond the two forecasts because the maximum gain between them was 0.000822. These trials preserve overlapping shock dates and choose between both variants, but condition on fixed forecasts and omit the failing action safeguards.
- In synthetic direction checks with two correlated calendars and overlapping horizons, neither independent returns nor a volatility-only process passed in 100 trials each. A strong observed predictor passed 86/100 times at 14 blocks. These fixtures use lagged negative controls and test the decision logic. They do not measure the trained classifiers' power.
- For the selected state refit, extending the initial 100 trials to 1,000 with the same seed gave 58/1,000 passes at zero true gain and 16 blocks (95% binomial interval 4.43–7.43%). At a conditional gain of 0.002 and 30 blocks, 863/1,000 passed (84.01–88.37%). These draws condition on historical fit vectors, without feeding synthetic labels into later fits. The false-pass estimate exceeds the 5% goal and the interval includes it.

There is no defensible minimum forward sample length or end-to-end false-promotion estimate for a deployable package. A future candidate would need to pass the development safeguards, a full joint simulation, then a single assessment on strictly later settled outcomes. No trading returns, execution costs or profitability were tested.

## Reproduction

Run from the repository root with Bun and the Python research environment active. Use a fresh directory for `R`. The replay reads the versioned price and market fixtures and does not fetch live markets.

```bash
set -euo pipefail
R=$(mktemp -d)
B=src/tools/finance/backtest
mkdir -p "$R/p0"
bun "$B/live-config-benchmark.ts" run corrected "$R/live-final.json"
bun "$B/direction-replay.ts" "$R/panels" plan
for f in "$R"/panels/schedule/history.*.json
do
  name=$(basename "$f" .json)
  bun "$B/long-history-skill.ts" run "${name#history.}" "$R/p0"
done
bun "$B/long-history-skill.ts" report "$R/p0"
for arm in reference pooled half share frequency refit
do
  for f in "$R"/panels/schedule/*.json
  do
    bun "$B/direction-replay.ts" "$R/panels" "$arm" "$(basename "$f" .json)"
  done
done
bun "$B/direction-states.ts" "$R/panels"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.backtest.direction_decision "$R/panels" "$R/refreshed"
```

The Python entry point produces the P1, P2, P3 and decision scorecards plus row-level classifier output. The evidence archive includes the archived comparison inputs, isolated label patch, frozen plan and manifest, per-fit traces, simulation drivers and checksums. The original study reused the unchanged BTC predictions for the two non-BTC price-only trials. All anchored panels were replayed after the diagnostic fix. For unanchored panels, the saved market weight was set to zero after verifying that every trusted-anchor count was zero. Comparing the six sets of rows before and after the reporting correction found no difference outside that field.

## Verification

The full Bun tiers passed with 6,344 unit, 491 integration and 97 end-to-end passes. The 13 cases deferred by the unit runner all passed in integration. Type checking, parity-required units and the coverage gate passed. Dependency checks recorded zero errors and 22 warnings. The Python research suite passed 851 tests with 10 convergence warnings.

The complete live tiers ran before the final reporting changes. After those changes, the 95 live tool-output checks and eight end-to-end checks for abstention and price distributions passed again. The final unit run, Python suite and scorecard regeneration also passed.
