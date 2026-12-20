# Decline forecast replay results

20 December 2026 · [Reviewed plan](markov-decline-plan.md) · [Earlier investigation](markov-decline-investigation.md) · Source checkout `9599e5f`

**Decision — stop at P3 and keep the incumbent.** The signed cross-market model beat always up by 0.99 percentage points on shown calls in 2021–25. The advantage disappeared when we held SELL exposure close to the incumbent. The result also failed on 2018–20 shown calls and on the broader internal schedule. The study found no reliable incremental improvement from the learned transition rows. No production forecast, action, publication rule or track record changed. P4 requires the historical screen to pass first.

## Main comparison

Percentages start with equal total weight per scheduled ticker × horizon. Accuracy uses active BUY and SELL calls. A SELL receives credit for a flat or lower terminal close, and a BUY for a higher one. The two constant directions face exactly the same active opportunities. Shown calls are the visible subset of internal decisions. The same candidate sign is used in both populations. Raw counts below are unweighted.

| 2021–25 rule | Internal accuracy | Shown accuracy | Internal SELL precision | Shown SELL precision |
|---|---:|---:|---:|---:|
| Always up | **58.29%** | 57.94% | — | — |
| Always non-rise | 41.71% | 42.06% | 41.71% | 42.06% |
| Incumbent action | 54.90% | 54.39% | 41.13% | 39.62% |
| C, own price history | 54.23% | 58.71% | 40.17% | 51.72% |
| V, add external shock size | 54.31% | 58.85% | 40.27% | 52.21% |
| **S, add external direction** | **54.31%** | **58.93%** | **40.29%** | **52.45%** |
| R, add the common forecast T0 | 54.23% | 58.71% | 40.08% | 51.67% |
| M, add the transition contrast | 54.17% | 58.82% | 39.97% | 51.92% |
| S, matched diagnostic | 54.49% | 54.15% | 40.08% | 38.98% |
| S, direct 50% threshold | 54.84% | 52.97% | 40.93% | 44.06% |

**How much of the apparent win is new?** S got 976 more shown calls right than the incumbent, but just 165 more than always up. V got 142 more than always up. S and V differed on 777 of 21,959 shown decisions across 17 disjoint 90-day blocks. The signed input added only 23 net hits, or **0.085 pp of weighted active accuracy**. Internally it changed 3,072 calls for six net additional hits, about 0.002 pp. C already beat always up on the main shown schedule. A 20-session older signed input scored 58.59% shown and 54.20% internal on comparable rows.

The 90-calendar-day paired 95% resampling range for S minus always up was **[−2.20, +4.43] pp** on shown calls and **[−8.00, −0.80] pp** internally. The 45- and 180-day checks agree on which ranges include zero. These retrospective intervals condition on the fitted histories and do not account for all prior experimentation.

## Why the shown result did not qualify

1. **The gain depended on gold and 2023.** S beat always up by 1.72 pp on GLD and IAU combined and lost by 1.68 pp on BTC. Those are the only three instruments with shown main-panel calls. In raw counts the two related gold funds added 270 hits and BTC lost 105. The 2023 contribution alone exceeded the overall net gain. Excluding that year, with initial weights held fixed, the gap was −1.08 pp. That exclusion is a sensitivity check, not a new selection rule.
2. **Exposure drifted.** Among shown calls, S issued 4,555 SELLs versus 3,917 for the incumbent. Relative to the full gold schedule the visible SELL rate rose from 12.10% to 15.10%, outside the allowed one-point difference. Internal SELLs across all families rose from 16.17% to 17.34% per scheduled opportunity. The matched diagnostic blocked 5,638 of 6,844 proposed visible switches, leaving 1,206 switches and 60 fewer correct calls than the incumbent. This diagnostic can suppress useful decisions as well as harmful ones. Its failure rules out claiming a win at the specified exposure.
3. **Results did not repeat.** Shown accuracy in 2018–20 fell to 51.21% vs 54.25% incumbent and 55.07% always up. Shown SELL precision fell to 39.75%. One rival, M0, also lacked the required spread of support over time in this period.
4. **Internal downside coverage deteriorated.** S issued 25,825 internal SELLs versus 24,130 for the incumbent. It identified 1,731 of 14,675 terminal losses of at least 5%, down from 2,931. Weighted recall fell from 20.20% to 11.71%. Internally, 11,273 SELL→BUY switches helped and 8,615 hurt. For BUY→SELL the corresponding counts were 9,134 and 12,449. The net was 657 fewer correct calls.

| Shown calls | Incumbent SELL share | S SELL share | S vs always up, active pp | Net correct calls vs up |
|---|---:|---:|---:|---:|
| 2021 | 15.58% | 0.56% | +0.35 | +7 |
| 2022 | 44.96% | 5.19% | −0.96 | −51 |
| 2023 | 22.09% | 61.07% | +8.27 | +335 |
| 2024 | 4.87% | 18.80% | −2.95 | −153 |
| 2025 | 3.86% | 2.85% | +0.36 | +27 |

The rank rule uses preceding settled predictions. It can lag a change in the incumbent action mix and carry scores from an earlier fit across an annual refit. The large annual shifts are observed. This study did not isolate their causes. On 5,524 shown calls the rank-based sign differed from S's own 50% decision. A rank score cannot simply replace the displayed expected-return recommendation.

## Did the extra information anticipate declines?

The main shown opportunities represented 14.81% of total scheduled weight. S gained **0.672 pp per scheduled row** vs incumbent, above the 0.50 pp minimum. Its 90-day interval was [+0.066, +1.338] pp. At matched exposure the point estimate was −0.037 pp [−0.200, +0.085]. The S minus V scheduled gain was +0.013 pp [−0.050, +0.072]. This separates an improvement over the existing action rule in this sample from any reliable advantage attributable to the outside market's direction.

- **Flat or rising prior five steps.** The context-specific control V includes both shock magnitude and its interaction with this context. On visible calls S scored 57.72% vs 57.89% for V. S increased binary Brier loss by .000324 [−.000694, +.001539] on common supported rows. Internally the difference was +.000080. Both missed the required reduction.
- **Large-loss alerts.** Across the full schedule, visible SELLs covered 1.25% of ≥5% terminal losses vs 1.10% incumbent. Only 1,229 such events had a visible active opportunity. In the fixed five-step test following 20 quiet observations, 43 of 1,790 shown active calls ended in losses ≥5%. S caught eight on 455 SELLs, V caught eight on 449, and the incumbent caught one on 296. S produced 24.67 weighted false large-loss alerts per 100 active calls vs 17.00 incumbent. A smaller decline can be a correct sign and a false large-loss alert.
- **Retrospective episodes.** At the start of the 155 selected five-step losses, S was already on SELL 25 times internally versus 14 incumbent and 26 for V. Visible S called four of 22 actionable events. This episode selection uses later dates. Only the quiet-window test defines its eligibility using information available at the origin.
- **Learned transitions.** M versus R changed 531 visible directions in 17 blocks. It gained 0.11 pp of shown active accuracy and lost 0.06 pp internally. Per scheduled row the differences were +0.016 pp [−0.038, +0.068] and −0.050 pp [−0.200, +0.069]. M also trailed S on both populations. T0 retains other state information, so this comparison concerns the learned transition contrast alone.

## Stress and fallback

| Internal evaluation | Incumbent | S | Always up | Always non-rise | Incumbent → S recall of ≥5% losses |
|---|---:|---:|---:|---:|---:|
| 2018–20 | 58.05% | 55.60% | 60.92% | 39.08% | 10.22% → 9.40% |
| 2022 | 41.86% | 44.34% | 43.91% | 56.09% | 31.90% → 8.09% |
| 2002–15 sectors | 53.69% | 53.32% | 56.41% | 43.59% | 33.81% → 29.03% |
| 2008 sectors | 46.97% | 46.28% | 43.94% | 56.06% | 47.38% → 21.78% |
| 2026 BTC/ETH | 46.93% | 49.01% | 43.00% | 57.00% | 42.25% → 28.37% |

Each named window starts with its own cell weights. Nested annual breakdowns above preserve the main window weights. The 2022 and 2008 stress windows overlap larger panels. S was usable on 54.58% of sector active weight overall and 64.27% in 2008. The 2007 sector fit lacked mature training support for the external pair. Pre-listing gaps and insufficient histories retain the incumbent. The 2026 anchored rerun stayed fixed and shares price outcomes with the price-only stress. No sector action was published.

## Implementation and verification

- [P0 and P2 replay](../research/backtest/decline_study.py) checked input and arm hashes, identities, ordered prefixes, reruns, settlements and close-derived labels for 622,151 rows across 41 source identifiers. Both populations use the same decisions. Replaying the old separate-history method confirmed 21 conflicts for P, 411 for q and 380 for L. Control SELL rates spanned 11.258 points. The old simultaneous one-point rule was infeasible.
- [P1 data](../research/backtest/decline_inputs.py) uses the declared five Yahoo Finance daily histories. Availability of the paired shocks reached 100% on the required 2018–20 and 2021–25 active subsets. UUP/TIP covers gold, UUP/QQQ covers crypto, and IEF/HYG covers equities. The prior-session lag and 60 earlier sessions are fixed. XNYS early closes and UTC crypto settlements matter. The 1,573 main BTC dates used 1,081 different US sessions, aged 27–103 hours. Observed historical availability is a retrospective approximation. The original release vintages are unknown.
- [Historical decision](../research/backtest/decline_decision.py) compares net correct calls per full schedule, active accuracy, both side precisions, non-rise and severe-loss recall, and rate changes by family. It resamples 10,000 paired, whole-calendar circular blocks at each length with seed 1374. Full-period weights preserve empty calendar days and withheld observations. No unobserved future period was opened.
- **Regression and audit.** The new tests cover mismatched inputs and protocols, timestamps, missing or constant legs, signed and unsigned interactions, training folds, ranking and ties, guards, HOLD and publication masks, fallback, exposure and unsupported comparisons. A regression test caught a discrepancy in the initial warm-up year of the price-only controls. That attempted run was discarded. The final implementation starts the main control histories in 2017 and compares both raw and guarded rates with the frozen preflight in each primary period, family and lane.
- **Independent checks.** Recomputed 270 score comparisons and checked 52,296 sampled ranking decisions against the repository's slower cutoff functions. Reconstructed 3,527,318 model probabilities from logged coefficients, checked 156 training block digests and 2,502 standardized external shocks. After adding a check that rejects a changed protocol, a fresh replay produced byte-identical predictions on all five panels and matched all nine comparison files. No candidate was selected from these checks.
- **Existing benchmarks.** The 18-cell live settings comparison on 1,469 paired steps had zero origin failures, zero Brier change and zero HOLD-rate change. Regenerating all 14 ticker files with [long-history-skill](../src/tools/finance/backtest/long-history-skill.ts) reproduced the incumbent byte for byte. Its 5–30-step report uses cent fixtures and row weighting. It scored 55.6% vs 59.6% always up, with Brier .0018 below .25. None of its 84 ticker × horizon intervals established an accuracy win. These are compatibility checks of the unchanged production implementation.

**Final test run.** All 917 Python tests passed, including 43 new regression cases. Bun passed 6,352 unit, 491 integration and 97 end-to-end cases. All 13 deferred unit cases passed in integration. Typechecking, formatting and lint checks for the new modules passed. The coverage gate passed at 25.28% on its targeted TypeScript files. Dependency checks reported zero errors and 22 warnings. The Python suite reported ten warnings.

## Reproduce

Use the repository root with the research environment and the [decline dependencies](../research/pyproject.toml). The tested calendar version was 4.13.4. Set `E` to the extracted original full study root and `A` to the new evidence directory containing `raw/`. The pinned source archive and five saved responses let the following run offline. The acquisition step reuses all five saved receipts. A new download is a new data vintage and must use a separate run.

```bash
set -euo pipefail
export PYTHONPATH="$PWD${CALENDAR_DIR:+:$CALENDAR_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d "$A/replay.XXXXXXXX")
(cd "$E" && sha256sum -c SHA256SUMS)
python -m research.backtest.decline_study freeze "$E" "$R"
cp -R "$A/raw" "$R/"
python -m research.backtest.decline_inputs "$R" --fetch
python -m research.backtest.decline_inputs "$R" --verify
python -m research.backtest.decline_study score "$E" "$R"
python -m research.backtest.decline_decision "$R"
python -m pytest -q research/tests/test_decline_*.py
```

`decision.json` records the stopping reasons. `scores.csv`, `matching.csv`, `changes.csv`, `episodes.csv` and `intervals.csv` provide the comparisons. The full evidence includes per-origin scores and cutoffs. The data are historical, split-adjusted and subject to revisions and repeated study. The dispersion of resampled results is not a trading guarantee or evidence of returns after costs.
