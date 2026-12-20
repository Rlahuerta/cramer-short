# Long-history Markov development results

20 December 2026 · [Reviewed plan](markov-long-history-plan.md#6-recommended-implementation-order) · Reference `25f07c6`

**Decision — stop at P2.** Keep the incumbent. The correction improved on the incumbent on published opportunities in 2021–25, but lost to the one-year rate, the multi-window average and a matched model without the extra transition feature. On 2018–20 published opportunities it also lost to the incumbent. The 2022 all-origin loss breached the stress limit. No production probabilities, curves, recommendations or track records were replaced.

## P0. Price precision and replay identity

The [research export](../scripts/build-backtest-prices-long.ts) preserved numerical closes alongside the original cent fixtures. All 26 instrument and date-range series matched the frozen quotes when rounded. The 15 main histories also matched the prior floating-point archive exactly. We checked dates against exchange sessions or consecutive UTC days and reconciled the overlapping crypto series. The session close is known. The first time each historical price vintage was available is unknown. Historical splits, instrument selection and repeated use of these dates limit the interpretation to retrospective development.

The [replay](../src/tools/finance/backtest/long-history-replay.ts) indexes the extended prefix separately and still passes the original W closes to the model. The observed-step target is a strict close increase, with ties counted as non-rises. Forecast keys include the panel, instrument, horizon, session, settlement, data version, short snapshot and ordered prefix digest. The anchored crypto proxy is disabled for the correction, including dates with zero markets. It shares outcomes with the price-only stress panel.

Every original date, target, W-price snapshot, recommendation, emission and rerun matched in the fixture replay. The probability tolerance was 10⁻¹². The same 622,151 keys were then rerun at source precision. Rebuilding the incumbent and labels together changed the following counts. Visibility changes count both entries and exits. Recommendation changes include withheld rows.

| Schedule | Rows | Changed targets | Changed internal recommendations | Changed distribution visibility | Public at source precision |
|---|---:|---:|---:|---:|---:|
| 2016–20 | 148,841 | 179 | 1,496 | 7 | 27,273 |
| 2021–25 | 148,364 | 7 | 189 | 0 | 27,296 |
| 2000–15 sectors | 318,474 | 600 | 11,278 | 0 | 0 |
| 2026 crypto | 3,236 | 0 | 0 | 1 | 2,783 |
| 2026 reconstructed markets | 3,236 | 0 | 63 | 0 | 2,863 |

**Existing benchmark.** The independent [long-history benchmark](../src/tools/finance/backtest/long-history-skill.ts) reproduced all 14 original output files byte for byte. Across nine horizons, 68,572 of 125,371 active calls were correct, **54.70% versus 58.12% always up** on those same calls. SELL precision was 41.12%. The row-weighted Brier over all 148,364 forecasts was .249077. The earlier pooled-gain replay scored .248392 under that weighting. On the benchmark's separate 5–30-step summary, 98,564 forecasts had 90.6%, 95.2% and 99.0% central interval coverage. The 18-cell live-settings comparison paired 1,469 forecasts with no errors and zero change in Brier or HOLD rate.

## P1. Matched comparisons

The main table uses source precision throughout, including the incumbent inputs, target and publication decision. Each ticker × horizon receives equal weight over the named schedule. Publication masks retain those row weights and include HOLD. P is the incumbent. B is frozen before the panel, L expands from the historical start, F1 uses one year and A averages the one-, three-, five-year and all-history rates. C1 is the proposed correction. The guarded version falls back to P when it fails a pre-transform check. Lower binary Brier is better.

| Schedule | P | Frozen B | L | F1 | A | Raw C1 | Guarded C1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018–20 all | .249804 | .240005 | .238398 | .244722 | .238786 | .240435 | .242436 |
| 2018–20 public | .250217 | .252071 | .250294 | .255273 | .250442 | .252616 | .251783 |
| 2021–25 all | .248861 | .244452 | .244435 | .248435 | .244880 | .249585 | .250248 |
| 2021–25 public | .247378 | .248911 | .247749 | .242987 | .243607 | .245973 | .245395 |
| 2023–25 all | .245514 | .236297 | .236639 | .243687 | .237447 | .240977 | .241160 |
| 2023–25 public | .241494 | .247122 | .245396 | .235395 | .238740 | .242128 | .240404 |
| 2022 all | .260762 | .272979 | .271779 | .266250 | .271340 | .282556 | .283835 |
| 2022 public | .260493 | .253223 | .253190 | .258952 | .254962 | .255743 | .257794 |

The frozen 2016–20 fit covered 2021 and 2022. The 2023–25 fits used the expanding main panel from 2021 and only labels settled before January 1 each year. The 2022 and 2023–25 breakdowns overlap the full 2021–25 result. On all 2021–25 opportunities, L improved on B by only .000017. On published opportunities F1 beat guarded C1 by .002408. The [screen](../research/backtest/long_history_decision.py) requires a .0005 improvement over P and strict wins over all mandatory rivals on both populations in all three primary comparisons.

## P2. What the learned transition rows contributed

The intervention replaces each learned row of T with πT. π weights the selected transition origins, excluding the terminal state and prior counts. The [sample](../src/tools/finance/markov-distribution/transition.ts) preserves the selected environment and decay. Short-history and break defaults stay fixed. Each validation split and BTC rerun uses its own training inputs. The raw comparison includes induced changes in drift, variance and validation. It leaves the HMM and state-conditioned gain estimates in place.

An independent audit checked 621,810 fits and 5,074,739 validation splits over 618,915 price-only origins. All replacements preserved the selected marginal and row sums to within 4.5 × 10⁻¹⁶. The audit checked that all 410,407 sticky break matrices stayed unchanged. The separate 3,236 anchored origins used incumbent fallback.

The [nested fit](../research/backtest/long_history.py) starts with C0, a signed correction to A using recent frequency and volatility. C0* adds the signed difference T0−A. C1 adds the part of P−T0 left after projecting onto the controls on training data. A validation-only change cannot activate it. Both models revert to P under the common mask if either is ineligible.

| 2021–25 | P | T0 | C0 | C0* | C1 | C0* common | C1 common |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | .248861 | .248853 | .245937 | .249572 | .249585 | .250234 | .250247 |
| Public | .247378 | .247368 | .244777 | .245962 | .245973 | .245377 | .245396 |

The largest loss in this sequence came from adding T0−A to C0. The final transition feature changed the score much less. Its training residual RMS ranged from .00173 to .00192 for the five forecast years. Its fitted coefficient was 1 for 2021–23, .8502 for 2024 and 0 for 2025. Even when the slope hit its upper bound, the forecast change was small. The common-mask comparison removes any gain from unequal fallback. Neither comparison supports a reliable incremental benefit.

Of 148,364 opportunities in 2021–25, the C1 precheck accepted 117,231. The existing base-rate floor excluded 30,459 and BTC reruns excluded 674. These are offline checks. The experiment stopped before transforming any price distribution or testing post-transform decisions. In 2022 the guarded all-origin Brier exceeded the incumbent by .023073 against a maximum permitted deterioration of .001. The improvement on that year's public subset cannot override this failure.

## What blocked promotion

All six primary schedule and population pairs failed at least one required comparison. Guarded C1 minus P on 2021–25 published dates was −.001983 with a 90-day paired interval of [−.005937, +.001871]. The 45- and 180-day intervals also crossed zero. On all dates, guarded C1 minus A was +.005368 [+.002085, +.008930]. The common-mask C1 minus C0* difference was +.000013 [−.000026, +.000056] on all dates and +.000019 [−.000028, +.000071] on published dates. These are exploratory 95% resampling intervals conditional on the fitted forecasts.

**Direction.** Classifying every 2021–25 probability as a rise above .5 gave 53.97% correct for P, 56.09% for guarded C1, 57.30% for L and 57.62% for always up under the source-precision cell weights. Guarded C1 called non-rise on only 4.53% of opportunities with 33.08% precision. It improved this sign score by predicting more rises. No change to actionable BUY or SELL rules was tested.

**Stress and coverage.** In 2008, guarded C1 scored .262900 versus P at .260117, another stress failure. On 2002–15 combined it scored .249956 versus .253159 for P and .247059 for A. All sector distributions were withheld. For the 2000–02 unfitted check A scored .253809 versus P at .260104. The four-block crypto price-only stress scored .254162 versus .254283 on all origins and .254439 versus .253817 on published dates. The anchored comparison reproduced P exactly.

**Eligibility.** Removing dependence on the learned transition rows changed distribution visibility on 227 of the 148,364 recent opportunities. The public comparison always uses the original 27,296 opportunities. On the common eligibility mask the increment changed 87,540 probability forecasts overall. The experiment exercised the candidate and still failed. There was no P3 transformation, prospective collection, trading simulation or change to the published track record.

## Verification

The final runs passed 6,352 Bun unit tests with parity required, 491 integration tests, 97 end-to-end tests and 874 Python tests. All 13 cases deferred by the unit tier passed by name in integration. The 444-test targeted coverage gate passed at 25.28% line coverage. Type checking and dependency checks passed with 22 dependency warnings and no errors. Python reported 10 convergence and fallback warnings. The first sandboxed runs blocked local sockets, temporary Git operations or live BTC history. The full affected tiers were rerun with the required access.

The added regression cases cover input precision, dated snapshots, label settlement, per-window rates, masked scoring, transition origins and decay, split and rerun behavior, redundant versus genuine signals, chronological transfer, fallback and decision failures. The offline source-precision test does not prove a future directional edge or profitability.

## Reproduction

Use the repository with these changes and the cramer-research environment. The calendar check also needs `exchange-calendars==4.13.4`. The evidence bundle includes the original evidence directory and three full-precision input files. Set `E` to that directory, `D` to its sibling directory containing `main.json`, `sector.json` and `crypto.json`, and `R` to a fresh absolute output directory. In a checkout at a different revision or after an input change start a fresh run. The same run can resume completed chunks of 1,024 origins.

```bash
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B=src/tools/finance/backtest
mkdir -p "$R/reference" "$R/marginal"
cp "$D"/{main,sector,crypto}.json "$R/"
python -m research.backtest.long_history_inputs "$E" "$R"
python -m research.backtest.long_history_study "$E" "$R" archive
for path in "$R"/inputs/*.json
do
  bun "$B/long-history-replay.ts" "$R" reference "$(basename "$path" .json)"
done
python -m research.backtest.long_history_study "$E" "$R" reference
for path in "$R"/inputs/source.*.json
do
  bun "$B/long-history-replay.ts" "$R" marginal "$(basename "$path" .json)"
done
python -m research.backtest.long_history_decision "$E" "$R"
bun "$B/live-config-benchmark.ts" run corrected "$R/live.json"
mkdir -p "$R/skill"
for path in "$R"/inputs/fixture.history.*.json
do
  name=$(basename "$path" .json)
  bun "$B/long-history-skill.ts" run "${name##*.}" "$R/skill"
done
bun "$B/long-history-skill.ts" report "$R/skill"
```

The replay jobs within each loop are independent. `archive-controls.csv` reconstructs the historical baselines. `reference-controls.csv` separates fixture precision, mixed precision and a full rebuild from source closes. The transition experiment uses the full rebuild. `scores.csv` includes the primary and stress decisions, available subsets, family transfer and staggered offsets. `diagnostics.csv` includes sign accuracy, calibration, resolution and clipped log loss. `intervals.csv` uses 10,000 paired, circular calendar resamples with seed 1374 and 45/90/180-day blocks. `decision.json` includes the first and all subsequent failures, fit diagnostics and eligibility counts. The replay stores matrix traces separately for each batch.

To investigate vendor revisions, fetch new snapshots into a separate directory `NEW` and repeat the identity checks. Do not mix them into the frozen study.

```bash
bun scripts/build-backtest-prices-long.ts "$NEW/main.json" 2011-01-01 2025-12-31 SPY,AAPL,TSLA,GLD,QQQ,BTC-USD,VOO,DIA,VTI,IAU,MSFT,NVDA,GOOGL,AMZN,ETH-USD --source-precision
bun scripts/build-backtest-prices-long.ts "$NEW/sector.json" 1999-01-01 2015-12-31 XLF,XLK,XLE,XLV,XLI,XLP,XLY,XLU,XLB --source-precision
bun scripts/build-backtest-prices-long.ts "$NEW/crypto.json" 2025-06-01 2026-11-25 BTC-USD,ETH-USD --source-precision
```
