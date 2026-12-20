# Matched SELL study results

20 December 2026 · [Reviewed plan](markov-gold-exposure-plan.md) · [Gold and exposure investigation](markov-gold-exposure-investigation.md) · [Previous benchmark](markov-decline-results.md) · Source checkout `94ee841` plus the files hashed in the replay protocol

**Stop at P3 and keep the incumbent.** The new rule matched SELL exposure but made too many incorrect SELL calls. On the 2021–25 shown schedule it scored **54.33%**, compared with **54.39%** for the incumbent and **57.94%** for always up. The candidate lost to always up across every represented family and every 90-day deletion. The paired ranges against the incumbent include zero. These results rule out advancing the candidate under the registered screen. No P4 product replay, prospective enrollment or live forecast change followed.

## Main benchmark

The primary estimates the probability of a flat or lower terminal close using recent prices, the incumbent's decision and interactions between them. The controller penalizes changes that increase the running difference in SELL counts. The candidate caps that difference at ±2 in each ticker, horizon and visibility group. The penalty-only comparison has an implicit limit of ±10. Always up and always non-rise receive the same active opportunities.

| 2021–25 rule | Internal accuracy | Shown accuracy | Internal SELL precision | Shown SELL precision |
|---|---:|---:|---:|---:|
| Always up | **58.29%** | **57.94%** | — | — |
| Always non-rise | 41.71% | 42.06% | 41.71% | 42.06% |
| Incumbent | 54.90% | 54.39% | 41.13% | 39.62% |
| Earlier signed S, raw | 54.31% | 58.93% | 40.29% | 52.45% |
| Earlier signed S, ±2 | 54.49% | 54.15% | 40.08% | 38.98% |
| Additive price model, ±2 | 54.85% | 54.59% | 40.99% | 40.27% |
| New primary, direct sign | 55.27% | 49.66% | 38.23% | 39.09% |
| New primary, first eligible ±2 | 54.78% | 54.67% | 40.79% | 40.50% |
| New primary, positive expected gains only ±2 | 54.81% | 54.66% | 40.85% | 40.46% |
| New primary, penalty only | 54.81% | 54.38% | 40.90% | 39.84% |
| **New primary, capped ±2** | **54.72%** | **54.33%** | **40.66%** | **39.50%** |

Each scheduled ticker × horizon has equal total weight. Accuracy is conditional on active calls. The 21,959 shown active decisions are a subset of 125,381 internal active decisions. Counts in the text are unweighted. A SELL scores for a flat or lower terminal close. Percentage points (pp) compare weighted rates. Results use forecast origins and include settlement across overlapping horizons.

| Capped candidate minus comparator | Internal active accuracy, pp | Shown active accuracy, pp |
|---|---:|---:|
| Always up | −3.57 [−6.20, −1.04] | −3.62 [−7.22, −0.93] |
| Incumbent | −0.18 [−0.59, +0.18] | −0.07 [−1.03, +0.79] |
| Earlier matched S | +0.23 [−0.16, +0.69] | +0.18 [−0.62, +0.94] |
| Additive price model, ±2 | −0.13 [−0.23, −0.03] | −0.26 [−0.59, +0.01] |
| First eligible, ±2 | −0.06 [−0.25, +0.13] | −0.34 [−0.82, +0.06] |

Brackets show paired 95% resampling ranges from 10,000 circular draws of 90-calendar-day blocks, seed 1374. All instruments, horizons and policies share the draws. The evidence includes 45- and 180-day sensitivities. These are conditional on repeated historical exploration and fitted forecasts. They do not measure future returns.

## Why the screen failed

**Exposure passed.** The capped policy sold 24,113 times internally versus 24,130, and 3,939 times on shown calls versus 3,917. The respective differences in SELL rate per full scheduled opportunity were −0.0049 and +0.0196 pp. Every prefix respected its limit. All 136 exposure comparisons passed. The capped candidate needed at least +0.50 pp in correct calls per scheduled row vs incumbent. It delivered **−0.152 pp internally and −0.010 pp shown**. These numbers include inactive and withheld weight in the denominator.

**Timing missed the hurdle.** The active gap against always up equals SELL share times `(2 × SELL precision − 1)`. With fewer than half of SELLs correct, matching volume cannot create a win. The following table reconciles the capped candidate's raw changes against the incumbent. A balance credit rewards reducing the running imbalance, even when a switch has nonpositive estimated gain.

| Accepted change | Internal count | Internal net correct | Shown count | Shown net correct |
|---|---:|---:|---:|---:|
| BUY → SELL, positive expected gain | 1,230 | −214 | 493 | +13 |
| BUY → SELL, credit | 1,721 | −281 | 296 | −50 |
| SELL → BUY, positive expected gain | 2,855 | +265 | 716 | +20 |
| SELL → BUY, credit | 113 | +21 | 51 | +13 |
| **Total** | **5,919** | **−209** | **1,556** | **−4** |

On shown calls, cancellations gained 33 hits and initiations cost 37. Internally the corresponding totals were +286 and −495. Replaying only positive expected changes with their own balances improved on the capped primary by 62 shown hits and 92 internal hits. Both still trailed always up. A switch subtotal omits its effect on future balances.

**New opportunities did not help.** On rows where the incumbent and S agreed, 674 shown changes cost 14 hits and 2,219 internal changes cost 103. Replaying the whole policy with these changes disabled improved results by 16 and 54 hits respectively. Adding the learned transition contrast to the capped primary changed its net by −2 shown and +19 internal hits. This diagnostic could not qualify independently.

**Probabilities deteriorated.** The primary increased Brier loss vs incumbent by .00950 internally and .02046 shown, above the allowed .001. It also worsened vs the additive model by .00066 internally and .00174 shown. The shown penalty was concentrated on incumbent SELLs, with Brier deterioration vs additive of .00921 on SELLs and .00020 on BUYs. The side-specific price interactions failed to improve either probability quality or decision value.

**Gold no longer carried the result.** On shown 2023 gold, the new capped policy made 748 SELLs and lost 130 hits versus always up. The old unguarded S gained 430 and the old matched S lost 174. Over 2021–25, the candidate gained 30 hits on shown BTC and lost 34 on shown gold vs incumbent. Equal-family weighting gave +0.13 pp versus incumbent and −4.06 pp versus always up. Removing 2023 gold origins left a −3.55 pp shown gap to always up. Even using future quarterly incumbent counts to pick the best-ranked dates produced only 57.87% shown accuracy and 57.19% internal accuracy. This last comparison uses hindsight.

## Replication, stress and large declines

| Period and population | Incumbent | Penalty only | Capped ±2 | Always up | Incumbent → capped recall of ≥5% losses |
|---|---:|---:|---:|---:|---:|
| 2021–25 internal | 54.90% | 54.81% | 54.72% | 58.29% | 20.20% → 19.87% |
| 2021–25 shown | 54.39% | 54.38% | 54.33% | 57.94% | 1.10% → 1.11% |
| 2018–20 internal | 58.05% | 57.93% | 58.19% | 60.92% | 10.22% → 10.46% |
| 2018–20 shown | 54.25% | 53.79% | 54.23% | 55.07% | 0.86% → 0.75% |
| 2022 internal | 41.86% | 42.04% | 41.81% | 43.91% | 31.90% → 32.07% |
| 2022 shown | 40.73% | 38.83% | 40.05% | 47.64% | 1.35% → 1.36% |
| 2002–15 sectors | 53.69% | 53.94% | 53.79% | 56.41% | 33.81% → 34.31% |
| 2008 sectors | 46.97% | 48.28% | 47.64% | 43.94% | 47.38% → 48.59% |
| 2026 crypto internal | 46.93% | 45.74% | 47.43% | 43.00% | 42.25% → 39.62% |
| 2026 crypto shown | 46.30% | 45.53% | 47.05% | 41.88% | 30.98% → 28.35% |

Severe recall divides correctly flagged losses by **all scheduled** terminal losses ≥5%, including unavailable calls. In 2021–25, capped decisions caught 2,884 of 14,675 such losses internally versus 2,931. Shown decisions caught 198 versus 197. Where the close was flat or higher over the preceding five steps, shown non-rise recall rose from 3.04% to 8.73%, but SELLs rose from 561 to 1,279 and accuracy declined. The 2026 stress improved directional accuracy with the cap while missing more severe losses. In Q1 the crypto fit used only BTC history. From Q2, the first 237 settled ETH training rows across 74 dates carried 5/14 of training mass under equal ticker × horizon weighting.

Each named period has separate cell weights. Nested 2022 and 2008 slices preserve their entering balances. The sector panel had no published opportunities. None of the controls can replace the predeclared candidate. The historical screen recorded 241 passes and 495 failures across 736 overlapping comparisons, including many correlated influence tests. The failure count is not a count of independent experiments.

## What changed

- [Study and replay](../research/backtest/switch_study.py) verifies the archive, reconstructs the source schedule, calculates upper bounds and fits the four nested models on the same mature observations. It writes one ordered action stream. Decisions use the incumbent's original visibility, with a separate running balance for each ticker, horizon and visibility group. A HOLD never spends a slot. No new direction is substituted into live output.
- [Historical screen](../research/backtest/switch_decision.py) compares original and candidate calls on the same active masks, records switches, checks every ledger and separates agreement, timing and credit effects. It reports uncertainty by resampling whole calendar days together. Family exposure is an arithmetic check independent of the number of blocks with SELLs. The 2018–20 gold incumbent had only nine such blocks. The repeat performance requirement is pooled.
- [Study regressions](../research/tests/test_switch_study.py) and [decision regressions](../research/tests/test_switch_decision.py) include archive corruption, UTC settlement equality, absence of support, solver failure, brute-force verification of the hindsight bound through five calls, visibility separation, action and credit traces, fallback, exposure, severe losses, temporal concentration, support and reproducibility. A reporting regression caught HOLDs counted in the incumbent BUY breakdown because both carry a zero SELL bit. Both side breakdowns now require active calls.

### Feasibility and coverage

The archive has 622,151 rows and 41 source identifiers. Preflight produced 786 records, 747 passing checks and 39 diagnostics. The hindsight bound restricted to S or incumbent was −99 net internal hits versus always up in 2018–20. Permitting either sign on eligible calls raised that upper bound to +4,550, including forced fallback. The analogous main ceilings were +9,330 internal and +1,839 shown. These maxima optimize individual objectives with knowledge of future outcomes. They cannot establish a joint or attainable forecast result.

The new fits use 36 calendar months ending at each UTC quarter boundary, and only targets settled strictly before it. Coverage is based on unique session dates. In 2018 Q1 and Q2, crypto had only two and five earlier SELL dates. The incumbent was retained on 1,406 active calls, including 980 shown. They remain in the score and are excluded from claims about new information. All 125,381 main active calls qualified. Anchored 2026 crypto forecasts were preserved separately because they share outcomes with the unanchored stress.

### Numerical audit and attempted runs

1. An initial freeze detected a code change during the BUY-mask repair and rejected the run before scoring.
2. The next protocol passed preflight. Both scoring attempts stopped on the same 2012 Q1 sector state fit with 51,304 training rows. No policy comparison came from those incomplete runs. The L-BFGS-B line search reported `ABNORMAL:` near the optimum. The maximum absolute gradient was 2.52 × 10⁻⁹. A Newton step changed the calculated loss by roughly 5.6 × 10⁻¹⁶, at the limit of numerical precision.
3. Before rerunning, the protocol recorded a narrow numerical amendment. Only this termination triggers a fresh trust-region solve from zero with the analytic Hessian and identical weighted standardized ridge objective. It must succeed and the recomputed maximum absolute gradient must be below 10⁻⁹. Unresolved failures still abort. A pair of new tests checks equivalence and refusal of an unconverged result. The revised eligibility and ceiling tables matched the preceding freeze byte for byte.

### Verification

Both completed replays were byte-identical across the eight outputs, including fit logs, actions, scores, changes, intervals and verdict. Of 182 family quarters, 180 qualified for fitting. Only the January 2012 state fit required the second solver, which reached a maximum absolute gradient of 1.22 × 10⁻¹¹. An independent audit reconstructed the training IDs and digests, checked 30,952 probabilities, replayed 1,810,884 actions with scalar rules, and matched 240 aggregate measures and 180 interval centers.

The incumbent live-settings comparison reproduced 18 cells and 1,469 paired steps with zero errors and zero change in Brier or HOLD rate. Every field except the generation timestamp matched. All 14 long-history ticker files were byte-identical. That separate compatibility report uses cent fixtures, 5–30-step horizons and row weights, and scored 55.6% against 59.6% always up. It measures the unchanged production implementation.

**Test results.** Python passed 992 tests with ten warnings, including 75 passing new regressions. Bun passed 6,352 unit, 491 integration and 97 end-to-end tests. All 13 deferred unit cases passed in integration. Typechecking, Ruff checks on the four new Python files and the targeted coverage gate passed. Coverage was 25.28% on the selected TypeScript files. Dependency checks reported zero errors and 22 warnings.

The initial sandbox blocked local test servers, temporary Git operations and two live BTC price fetches. The reruns with the required access passed. The combined Bun command received SIGTERM while running the ninth end-to-end file. The remaining five files, including the interrupted one, were run in isolated processes with the project settings. All 13 end-to-end file summaries were checked, with 97 completed cases and no failures or skips.

## Reproduce the study

Use the repository with these study files and plan bytes in place, the research environment and [decline dependencies](../research/pyproject.toml). Set `B` to the absolute path of the extracted full `decline-replay.zip` from the prior study, and `OUT` to a writable evidence parent. The earlier compact results archive lacks the per-origin inputs. No download is used for the replay.

```bash
set -euo pipefail
export PYTHONPATH="$PWD${CALENDAR_DIR:+:$CALENDAR_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d "$OUT/switch.XXXXXXXX")
python -m research.backtest.switch_study freeze "$B" "$R"
for trial in first second; do
  python -m research.backtest.switch_study score "$B" "$R" "$trial"
  python -m research.backtest.switch_decision "$R" "$trial"
done
for file in fits.json actions.csv.gz input.json hashes.json scores.csv changes.csv intervals.csv decision.json; do
  cmp "$R/first/$file" "$R/second/$file"
done
python -m pytest -q research/tests/test_switch_study.py research/tests/test_switch_decision.py
```

See the [verification commands](markov-gold-exposure-plan.md#p33--implementation-and-verification-commands) for full test and compatibility checks. The protocol records the source revision, exact file hashes, package versions and absolute input path. Comparisons above are between two trials under one freeze. Moving the archive or changing source requires a fresh freeze. Historical inputs were repeatedly examined and can be revised by data providers. Results measure terminal signs under a fixed publication mask, with no estimate of realized trading returns or costs.
