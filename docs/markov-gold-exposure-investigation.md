# Why gold carried the apparent directional gain

20 December 2026 · Research at `94ee841` · [Next experiment](markov-gold-exposure-plan.md) · [Previous results and definitions](markov-decline-results.md)

**Keep the incumbent.** The 2023 refit turned much more bearish. For gold, that coincided with repeated multi-session declines. The new scores also separated some better dates within those periods. The bearish shift was costly on BTC. In 2024 gold rose more often and the extra SELLs reduced accuracy. Across all shown calls, the apparent win disappears when either the gold observations from 2023 or the strongest 90-day block is left out.

**The matched failure has a separate cause.** The rule gave the first eligible switches priority and tracked the incumbent within two SELLs at every point in time for each ticker, horizon and visibility group. It ran out of room by March. From the actual starting balances it could issue at most **three** gold SELLs in April and May combined. It issued zero. The unconstrained rule issued 490, worth +216 net hits. Matching counts only at year end gives a very different result, but it requires future information.

**Do not spend the next study tuning that controller on the old proposals.** On the 2018–20 internal schedule even perfect foresight, with a choice between the two available actions at every date, falls 99 hits short of always up under the same cap. The next model must find useful opportunities where both policies agree today. No result here establishes persistent forecasting skill, profitability or a production change.

## 1. What was actually measured

The signed model **S** is a ridge logistic regression for a flat or lower terminal close. It uses own-market history **C**, external shock size **V** (C plus size and its context interaction), then adds the sign and its context interaction. For gold the shock is based on the previous eligible US session's standardized UUP and TIP moves, for BTC on UUP and QQQ. It returns P(up). Its **ranked** decision compares that probability with prior scores. S does not use a learned Markov transition contrast. [Signal definitions](../research/backtest/decline_inputs.py) · [Features, models and scoring](../research/backtest/decline_study.py#L376)

- **Always up** predicts a rise on the exact same active calls. The **incumbent** is the archived Markov-based action. HOLD and visibility are fixed. Shown calls are a subset of internal calls. These two populations overlap.
- **Net hits** count extra correct signs against always up. With `D = 1` for a flat or lower close and `s = 1` for a SELL, the contribution is `s × (2D − 1)`. A BUY contributes zero. The weighted accuracy gap is therefore SELL share × (2 × SELL precision − 1). Calling fewer SELLs at a fixed precision below 50% narrows a loss but cannot produce a win.
- **Percentages** weight each full scheduled ticker × horizon equally, then normalize on active opportunities unless stated otherwise. Raw counts ignore weights. Deletions preserve original weights before normalizing what remains. Evaluation uses the origin date, so a May call may settle in June. No dollar returns, transaction costs or position sizes enter this score.
- Rebuilt both histories from the saved hashes, checked labels against closes and reproduced S probabilities, ranks and guards on **125,381** active main rows. **21,959** were shown. The primary panel spans May 2021 to December 2025, with staggered starts. All histories have been studied repeatedly. The additional breakdowns, refits and bounds are exploratory.

| 2021–25 | Always up | Incumbent | S | Matched S | S minus up, 95% resampling range |
|---|---:|---:|---:|---:|---:|
| Shown | 57.94% | 54.39% | **58.93%** | 54.15% | +0.99 pp [−2.20, +4.43] |
| Internal | 58.29% | 54.90% | 54.31% | 54.49% | −3.98 pp [−8.00, −0.80] |

The paired ranges use 10,000 circular draws of 90-calendar-day blocks, full calendar including empty days, seed 1374. They condition on existing fits. The matched result lost **60** shown hits relative to the incumbent and **871** to always up. Internally matching improved S by 143 hits, still 4,796 short of always up. Earlier shown S accuracy was 51.21% versus 55.07% always up.

## 2. One family, one year, a few paths

| Shown origins | Gold calls | Gold S SELLs | Gold net hits | Gold matched net | BTC net hits | Combined net |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 976 | 0 | 0 | −86 | +7 | +7 |
| 2022 | 3,175 | 85 | −9 | −199 | −42 | −51 |
| 2023 | 3,284 | 1,912 | **+430** | **−174** | −95 | +335 |
| 2024 | 4,009 | 913 | −151 | −47 | −2 | −153 |
| 2025 | 4,241 | 0 | 0 | 0 | +27 | +27 |
| Total | 15,685 | 2,910 | +270 | −506 | −105 | **+165** |

Gold had **78.55% of shown active weight**. GLD and IAU each contributed nine horizons, BTC seven. Both trusts track bullion. [GLD prospectus](https://www.ssga.com/library-content/pdfs/etf/us/SPDR_GOLD_TRUST_PROSPECTUS.pdf#page=4) · [IAU investment objective](https://www.ishares.com/us/products/239561/ishares-gold-trust-etf)

Of 1,536 matched gold date × horizon pairs in 2023, the two trusts agreed on **99.74% of labels** and 96.42% of S decisions. Their forward returns correlated at 0.99992. GLD contributed +221 and IAU +209 across just 242 distinct origin dates, 164 with any S SELL. Their agreement provides little independent replication.

| Sensitivity on shown calls | Net hits | Weighted gap vs up |
|---|---:|---:|
| Original | +165 | +0.990 pp |
| Average gold and BTC families equally | +165 unchanged | +0.021 pp |
| Omit GLD / omit IAU | +25 / +35 | +0.480 / +0.558 pp |
| Omit gold origins in May 2023 | −10 | +0.113 pp |
| Omit gold origins in Q2 2023 | −85 | −0.278 pp |
| Omit all 2023 origins | −170 | −1.079 pp |
| Omit only 2023 gold origins | −265 | −1.395 pp |

Leaving out the most influential pre-aligned 90-day block, 24 April through 22 July 2023 inclusive, moves the gap to −0.258 pp. Removing every origin-to-settlement interval touching it gives −0.214 pp. These are influence diagnostics selected after inspection. The May deletion illustrates why counts and weighted percentages can disagree.

### A rising year can contain many losing horizons

GLD rose 11.76% from 3 January to 29 December 2023 in the input series. Only 49.2% of its one-step labels were flat or down. On the shown multi-horizon gold mix 52.28% were flat or down. S achieved **60.82%**, ahead of always non-rise (52.28%) as well as always up (47.72%). In May alone the one-step GLD non-rise fraction was 45.45%, yet 261 of 310 shown gold labels across both trusts and all horizons were non-rises. Of 215 SELLs, 195 were correct. That gives +175 hits from a single month of origins.

| 2023 gold | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S net | +3 | +84 | −94 | +41 | +175 | +34 | +71 | +72 | +10 | +1 | −16 | +49 |
| Matched net | −19 | +36 | −43 | 0 | 0 | −9 | −11 | −21 | +15 | −92 | −19 | −12 |

By horizon 1, 2, 3, 5, 7, 10, 14, 20 and 30, S contributed **−4, +30, +34, +68, +68, +73, +70, +32 and +59** hits. Taking every h-th underlying session at each possible offset gave positive weighted gaps in all offsets at 2, 3 and 5, but only 13 of 20 and 20 of 30 at the longest horizons. Offsets still share the same historical episode. Persistence and overlapping observations can make multiple horizons tell the same story. [Boudoukh, Richardson and Whitelaw](https://www.nber.org/papers/w11841)

Contemporary commentary linked March's rally to banking stress and lower yields, discussed renewed rate pressure in May and attributed June weakness in part to higher Treasury yields and dollar strength. October then saw a sharp rally amid geopolitical risk. These shifts make the alternating wins and losses plausible. The commentaries use different price series and were published after the events. They cannot establish what the model knew at each close. [March](https://www.gold.org/goldhub/research/gold-market-commentary-march-2023) · [May](https://www.gold.org/goldhub/research/gold-market-commentary-may-2023) · [June](https://www.gold.org/goldhub/gold-focus/2023/07/the-drivers-behind-golds-june-and-h1-performance) · [October](https://www.gold.org/goldhub/research/gold-market-commentary-october-2023)

## 3. Why the exposure jumped

Three clocks interact in [the training split](../research/backtest/decline_study.py#L393) and [the ranking code](../research/backtest/decline_study.py#L179).

1. The fit for 2021 and 2022 used mature 2016–20 data. January 2023 **discarded that training history** and switched to observations from 2021–22 only. Each subsequent January expanded from 2021. Gold training support fell from 16,089 to 4,047 active rows. The weighted training rise rate fell from 54.29% to 48.81%.
2. On identical 2023 internal gold inputs, the old fit averaged 54.13% P(up), the new fit 48.30%, and the realized weighted rate was 48.37%. The score standard deviation rose from 3.45 to 8.74 pp. The fitted non-rise intercept changed by +0.224 log-odds against +0.236 in the mean linear predictor. Standardization changed too, so this is a description, not a causal allocation to the intercept. On BTC, mean P(up) fell from 66.36% to **39.65%** against 57.77% realized. The new gold level happened to fit this year much better.
3. At each origin the SELL quota uses the incumbent fraction over the last 252 available, strictly matured active scores for that ticker and horizon. Those scores can come from older fits. On shown 2023 gold, 66.28% of this preceding history came from earlier years. The median saved cutoff was 0.5000 versus 0.4501 when the current fit rescored the preceding inputs. The mean historical quota was 34.84%, the realized S SELL rate 58.20%, and the incumbent rate about 22.5%. A trailing quantile does not ensure a future fraction. In 2025 the quota was zero on 3,295 of 4,241 shown gold calls. No S SELLs were made.

### Hold one choice fixed and replay the rest

All other inputs, masks and settlement rules remain fixed. Net hits compare with always up. Prior inputs rescored by today's model can include its own training examples. This isolates scale effects but cannot replace a genuine out-of-sample score history. The variants interact, so differences between rows should not be added.

| Fit and decision | 2023 gold SELLs | 2023 gold net | All shown net | All shown gap |
|---|---:|---:|---:|---:|
| Original reset and mixed scores | 1,912 | +430 | +165 | +0.990 pp |
| Correct only the mean shift across the same preceding inputs | 1,467 | +349 | +115 | +0.693 pp |
| Same model for today and preceding inputs | 1,270 | +326 | +87 | +0.518 pp |
| Same model, fix quota to 2017–20 incumbent share | 745 | +153 | −287 | −1.606 pp |
| Keep the 2016–20 fit, original rank rule | 945 | −211 | −615 | −2.902 pp |
| Retain 2016 onward in refits, original rank rule | 1,155 | +29 | −314 | −1.438 pp |
| Original fit, direct P(up) ≤ 0.5 | 2,002 | +452 | −1,057 | −4.972 pp |

**Interpretation.** Rescoring eliminated 104 of the 430 hits and improved internal performance from −3.98 to −2.47 pp against up. Much of the local result survived. With the same-model rank rule, freezing the old fit gave −228 gold hits in 2023 and expanding across 2016 onward gave −18. The switch of training sample mattered even after removing the scale mismatch. No tested choice solved the broader problem. Directional forecasts can be sensitive to breaks and to the estimation window. [Pesaran and Timmermann](https://www.sciencedirect.com/science/article/pii/S0169207003000682)

### What information did the work?

On the original gold 2023 decisions, C earned +444, V +415, S +430, R +417 and M +442. R adds the common forecast without learned transition-row dependence, M adds the contrast with the learned version. C alone exceeded S. Across all shown calls S minus V was just +23 hits or +0.085 pp [−0.335, +0.494] with 90-day resampling. M minus R had opposite signs internally and on shown calls in the [original comparison](markov-decline-results.md). There is no basis to credit a durable edge to signed outside information or to a learned Markov transition.

I refit the 2023 gold model after removing feature groups, keeping the same training rows and penalty. Two diagnostics isolate ranking. The first uses the same fit on past inputs. The second selects the lowest scores at the exact eventual incumbent count per ticker and horizon for the year. **The second uses hindsight.** Brier loss uses the probabilities before rank decisions, lower is better.

| Refit | Same-fit net | Same-fit SELLs | Annual count net at 738 SELLs | Brier loss |
|---|---:|---:|---:|---:|
| Full S | +326 | 1,270 | +150 | .23679 |
| Remove external sign and its interaction | +385 | 1,381 | +270 | .23581 |
| Remove all external features | +257 | 1,305 | +196 | .23657 |
| Remove standardized 20-step return | +324 | 1,252 | +190 | .23779 |
| Remove standardized 5-step return | +286 | 1,296 | +102 | .24216 |
| Remove recent path features together | +90 | 1,040 | +48 | .25100 |
| Remove long frequency L | +318 | 1,290 | +158 | .23704 |

The path group is `z1, z5, z20, dd, neg, flat5`. Dropping that group still leaves volatility, L, horizon and external terms including interactions with flat5. Conditional on the other features, the 2023 gold fit assigned negative weight to the five-step return and positive weight to the 20-step return in **non-rise** log-odds. That is consistent with recent continuation and longer reversal. Correlated regressors and the weak isolated 20-step ablation make a single reversal story too strong.

When the past 20-step return was positive, S sold 75.80% of 2023 gold calls at 58.51% precision. On the other gold years those figures were 10.70% and 43.14%. GLD rose 26.96% between the first and last 2024 origins. Just 35.14% of 2024 shown gold labels were non-rises. S still sold 913 times and lost 151 net hits. In 2023 BTC, S sold 69.36% of calls with only 40.77% non-rises overall, costing 95 hits. An explanation based solely on a broad market downturn fails both checks.

## 4. How much was timing, and how much was exposure?

For each cell g, redistribute its **actual S count** uniformly over its own active dates. The exact expected net score is `Σ_g SELLs_g × (2 × nonrise_fraction_g − 1)`. The remainder is the observed association between S dates and labels within groups. This accounting identity needs no independence assumption. It gives no p-value. Serial dependence, persistent prediction runs and overlapping labels can all produce a large remainder.

| Scope | S net | Expected at same cell-year counts | Within cell-year | Expected at same cell-month counts | Within cell-month |
|---|---:|---:|---:|---:|---:|
| Gold 2023 shown | +430 | +95.2 | **+334.8** | +167.5 | **+262.5** |
| Other gold years shown | −160 | −260.3 | +100.3 | −316.9 | +156.9 |
| BTC shown | −105 | −212.8 | +107.8 | −147.7 | +42.7 |
| All shown | +165 | −377.8 | +542.8 | −297.1 | +462.1 |
| All internal | −4,939 | −4,408.1 | −530.9 | −5,512.5 | +573.5 |

A cell here is ticker × horizon × visibility. In 2023 gold, timing within months contributed about 61% of the observed net. Outside that episode, the positive within-month components were too small to overcome the cost of selling on generally rising schedules. Internal timing even changes sign as the grouping changes. This distinction motivates testing a model that can reject a proposed SELL and independently initiate a better one.

### Why matching removed the favorable dates

The [guard](../research/backtest/decline_study.py#L231) maintains a separate balance `b = cumulative candidate SELLs − cumulative incumbent SELLs` per cell, beginning at zero at the start of the evaluation panel. It accepts a switch only if the resulting balance remains in [−2, 2]. The balance crosses year boundaries. It does not use confidence, future payoffs or the urgency of a later proposal.

In any interval, **candidate SELLs ≤ incumbent SELLs + Σ_cells (2 − starting balance)**. Every one of the 18 shown gold balances entered 2023 at −2. They all reached +2 by the beginning of April. At that point a BUY→SELL switch requires an intervening SELL→BUY cancellation in the same cell.

| Shown gold | Incumbent SELLs | S SELLs | Maximum from observed start | Matched SELLs | S net | Matched net |
|---|---:|---:|---:|---:|---:|---:|
| January–March 2023 | 220 | 611 | 292 | 292 | −7 | −26 |
| April–May 2023 | 3 | 490 | **3** | **0** | +216 | 0 |
| Full 2023 | 738 | 1,912 | 810 | 810 | +430 | −174 |

Even entering April at −2 everywhere allows at most **75** sales through May. Better prioritization alone cannot recover the 490-sale burst. January–March used all 72 extra slots and lost 92 hits against the incumbent. In October matched S lost 92 hits against up while S gained one.

| Proposed switch, 2021–25 shown | Accepted | Net vs incumbent | Blocked | Forgone net vs incumbent |
|---|---:|---:|---:|---:|
| BUY → SELL | 614 | −162 | 3,127 | +425 |
| SELL → BUY | 592 | +102 | 2,511 | +611 |
| Total | 1,206 | **−60** | 5,638 | **+1,036** |

The unguarded +976 versus incumbent equals −60 + 1,036. **More of the lost gain came from blocked cancellations than blocked new sales.** Gold 2023 alone lost 604 hits, including 451 from 1,301 blocked initiations and 153 from 199 blocked cancellations. The actual matched SELL count was higher than the incumbent's that year. Its dates were worse. In that slice the within-cell-year remainder fell from +334.8 for S to −219.3 after matching.

### Counts alone give a different answer

As a diagnostic, take the eventual incumbent count k in each group and select the k lowest S probabilities. Using a full period's scores or count is impossible live. This comparison measures ordering at selected count constraints and is **optimistic and retrospective**. The contemporaneous row instead redistributes only across active horizons known at the same ticker clock and visibility, which changes the horizon mix. The lag controls delay the incumbent one or two active calls per original cell, starting with BUY. They obey the prefix cap.

| Decision | Shown net 2021–25 | Internal net 2021–25 | 2023 gold shown net |
|---|---:|---:|---:|
| Incumbent | −811 | −4,282 | −116 |
| S, unguarded | +165 | −4,939 | +430 |
| S, running ±2 | −871 | −4,796 | −174 |
| Exact five-year cell count, hindsight | −197 | −5,228 | — |
| Exact annual cell count, hindsight | +201 | −86 | +150 |
| Exact quarterly cell count, hindsight | +65 | +514 | +176 |
| Exact monthly cell count, hindsight | +59 | −318 | +236 |
| Same ticker and clock, across horizons | −807 | −4,084 | −124 |
| Incumbent delayed one / two calls | −782 / −881 | −4,311 / −4,543 | — |

The exact-count results are non-monotone. The year-specific comparison avoids comparing levels from different fits. Month-level counts also borrow information about future incumbent activity. No retrospective grouping here demonstrates that a live scheduler can recover its score.

## 5. A hard ceiling on repairing S

For each cell use five possible balances. Start with value zero at balance zero and minus infinity elsewhere. At each active origin, try each allowed decision `a` and keep the greatest cumulative hit count at `b′ = b + a − incumbent` when `|b′| ≤ 2`. Add `a × (2D − 1)`. Take the best final balance. The optimum can see every future outcome, pays no penalty for unused balance and ignores additional recall and calibration gates. Within a cell the schedule weight is constant, so adding the weighted cell maxima gives the exact ceiling for that single objective.

| Period and population | Only S or incumbent, best net | Weighted gap vs up | Either sign anywhere, best net | Weighted gap vs up |
|---|---:|---:|---:|---:|
| 2018–20 internal | **−99** | **−0.186 pp** | +4,602 | +5.343 pp |
| 2018–20 shown | +158 | +0.886 pp | +1,071 | +6.326 pp |
| 2021–25 internal | +482 | +0.381 pp | +9,330 | +7.347 pp |
| 2021–25 shown | +215 | +1.036 pp | +1,839 | +7.963 pp |

With S proposals only, breaking even in 2021–25 would require capturing **89.9%** of the maximum weighted improvement over the incumbent internally and **77.4%** on shown calls. The earlier internal target is impossible under those restrictions. This is a new, stricter repeatability requirement for the matched arm. The [previous gates](markov-decline-plan.md#L255) used a raw repeat comparison. The bound leaves open a broader proposal set or a different matching contract. It does not justify loosening matching until results look favorable. The two populations share decisions, so separate bounds are necessary conditions only.

## 6. Brainstorm and decision

The letters rate explanatory scope, mechanism, unification and simplicity in that order. S means strong, M moderate and W weak. These are design judgments. The tests below can reject each account.

| Hypothesis and reasoning | Prediction and negative control | Assessment |
|---|---|---|
| A shift in the fitted base rate plus stale thresholds created the entire gain. Abduction, exploratory | Re-score preceding data on one scale. A surviving advantage refutes the complete explanation. | S/S/M/S. Explains volatility of exposure, fails as a complete account. Keep a single-scale control. |
| A directional dollar and rates shock led the decline. Induction, exploratory | Remove the sign while retaining magnitude and context. Require better timing and Brier loss across families. | W/M/W/M. Signed ablation improved both diagnostics in the key slice. Drop as lead. |
| The path contains information about when a current BUY or SELL is wrong. Induction, combinational | Predict both switch directions from incumbent state and price path. Remove the path interactions and test outside gold, outside 2023 and after sharp losses. | M/M/S/M. Plausible and testable, subject to severe-loss veto. |
| The first eligible switch wastes scarce capacity. Analogy to constrained online allocation, transformational | Compare graded balance costs with first-come acceptance on identical scores. Bound the opportunity before fitting. | S/S/S/M. Mechanism established for the old rule. Benefit from a replacement remains untested. |
| There is no transferable signal once dependence and repeated selection are allowed for. Abduction, exploratory | Require both populations, both eras, balanced families, intact stress performance and a locked future test. | S/M/S/S. Retain as the default conclusion until rejected. |

The [implementation plan](markov-gold-exposure-plan.md) combines the third and fourth ideas in one falsifiable study. Forecast comparisons can change over time, and searching across the same observations inflates apparent evidence. Those are reasons for the local stability checks and a sealed future test. [Giacomini and Rossi](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.1177) · [White](https://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152)

## Evidence and reproduction

The companion `gold-exposure-evidence.zip` contains the exploratory scripts, original scope, CSV tables, hashes and offline instructions. Use the `study/` directory from the previous full `decline-replay.zip` with checkout `94ee841`. The new analysis uses no later market data. The original source dates, retrospective availability caveats and earlier overlapping experiments still apply.

- `where.csv`, `prices.csv`, `offsets.csv`, `redundancy.csv`, `sensitivity.csv`, `blocks.csv` and `sensitivity_ci.csv` identify dates, horizons, weights and uncertainty.
- `model.csv`, `terms.csv`, `levels.csv`, `variants.csv`, `paths.csv` and `ablation.csv` describe the fit, price paths, score scale and refits.
- `balance.csv`, `flow.csv`, `decomp.csv`, `match.csv` and `delay.csv` reconcile exposure and timing.
- `ceiling.csv` and `ceiling_check.csv` use independent vector and dictionary recurrences on the main period. The second also covers the earlier panel. Treat the bounds as rejection tests only.
