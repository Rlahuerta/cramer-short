# Can longer price histories improve the Markov forecast?

Independently reviewed research plan · 2026-12-20 · reference `25f07c6`

**Keep the current forecast.** Longer histories reduced probability error against the incumbent in historical replays. A rate frozen before 2021 nearly matched the expanding long-history rate over 2021–25. The proposed two-feature correction lost to the window average on both recent and earlier evaluation dates. [The independent review](#5-what-the-independent-review-changed) leaves one question worth testing. Can the learned transition rows contribute information after the comparison model has had the same opportunity to correct its errors?

**Order of work.** Verify price histories and scoring populations first. Reproduce the simple controls, then run one paired test of the transition rows. A failure stops the experiment before curve changes. A pass earns a full wrapper replay and, if feasible, one prospective shadow study. See the [implementation checklist](markov-long-history-implementation.md).

The immediate opportunity is better calibration. The harder problem is identifying declines. A long-run rate estimated at full precision gave **57.30% sign accuracy versus 57.61% always up** in 2021–25. The model's existing thresholded probability gave 53.97%. The [existing action benchmark](markov-directional-performance-results.md#p0-reconcile-the-labels-and-reproduce-the-reference) scores a different population and decision rule. No new action, interval, trading result or live policy is claimed here.

## 1. What changed in the experiment

I held the 2021–25 forecast dates, outcome prices, predictions and filters fixed. I extended only the data available to a second estimator. I then ran the same [offline tool](../src/tools/finance/markov-distribution.ts#L4909) on two earlier panels. This separates the value of more observations from changes to the HMM, transition estimates, break detector, spread, or eligibility.

| Sample | Inputs and schedule | Forecasts | Role |
|---|---|---:|---|
| 2021–25 | 14 instruments, 9 horizons, history from 2011 or first availability | 148,364 | Original development dates |
| 2016–20 | Same 14, same 9 horizons, history from 2011 or first availability | 148,841 | Earlier-period check |
| 2000–15 | Nine [sector ETFs](../src/tools/finance/markov-distribution/asset-profile.ts#L97), same 9 horizons, history from 1999 | 318,474 | Additional transfer and downturn check |
| 2026 price only | BTC and ETH, 1, 2, 3, 7 and 14 steps through 25 November | 3,236 | Short stress |
| 2026 reconstructed markets | Same crypto dates and outcomes | 3,236 | Effect of market inputs on the reference |

There are **615,679 multi-year forecast rows**. The two stress panels share outcomes. Older instruments were selected with hindsight, the periods are already observed, and current historical prices include later split adjustments. These are exploratory tests. The sector set and contrasts were recorded after seeing the two later panels and before downloading the sector histories. There is no sealed holdout.

**Data checks.** I used the [project downloader](../scripts/build-backtest-prices-long.ts) and the underlying Yahoo daily chart closes. All 18,141 overlapping main-fixture dates and closes matched at the project's cent precision, as did 731 ETH observations after rounding. BTC starts 17 September 2014 and ETH starts 9 November 2017. I preserved the original higher precision of the ETH fixture where supplied. Historical source precision was separately retrieved and matched back to every rounded close for the 15 instruments. The 2026 continuation and sector data use fixture precision. This is a price-change study. Adjusted close would introduce dividend adjustments. [Yahoo's field definitions](https://in.help.yahoo.com/kb/adjusted-close-sln28256.html)

**Target.** At observed close index t for horizon h, count only starts j with j + h ≤ t. A gain requires close[j+h] > close[j]. A flat is a non-rise. For the forecast itself compare close[t+h] with close[t]. Each multi-year segment begins scoring at index W within its own period, ending at N−h−1. W is 83 for stocks and index or sector ETFs, 174 for GLD/IAU and 252 for BTC. The 2026 stress uses the original BTC 252 and ETH 120 windows. Nine horizons mean 1, 2, 3, 5, 7, 10, 14, 20 and 30 observed steps. The model seed is 42.

**Comparators.** P is the final calibrated survival at spot, including any BTC rerun. E counts gains since the evaluation fixture began. L counts all gains since the extended history began. A averages four frequencies with equal weights, using starts in the past 1, 3 and 5 calendar years and all available history. A short series uses the available prefix in each window. Each lookback ends at the forecast close. The windows are nested, so recent events get more weight. The original queue audit checked L row by row and A by aggregate Brier. Section 5 extends the independent row checks to every window and both averages.

### First reproduce the reported gain

Using the original 2021–25 rows, original precision and **row weighting**, I reproduced P at 0.249077, E at 0.247726 and their equal blend at **0.246757**. Simply averaging P with 0.5 scored 0.247031. That control captured roughly 88% of the blend's improvement over P. It changes confidence without supplying historical information. The earlier blend result alone was weak evidence that the chain added information.

The tables below use **equal ticker-by-horizon weights**. Conditional comparisons retain each row's original weight and normalize within the subset. The model stays frozen. The historical estimators use source precision where available. Labels stay fixed. For clarity the matching cent-precision comparison follows the main table.

## 2. Can a model beat the stronger baseline?

Lower binary Brier is better. A fixed 50% forecast always scores 0.250000. The percentage in a blend is the weight on P.

| Sample | P | E | L | A | L + 50% P | L + 25% P |
|---|---:|---:|---:|---:|---:|---:|
| 2021–25 | 0.248868 | 0.247599 | 0.244440 | 0.244886 | 0.244672 | 0.244060 |
| 2016–20 | 0.245277 | 0.236077 | 0.235765 | 0.235340 | 0.238967 | 0.236977 |
| 2000–15 sectors | 0.254293 | 0.248618 | 0.248233 | 0.248151 | 0.249241 | 0.248231 |
| 2026 crypto | 0.254285 | 0.251309 | 0.253902 | 0.251604 | 0.253255 | 0.253369 |
| 2026 reconstructed markets | 0.253376 | 0.251309 | 0.253902 | 0.251604 | 0.252791 | 0.253134 |

At matching project precision in 2021–25 the figures are P 0.248868, E 0.247598, L 0.244729, A 0.244891 and half blend 0.244799. In 2016–20 the cent-based L was 0.237183, worse than E at 0.236075. Precision can change which baseline wins. On main-panel labels recomputed at source precision, seven outcomes changed in 2021–25 and 179 in 2016–20. P was held fixed for this sensitivity. The production pipeline still needs a full same-precision replay.

| Paired difference | 2021–25 | 2016–20 | 2000–15 sectors |
|---|---:|---:|---:|
| L minus P | −0.004428 [−0.010808, +0.002530] | −0.009512 [−0.013988, −0.005346] | −0.006060 [−0.008964, −0.002953] |
| L minus E | −0.003159 [−0.006884, +0.000715] | −0.000312 [−0.004343, +0.003338] | −0.000385 [−0.001059, +0.000240] |
| Half blend minus L | +0.000232 [−0.003553, +0.003595] | +0.003202 [+0.001101, +0.005406] | +0.001008 [−0.000635, +0.002532] |
| A minus P | −0.003982 [−0.010085, +0.002887] | −0.009937 [−0.014501, −0.005514] | −0.006142 [−0.008691, −0.003448] |

The ranges are two-sided 95% percentiles over 10,000 paired 90-calendar-day circular resamples, seed 1374, including dates with zero rows and grouping all instruments and horizons. The evidence includes 45 and 180 days. These are historical sensitivity ranges conditional on fitted forecasts, without correction for the many exploratory comparisons. Resampling cannot undo sample selection. Sector data span 64 disjoint 90-day blocks, the main panels 19 each and crypto four each.

**The distinction that matters.** Both extended controls beat P in point estimates across the multi-year samples. Neither L nor A reliably beats the simpler expanding E in all periods. A improved on P in 116/126 ticker–horizon cells in 2021–25, 115/126 in 2016–20 and 81/81 in the sector panel. Many funds share holdings. These counts describe breadth. Cells are dependent. Removing IAU, VOO, VTI, QQQ and DIA left the cent-based L ahead of P by 0.003879 in 2021–25. In 30 staggered non-overlap checks the cent-based gain over P ranged from 0.001289 to 0.006154. The half blend's advantage over L changed sign across offsets.

### The forecasts users see

The original wrapper published 27,296 distributions including HOLDs in 2021–25. Only GLD, IAU and BTC contributed. All sector outcomes were withheld, so that panel supports only internal conclusions. I scored alternatives on the incumbent's published dates, without changing its filters.

| Sample | Published rows | P | L | A |
|---|---:|---:|---:|---:|
| 2021–25 | 27,296 | 0.247379 | 0.247749 | 0.243607 |
| 2016–20 | 27,268 | 0.251763 | 0.249844 | 0.250394 |
| 2026 crypto | 2,784 | 0.253778 | 0.254598 | 0.251944 |
| 2026 reconstructed markets | 2,863 | 0.253042 | 0.254428 | 0.251935 |

L's entire 2021–25 aggregate improvement came from withheld rows. A is the more promising public comparator, but its 2021–25 difference versus P of −0.003771 has a 90-day interval [−0.007398, −0.000085] and a 45-day interval [−0.007492, +0.000210]. Its 2016–20 difference also spans zero. In 2021–25 the one-year rate alone scored 0.242987 on published dates, then 0.255016 in 2016–20. The best window depends on the sample. The archived markets use lifetime volume and carried prices from resolved markets, so their results are a proxy.

### The direction problem survives

| All-origin sign accuracy | P | L | A | Always up | Always non-rise |
|---|---:|---:|---:|---:|---:|
| 2021–25 | 53.97% | 57.30% | 57.27% | 57.61% | 42.39% |
| 2016–20 | 57.17% | 61.22% | 61.21% | 61.83% | 38.17% |
| 2000–15 sectors | 52.16% | 53.62% | 53.88% | 55.15% | 44.85% |
| 2026 crypto | 47.61% | 45.56% | 47.82% | 45.56% | 54.44% |

All rows are classified up above 0.5, otherwise non-rise. In 2021–25 L called non-rise on **1.65%** of rows with **40.38%** precision. A did so on **1.26%** with **36.15%** precision. On the existing 125,371 active dates A scored 57.94% versus 58.28% always up under the equal-cell weights. Near-parity mostly came from calling up more often.

For a fixed set of calls, the gap to always up equals `non-rise call fraction × (2 × non-rise precision − 1)`. A policy that never forecasts down can only tie. A monotone shrink toward 0.5 that preserves signs cannot solve the timing problem.

## 3. Why the longer estimator helps and where it fails

### Overlap makes the short history much smaller than it looks

In the [current calibration](../src/tools/finance/markov-distribution.ts#L4255) the base rate uses at most 120 daily signs. The horizon gain component needs the preceding return to identify a state. For 83 closes and 30 steps this gives 52 possible labels before a state split. A plain rolling frequency has 53. Adjacent outcomes share 29 returns.

Consider independent zero-mean Gaussian log returns solely as a noise benchmark. Two h-step sums k steps apart have correlation 1−k/h for k < h. By rotational symmetry the probability of differing signs is the angle between the two standardized directions divided by π. Hence the binary correlation is ρₖ = (2/π) asin(1−k/h). Summing covariances gives

```text
N_equivalent = N / (1 + 2 Σ (1 − k/N) ρₖ),   k = 1 … min(N−1,h−1)
```

At h = 30, 53 overlapping labels have the variance of **2.94** independent labels, 1,230 of **56.68**, and 3,000 of **137.62**. Actual prices have drift, fat tails, trend changes and shared shocks. These figures explain the incentive to pool and cannot supply effective counts for live confidence intervals.

Within each ticker and horizon the exact Brier difference L minus P has three components. I averaged them with equal cell weights.

| Sample | Change in squared mean error | Change in forecast variance | Change in −2 covariance with outcome | Total |
|---|---:|---:|---:|---:|
| 2021–25 | +0.000776 | **−0.006457** | +0.001253 | −0.004428 |
| 2016–20 | +0.000276 | −0.005810 | −0.003979 | −0.009512 |
| 2000–15 sectors | +0.000906 | −0.007103 | +0.000138 | −0.006060 |

In 2021–25 the lower volatility of predictions more than paid for worse within-cell mean error and covariance. In the separate pooled isotonic diagnostic at matching cent precision, the calibration penalty fell from 0.005509 to 0.001263 while discrimination slipped from 0.000844 to 0.000737. The pooled decomposition and the within-cell identity group the data differently. Both warn against inferring better timing from a lower average loss.

### What must the Markov component contribute?

Let d = P−L, D = mean(d²) and G = mean[d(Y−L)], using the same weights throughout. The change in Brier when adding a fraction a of P to L is exactly

```text
Brier(L + a d) − Brier(L) = a² D − 2 a G.
```

Positive weights need G > 0 and a < 2G/D. In 2021–25, D = 0.007929 and G = 0.001751. Even choosing the best constant in hindsight (22.08% P) buys just **0.000386** over L. A 50% blend exceeds the 44.15% break-even point. In 2016–20 G was negative, so every positive constant weight lost. The sector optimum was 12.54% with a maximum gain of 0.000127. Annual refits from prior settled labels at cent precision also lost to L in all three periods. A retrospective optimum is a ceiling for that dataset and blend family only.

### Three failure modes to fix before implementation

1. **Precision.** At the first 2021 NVDA origin, rounding split-adjusted historical prices to cents erased 340 positive signs in 2,600 one-step observations. The estimated up rate fell from 52.38% to 39.31%. The cent-based L scored 0.246484 on NVDA versus 0.242103 with source precision. Use endpoint comparisons on original numerical quotes. Preserve actual ties. Do not repair them with a tolerance or a sign guessed from future data.
2. **Slow adaptation.** A predicted 56.83% up in 2022 versus 43.96% realized. A scored 0.271162 versus 0.260839 for P. In 2000–02 it scored 0.253741 versus 0.260080, and in 2008 0.257783 versus 0.260058. A fixed 0.5 beat both throughout these three stress slices. Using the multi-window average only from 2005 onward still improved sector Brier from 0.252997 to 0.246251. Stress results must stay visible.
3. **Input mismatch.** The [live wrapper](../src/tools/finance/markov-distribution.ts#L4929) may accept caller-supplied prices without dates. Its [fetch path](../src/tools/finance/markov-distribution.ts#L335) can use several sources and the Yahoo fallback maps long requests to one year. [Binance daily extraction](../src/tools/finance/binance.ts#L163) returns just closes from a request ending now. Historical fixture windows approximate live lengths. A longer argument to the existing loader cannot implement a point-in-time estimator. Passing the whole archive into the core would also change thresholds, HMM, validation and break decisions.

### Does the Markov model add information through risk or states?

These are diagnostic follow-ups. For the first, take z = Φ⁻¹(L) and predict Φ(z × min(1, long RMS / current risk)). Compare trailing 20-return RMS with the model's central 90% log width divided by 3.2897√h. The latter is a normal-equivalent scale. Actual tails may differ. On 2021–25 data the model scale scored 0.244215 versus **0.243896** with simple RMS. The paired difference was +0.000319 [−0.000505, +0.001218]. Both methods preserve sign. In 2022 model scaling improved L to 0.266077 but still trailed P. On public rows the model-scaled A worsened A by 0.000495. Do not choose a volatility rule by inspecting one downturn.

For the second, assign each historical start its own prefix-based hard state using the [current thresholds](../src/tools/finance/markov-distribution/regime.ts#L44), requiring W closes. Blend 25% of that state's long gain frequency with 75% of the frequency on exactly those eligible starts. Loss changed by +0.000016 in 2021–25, +0.000015 in 2016–20 and −0.000019 for sectors versus using no state split. This checks hard-state conditioning only. The BTC mixture and transition propagation require separate tests. Adding 10% of the difference between P and the prior pooled-gain replay to A also failed to improve 2021–25 overall (Δ +0.000036). The [pooled-gain replay](../src/tools/finance/markov-distribution.ts#L4285) still uses a transition matrix. The next experiment needs to isolate transition information directly.

## 4. Research and competing hypotheses

The papers inform the experiment design. The measured scores above come from the project replays.

- **Make the historical rate hard to beat.** Welch and Goyal found poor stability across equity-premium predictors. Campbell and Thompson found modest improvements from restrictions. Li and coauthors studied conservative slopes. Their targets are equity premia, so this motivates a constrained test here without implying a theorem for binary signs. [Welch & Goyal](https://academic.oup.com/rfs/article-abstract/21/4/1455/1565737) · [Campbell & Thompson](https://academic.oup.com/rfs/article-abstract/21/4/1509/1567518) · [Li et al.](https://academic.oup.com/rfs/article/38/10/3086/8010588)
- **Keep several ages of evidence.** Window averaging can trade estimation noise against shifts in parameters. Large breaks can favor shorter histories. These results concern specific processes and losses. Test both horizons and breaks. [Pesaran & Pick](https://www.tandfonline.com/doi/abs/10.1198/jbes.2010.09018) · [Pesaran & Timmermann](https://www.sciencedirect.com/science/article/abs/pii/S0169207003000682)
- **Demand a stronger control.** Combination forecasts helped in one equity-premium study, while a later reappraisal found weaker recent performance as errors became more correlated. Linear pooling can also lose calibration. Measure reliability and discrimination separately. [Rapach, Strauss & Zhou](https://academic.oup.com/rfs/article-abstract/23/2/821/1604687) · [Denk & Löffler](https://academic.oup.com/raps/article-abstract/14/4/545/7643730) · [Ranjan & Gneiting](https://academic.oup.com/jrsssb/article/72/1/71/7076442) · [Dimitriadis, Gneiting & Jordan](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594/)
- **Compare state splits to pooling and risk to simple volatility.** Empirical Bayes work on batting averages is an analogy for sparse event counts. Volatility can affect sign probabilities when drift is nonzero. Neither justifies treating overlapping gains as independent binomial observations. [Brown](https://doi.org/10.1214/07-AOAS138) · [Christoffersen & Diebold](https://www.nber.org/papers/w10009)
- **Protect the evaluation.** Shared errors across horizons, dependence on block size and repeated model search all affect the strength of the evidence. Freeze a package and collect once. [Boudoukh, Richardson & Whitelaw](https://academic.oup.com/rfs/article-abstract/21/4/1577/1565342) · [Hall, Horowitz & Jing](https://academic.oup.com/biomet/article-abstract/82/3/561/260651) · [White](https://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152)

| Hypothesis and reasoning | Falsification test | Decision |
|---|---|---|
| Short-window noise drives excess loss. Inference from the variance decomposition | A and L lose to P after precision, coverage and dates are matched | Advance both as controls |
| Multiple windows adapt better than a single long span. Induction from the break literature | A loses to L and the fixed five-year rate on later published forecasts | Keep A, fixed windows and a frozen pre-panel rate as mandatory controls |
| Sparse-state pooling recovers timing. Analogy with empirical Bayes | A matched unconditional estimator does as well | Defer more state splits and higher-order chains |
| Markov risk explains sign changes. Induction from the sign literature | A simple RMS proxy matches the chain, or signs cannot change | Keep RMS as a control. Drop risk damping as a direction strategy |
| Transitions explain residual moves after controlling for the base rate. Mechanism proposed from the failed blends | Removing dependence on the origin state does as well | Run one isolated experiment. Stop on failure |

The first explanation is strong on scope, mechanism, unification and simplicity. Window averaging has a simple mechanism and mixed cross-period support. The transition explanation has the weakest empirical support. A direct ablation and a matched calibration test can guide the next investment decision.

## 5. What the independent review changed

Three reviewers examined statistical attribution, replay engineering and the decision rule. **No evaluated alternative qualifies.** A and the two-feature correction C0 remain benchmarks. The only proposed new challenger is C1, a correction using the part of the transition contrast that the restricted model cannot explain. C1 still needs a paired transition replay.

### What survives a common-date comparison

These are new exploratory calculations on the frozen inputs from section 1. Each row group first assigns equal weight to each ticker × horizon over the named dates. The public group keeps those weights and includes every distribution P made available, including HOLD. B freezes the ticker–horizon rate immediately before the panel starts. A averages one-, three-, five-year and all-history rates. L updates the all-history rate at every origin. F1 and F5 use one and five years. C0 uses only prior settled training labels, with the schedule in P1. Lower Brier is better.

| Sample | Rows | P | Frozen B | L | A | F1 | F5 | C0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018–20 all | 97,028 | .249881 | .240045 | .238475 | .238898 | .244838 | .238385 | .240106 |
| 2018–20 public | 19,960 | .250216 | .252071 | .250294 | .250442 | .255273 | .250017 | .250562 |
| 2021–25 all | 148,364 | .248868 | .244457 | .244440 | .244886 | .248439 | .245579 | .245965 |
| 2021–25 public | 27,296 | .247379 | .248911 | .247749 | .243607 | .242987 | .244768 | .244760 |
| 2023–25 all | 96,560 | .245509 | .236299 | .236641 | .237449 | .243688 | .236416 | .238968 |
| 2023–25 public | 18,825 | .241495 | .247122 | .245396 | .238740 | .235395 | .241207 | .240375 |
| 2022 all | 32,652 | .260777 | .272983 | .271782 | .271343 | .266249 | .278009 | .271978 |
| 2022 public | 6,339 | .260493 | .253223 | .253190 | .254962 | .258952 | .253623 | .255313 |
| 2002–15 sectors, all | 284,697 | .253373 | .251858 | .247358 | .247233 | .252018 | .247572 | .250687 |

- **Drift is a strong rival.** In 2021–25, L gained only .000017 over a rate frozen before 2021. B actually beat L on the 2023–25 schedule. C0 lost to A on every line above. Even the ten-year cap on A scored .243341 on 2021–25 public rows, behind F1. Moving among these rates after seeing results would select on the test data.
- **The warm-up matters.** Removing 2016–17 reverses A minus P on public rows from −.001369 to +.000227 using unrounded scores. Training only on 2021–22 would also hide the large loss in 2022. A fit frozen at the end of 2020 covers that gap. The standalone 2022 group here rebalances cells within 2022. Section 3 instead retains full-panel weights and finds +.010323 for A minus P. Both methods flag the same failure.
- **The population matters.** GLD and IAU account for 76.62% of 2021–25 public weight. Recomputing cell weights after filtering changes P and A to .247725 and .244007. Preserve the full schedule, calendar and weights. On 2023–25 public rows the 90-day paired interval for A minus P is [−.006951, +.001533]. Sector public evidence is unavailable.
- **A lower loss can give false credit.** In a synthetic check, P and A always equal .5. T0, the comparison forecast defined below, gives .3 when the observed up fraction is .7 and .7 when it is .3. Adding P−T0 to C0 improves Brier from .250000 to .210024 by inverting T0. P supplied no variation. In the revised test the restricted and augmented models both score .210000, with zero weight on the new contrast. A separate synthetic signal test still activates it.

The review scripts verified all five schedules against the frozen row counts and scores, checked L, all four dated rates, A and capped A row by row using chronological queues, and re-estimated C0. These checks use archived probabilities and mixed-precision historical inputs. They do not establish point-in-time data availability or the performance of C1.

## 6. Recommended implementation order

Use the [implementation checklist and executable examples](markov-long-history-implementation.md). The following settings are proposed for one development experiment. Record the protocol and all attempted runs before generating T0. Keep the [earlier release safeguards](markov-directional-performance-plan.md#p4--freeze-the-release-decision-before-collecting-new-outcomes).

### P0. Freeze data, model inputs and opportunities

1. **Reproduce the archive first.** Pin the five schedules, repository and runtime revisions, seed, provider, session calendar, precision, adjustment convention and all fixtures. Join by panel, instrument, horizon, origin and settlement session. Validate the W-price hash and the separately dated long-prefix hash within each data version. A panel-relative index is unsafe in a longer history. Resolve t by the exact session date. Keep research files outside runtime state and prompts.
2. **Separate three comparisons.** Reproduce original fixture precision, then the section 5 comparison using extra precision only for historical estimators. Finally rebuild every input, label, P, eligibility flag and alternative at the same source precision. Reconcile label, status and price changes across versions before attributing any gain. Source precision for sectors and the 2026 continuation still needs verification. Preserve the original precision as a sensitivity check. Missing primary evidence blocks advancement.
3. **Prove availability.** Use the first verified session from 2011 for the main histories and 1999 for sectors, or actual listing if later. Store source, currency, instrument, split basis, exchange time zone, close time, first available time and data vintage. Reject duplicates, calendar gaps, wrong currency, revised observations unavailable at the forecast clock and incomplete bars. Keep hindsight-adjusted archives explicitly exploratory. Predeclare a separate dated, closed-bar shadow replay of the actual live fetch path, including missing prices and markets.
4. **Freeze the denominator.** Reproduce 148,364 internal rows, 27,296 available distributions, 21,959 shown active decisions and 674 BTC reruns for 2021–25, plus the four other schedules. Track underlying probability, distribution visibility, action visibility and abstention separately. A context-only distribution can have a null action. Keep every scheduled opportunity, with reason codes for missing, disabled and fallback inputs. Where P exists but a challenger cannot run, score P as its effective forecast. Unrecoverable missing P or labels make the required comparison inconclusive. Never delete those keys.

### P1. Freeze time splits, weights and rivals

| Scored dates | Allowed fitting data | Role |
|---|---|---|
| 2018–20 | Expanding from 2016 | Earlier main panel |
| 2021–22 | One fit on 2016–20, frozen before 2021 for both years | Forward transfer, includes 2022 |
| 2023–25 | Expanding from 2021 | Recent main panel |
| 2002–15 | Expanding from 2000, sectors only | Internal transfer across time, includes 2008 |
| 2026 crypto | One main-panel fit through 2025 | Short price-only stress. Reconstructed markets are a separate proxy |

For every annual fit use only training origins whose targets have settled strictly before January 1 of the forecast year, or before the earlier frozen cutoff. Require two completed training years. No fitting on a public subset. Keep 2016–17 and 2000–01 as unfitted diagnostics. Report the full 2021–25 schedule by concatenating its two disjoint forecast segments once. Never count that aggregate as independent replication.

- **Controls.** Keep P, .5, E, B, L, F1, F3, F5, A, A10 and the ordinary W−h and matched W−1−h controls from [the existing study](../research/backtest/direction_study.py#L37). Use the original full W before reruns and the existing matched decay. A10 replaces L in A with F10. B freezes the mature historical rate before 2000, 2016, 2021 or 2026 respectively. E starts at the first fixture session of 2000 for sectors, 2016 for the earlier panel, 2021 for the later instruments including BTC and 2024 for ETH. Continue E without restarting at warm-up, replay or annual boundaries. Freeze B anew immediately before prospective collection and retain the same E start dates. Record the legacy half blend and pooled-gain replay as diagnostics.
- **Weights.** In each named scoring schedule assign row weight 1/n for the n scheduled rows in its ticker × horizon cell. Freeze before any filtering. For public, family and other subsets divide the weighted masked numerator by the weighted mask total. Keep all calendar days, including those with no valid rows. Recompute the ratio on each common draw. Compute training weights separately on settled training rows and normalize them to sum to one.
- **Diagnostics.** Report Brier, clipped log loss, calibration and discrimination, threshold signs, BUY/SELL/HOLD and hidden subsets, P ≤ .45, full breaks, reruns, subgroups with ten years of history, each ticker, each horizon and each staggered nonoverlapping offset. Report gold, index funds, individual stocks, sectors and crypto separately. Remove IAU and duplicate index exposures in a sensitivity run retaining GLD and SPY. For family transfer exclude the target family from fitting and all learned preprocessing. Empty training sets and zero public denominators are unavailable. Four-block crypto and five-block single years cannot establish superiority.

### P2. Identify the incremental information and apply the stop rule

**Run two paired, price-only paths.** P uses the unchanged wrapper. T0 changes only [selection of a learned transition matrix](../src/tools/finance/markov-distribution.ts#L3622). For each full fit, validation split and rerun, form π from the actual transition origins, excluding the terminal state and prior counts. Match the selected sample, conditioning and decay. Replace each row of T with πT. Keep sticky break and short-history defaults unchanged. Trace the selected branch, origin weights, before and after matrices and later adjustments. Affected rows must remain identical to each other within the replacement matrix. The HMM, gain estimates, initial state and other fitted parameters remain present.

Hold inputs, seed, break rules and all other policies fixed. Require identical BTC rerun triggers because the trigger uses the price-driven break. Allow downstream [drift and variance](../src/tools/finance/markov-distribution/confidence-intervals.ts#L395), validation, confidence and vetoes to respond. Log freely changing eligibility, then score both internal probabilities on fixed P opportunities. Report P minus T0 Brier directly. A negative upper bound supports a benefit from the existing learned rows under this intervention. It cannot establish that the entire chain is useful. A recalibrated signal can help even if raw P loses.

**Define affected rows before observing outcomes.** A learned matrix must change by more than 10⁻¹² in at least one entry and feed the final distribution, either through the full fit or the retained rerun. Exclude validation-only interventions, unchanged matrices and sticky defaults. Use this flag independently of publication and observed P−T0. Log all interventions even when the flag is false.

**Fit a nested comparison on the same prefixes.** All models estimate Y−A using pooled, normalized training weights. Let x be F1−L and the log of the ratio of 20-return to full-prefix RMS log returns. Floor both RMS values at 10⁻⁶. Denote the signed control T0−A by u and the contrast P−T0 by d.

| Model | Frozen specification |
|---|---|
| C0 | Fit x without an intercept by weighted squared error plus .001 times the sum of squared slopes. Bound both slopes to [−1,1]. This reproduces the review calculation. |
| C0* | Add u with a signed slope in [−1,1]. Penalize this slope by .001 times its square times the weighted mean of u². Omit an identically zero u. |
| C1 | Keep the C0* fit. On affected rows project d onto [1, A−.5, x, u] by unpenalized weighted least squares using the training fold only. Apply that projection unchanged to the test fold. Use its residual z, zero outside affected rows. Add βz to the unclipped C0* forecast with β in [0,1]. |

Set β to the weighted inner product of z with the unclipped C0* residual divided by 1.001 times the weighted sum of z², then bound it. Use relative singular-value cutoff 10⁻¹². If no row is affected or weighted residual RMS on affected rows ≤ 10⁻¹², force C1 = C0* for the whole test fold. Clip fitted probabilities only at the end to [.001,.999]. Record coefficients, projection, rank, support, clipping, training keys, labels and cutoffs. The variance-scaled penalty avoids suppressing small contrasts purely because of units. At RMS .005 a fixed .001 ridge would retain only 2.44% of an isolated least-squares slope. The earlier annual blend also used a bounded weight in [0,1].

**Development decision, fixed before running C1.** Only C1 is a candidate. The following are proposed screening thresholds, applied to unrounded values.

1. Require both the full 2021–25 and the 2023–25 schedules, and separately 2018–20, each on all origins and incumbent-public opportunities. Require the common source-precision version. On each, reduce mean Brier by at least .0005 vs P and strictly beat every P1 control, T0, C0 and C0*. A tie, zero incremental effect, missing comparison or result confined to hidden rows stops the branch. Report the mixed-precision reproduction separately.
2. On sector 2002–15, 2002 alone, 2008, 2022 and 2026 price-only crypto require Brier deterioration vs P ≤ .001 on all origins and each available public population. Report 2000–02 for unfitted rates only. Apply the same ceiling on the main schedules for the duplicate-removed sensitivity and each supported family. The reconstructed market stress must reproduce incumbent fallback. Keep all small samples descriptive for superiority. Stress failure vetoes advancement.
3. Before any curve work, repeat the screens using only information already known from the original output and inputs. Check price provenance, variant, incumbent rerun, grid, spot and requested q against the incumbent floor. Disable the entire anchor route even on dates with zero markets. Apply these checks independently to C0, C0* and C1 with P fallback. Keep T0 and the simple controls raw. Defer post-transform checks to P3.
4. For attribution require C1 to beat C0* before guards, with each model's own guards and with a common eligibility mask. Under the common mask both use P whenever either cannot run. Keep the same denominators. A gain caused by one model falling back more often cannot qualify. Apply the same rule after P3. This tests incremental value for this specific linear correction.

Record the first failed condition and retain all results. **Failure ends the experiment.** No new windows, coefficient searches, smaller populations or substitution of the best observed control in this trial.

### P3. Replay an eligible, coherent distribution only after P2 passes

- **Eligibility.** Start with seeded, dated, verified closed bars at the exact last close, neutral sentiment, the calibrated price-only variant and no trajectory. Fall back to the entire incumbent output on manual or intraday inputs, anchors of any kind, mismatched spot, [BTC full-window spread reruns](../src/tools/finance/markov-distribution.ts#L2937), unsupported variants or missing history. Determine incumbent rerun status first. Record requested and effective q, the [base-rate floor](../src/tools/finance/markov-distribution.ts#L3116), activation and reason. Keep P when q violates that floor. Trace actual market and risk-neutral weights separately from nominal anchor proxies.
- **Curve.** Require strictly increasing finite strikes, an interior spot s, an interior probability p = S(s), finite ordered probabilities and bracketed quantiles. If q=p, return the original unchanged. Insert the exact spot knot by interpolation. Apply one increasing map to each survival ordinate z of the point, lower and upper survival curves. Use `f(z)=q z/p` for z ≤ p and `f(z)=1−(1−q)(1−z)/(1−p)` otherwise. Branch on the ordinate, including for the bands. Check tails, ordering, continuity, exact spot, requested mass and quantile crossings. Keep sensitivity bands separate from predictive intervals.
- **Outputs.** Use a shared finalization path after [Platt calibration](../src/tools/finance/markov-distribution.ts#L4383) and before confidence and action logic. Recompute all dependent levels, intervals, scenarios, mean, thresholds, confidence, vetoes and canonical outputs exactly once. Compare the tool and walk-forward paths. On invalid curves, rerun changes or any change in status, distribution visibility, action visibility or BUY/SELL/HOLD recommendation, fall back atomically to the original output. No stale decision fields. No action changes are authorized by this experiment.
- **Score the actual policy.** Repeat P2 with effective probabilities, independent fitted-model guards and the common eligibility mask. Require an effective C1 versus C0* difference on supported rows in each primary population. Verify exact incumbent distribution and action masks. Report activations, changed forecasts, fallbacks and counterfactual entries, exits and flips separately. Run the existing 18-cell compatibility and BTC policy tests, plus a dated replay proving real activation. Passing only through fallback cannot qualify.

### P4. Register one prospective decision

Keep the incumbent until one locked package passes every registered claim and safety requirement. Historical screens are development evidence. Use only the 14 price-only instruments from 2021–25 and the nine horizons in section 1. Keep W and all P2 controls. Schedule each instrument at every complete exchange session or UTC crypto close within the frozen interval, including forecasts settling later. Assign weights before filtering. Exclude the separate sector and ETH stress panels from the prospective population. Freeze a model trained on the verified main panel through 2025 before collecting outcomes. Fix calendar start, endpoint, instruments, horizons, model hashes, data versions, preprocessing, action policy and missing-data rules. Update only causal price-derived inputs. Evaluate once after the last label settles.

| Check | Requirement on future data |
|---|---|
| Better probability | On all scheduled origins and independently on incumbent-public opportunities, reduce observed Brier by ≥ .0005 vs P. Require strictly negative one-sided upper bounds on candidate minus each of P, .5, E, B, L, F1, F3, F5, A, A10, both short rates, T0 and C0. |
| Incremental recalibrated information | Require the probability result and strictly negative upper bounds versus C0* on both populations before fallback, with separate guards and under the common mask. Require supported nonzero residual z, positive β and effective C1 versus C0* changes under the common mask. Report the raw P versus T0 contrast separately as exploratory. |
| Distribution safety | Preserve exact eligibility and actions. On common published forecasts require deterioration upper bounds ≤ +.001 Brier and ≤ +2% relative mean log-price interval score. At 90/95/99% require absolute coverage error to worsen by ≤ 1 percentage point at each level. On incumbent-public rows with P ≤ .45, including fallbacks, require absolute mean calibration error to worsen by ≤ 1 point. Retain the BTC performance floors, the 18-cell checks and stress vetoes. |
| Direction | Diagnostic only. Any change needs a separate registered [directional test](markov-directional-performance-plan.md#p4--freeze-the-release-decision-before-collecting-new-outcomes). Preserve positive lower bounds on matched SELL precision gain vs incumbent, both side precisions above 50%, no drop in downside recall, positive incremental-hit bounds vs incumbent and causal controls, ≥ .5 point observed gain per scheduled date and the 2 point coverage and 1 point SELL-rate limits overall and by family. Compare both constant directions on matched calls. |

**Support and uncertainty.** Require ≥100 settled rows across ≥10 disjoint 90-calendar-day blocks per required prospective population, including rows where common-mask C1 and C0* differ on each primary population, and separately the incumbent-public low-P safety subset. Count from the first scheduled date. The short historical stress vetoes use observed point losses only. Use 10,000 paired circular calendar-block draws with seed 1374, block lengths 45, 90 and 180 days, all instruments and horizons together. Preserve zero-row days. An undefined required ratio in any draw makes that claim inconclusive. Use a one-sided .05/K tail for each necessary bound, K = 4 for the two claims across two populations. Include safety bounds at the same level. Keep two-sided 95% compatibility intervals. Require all block lengths to pass.

**Feasibility before collection.** Simulate the full decision including label delay, shared shocks, overlapping windows, price revisions, missing snapshots, fallbacks and comparisons with the closest simple controls. Include independent returns, volatility alone, persistent drift, changing rates, real conditional declines, a known transition change, inverted controls and cases failing exactly one gate. For sizing, propose 10 through 20 whole 90-day blocks and 2,000 replicates per scenario per duration. Pilot the simulation cost on a development slice first. Cache paired daily loss totals and stop failed replicates at the first irrevocable veto. If the full procedure cannot be evaluated, report the limitation and keep research status. Use a joint alternative gaining at least .001 Brier over P and .0005 over the closest other rival, including C0* under all required masks, on both populations. These are design assumptions. Verify that the simulated data achieve them. Choose the shortest duration with a one-sided exact binomial 95% upper limit ≤5% on false promotion for every null scenario and a lower limit ≥80% on power for the joint alternative. Confirm once with 5,000 new replicates per scenario at that duration. Record all seeds, uncertainty and detectable effects. A failed confirmation ends sizing. If infeasible, report detectable effects and stop. Mixed or inconclusive results retain P. A reduced package requires fresh data.

**Next step.** Reproduce the input and scoring contracts, then run the paired matrix replay. Leave live forecasts, instructions and the published track record unchanged unless the prospective evidence qualifies.
