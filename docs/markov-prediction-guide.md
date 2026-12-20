# Markov Chain Prediction System

Cramer-Short includes a Markov chain probability distribution model for asset price
forecasting. Instead of returning a single price target, it produces a full
probability distribution — P(price > X) at many price levels — along with
confidence intervals, action signals, and a model-agreement score. Measured
over 2021–2025, its BUY/SELL calls do not beat always calling "up" and its
probabilities do not beat a coin flip (see [Measured Accuracy](#measured-accuracy)).

**Source:** `src/tools/finance/markov-distribution.ts`

---

## Table of Contents

1. [Overview](#overview)
2. [How the Model Works](#how-the-model-works)
3. [Interpreting Results](#interpreting-results)
4. [Measured Accuracy](#measured-accuracy)
5. [Per-Asset Results](#per-asset-results)
6. [Known Limitations](#known-limitations)
7. [Backtest Methodology](#backtest-methodology)
8. [Code Examples](#code-examples)
9. [Configuration & Tuning](#configuration--tuning)

---

## Overview

The Markov distribution model answers questions like "What's the probability
SPY finishes above $600 in 14 days?" by combining three independent signals:

1. **Markov regime transitions** — classifies recent history into bull/bear/
   sideways regimes, then projects forward via matrix exponentiation.
2. **Hidden Markov Model (HMM)** — a Baum-Welch Gaussian HMM fitted on daily log
   returns for an independent directional + volatility forecast.
3. **Ensemble momentum indicators** — mean-reversion z-score, SMA crossover,
   and volatility compression signals.

These are calibrated through Bayesian shrinkage toward an empirical base rate
and packaged into actionable outputs.

### When to use it

- Probability assessment for a specific price target and horizon
- Understanding the range of likely outcomes (confidence intervals)
- Generating BUY / HOLD / SELL signals grounded in a full distribution

### Key outputs

| Output | Description |
|--------|-------------|
| `distribution` | Array of `{price, probability}` points — a survival curve |
| `actionSignal` | BUY / HOLD / SELL recommendation with expected return |
| `predictionConfidence` | 0–1 model-agreement score; not a reliability signal (it does not rank accuracy) |
| `metadata` | Regime state, HMM info, ensemble consensus, structural-break diagnostics, experimental flags |

---

## How the Model Works

### Regime Detection

The model classifies each trading day into one of three regimes: **Bull**,
**Bear**, or **Sideways**.

Classification uses *adaptive* thresholds derived from the asset's own return
distribution — not fixed cutoffs. The threshold is set at half the median
absolute daily return, so roughly 30–40% of days fall into each of bull and
bear, with 20–30% sideways, regardless of whether the asset is SPY (daily vol
~1%) or BTC (daily vol ~4%).

```
Bull:     daily return > threshold
Bear:     daily return < −threshold
Sideways: |daily return| ≤ threshold
```

Why three states instead of five? An earlier version included high-volatility
bull/bear states, but with a 120-day walk-forward window those states had only
2–4 observations each — their transition rows were dominated by the Dirichlet
prior with zero directional information. Collapsing to three states
concentrates ~40 observations per state and yields 5–10× more reliable
transition estimates.

### Transition Matrix

Once every day is labelled with a regime, the model counts transitions (bull →
bear, bear → sideways, etc.) and builds a 3×3 stochastic matrix where entry
`P[i][j]` = probability of moving from regime `i` to regime `j` on the next
day.

Key details:

- **Transition estimates** use all available pairs with equal weight and a
  symmetric Dirichlet prior of 100 pseudo-transitions per row. Short histories
  and detected breaks fall back to a matrix with 0.6 on the diagonal.
  Environment-specific fits can override the standard estimator.
- **Exponential decay** applies to break diagnostics and conditional estimates.
  The default decay rate is 0.97.
- **N-step projection** — to forecast `h` days ahead, the matrix is raised to
  the `h`-th power via repeated squaring. The resulting row gives regime
  probabilities at the horizon given the current regime.
- **Structural break detection** — the training window is split in half and
  the two sub-matrices are compared via chi-squared divergence. If a break is
  detected, the model falls back to a conservative default matrix and widens
  confidence intervals by 50%.
- **Experimental 4-state sideways split** — an optional override that
  decomposes the sideways regime into chop (high vol, mean-reverting) and coil
  (low vol, accumulating). Activated only when the resulting matrix is
  non-degenerate: all self-loop probabilities must be ≥ 1/3. If this
  ergodicity guard fails, the override is silently skipped and the standard
  3-state matrix is used.

### Ensemble Prediction

Three independent signals contribute to the final distribution:

| Signal | What it measures | Weight mechanism |
|--------|-----------------|------------------|
| **Markov chain** | Regime persistence and transition probabilities | Primary signal — regime-conditional P(up) |
| **HMM (Baum-Welch)** | Latent states from daily log returns | Weighted blend (0.25–0.70 depending on data length and asset) |
| **Momentum ensemble** | Mean-reversion z-score, SMA5/SMA20 crossover, vol compression | Applied as drift adjustment when ≥2 of 3 signals agree |

The momentum ensemble includes multi-lookback confirmation (10d, 20d, 40d). If
all lookbacks agree on direction, the trend is considered robust across
timeframes, which increases the confidence score.

### Regime-Conditional Up-Rates

When computing the conditional probability of a positive return for each
regime, the model uses a **lookforward window** — it checks whether returns
*after* day `i` are positive, not including day `i` itself. This avoids a
circular leak where a bull day would always contribute a positive return to
its own label. The lookforward iterates `j = i+1` to `i+horizon` inclusive,
and the training window is sized so the last valid start index is always
included (`maxStart = n - horizon` with `<` not `<=`).

### Validation

The reported R² compares the price-only Markov drift with the training mean
using `1 − SSE(model) / SSE(benchmark)`. Each training split fits its own
thresholds and transition rule. When at least six non-overlapping horizon
blocks fit, the comparison uses cumulative returns. Otherwise the reported
metric is daily. A zero denominator or insufficient history yields no score.
The second-order bootstrap diagnostic is informational. The full forecast,
including overlays and price calibration, is assessed in walk-forward replay.

### Calibration

Calibration shifts the drift to move P(up) toward a target while retaining
the shape of the survival curve. The shrinkage coefficient κ ranges from
0.15 to 0.55 and depends on the asset, available history and signal agreement.

The target combines the observed up-day rate with the frequency of gains
over the requested horizon, weighted by regime probabilities at the forecast
origin. By default, the horizon-specific component gets 80% weight for ETFs,
65% for equities, 60% for commodities and 40% for crypto.

After shrinkage, a monotonicity pass ensures P(> X) is non-increasing in X,
and a base-rate floor prevents the model from predicting "down" in strongly
bullish markets without strong evidence.

### Confidence Scoring

The prediction confidence score (0–1) combines five base factors plus a
base-rate alignment adjustment. It does not predict whether a forecast is right
(see [Prediction Confidence](#prediction-confidence-01)); it is kept as a
description of how much the model's signals agree.

| Factor | Weight | How it works |
|--------|--------|--------------|
| Decisiveness | 30% | `|P(up) − 0.5| × 2` — distance from coin flip (uses raw, pre-calibration P(up)) |
| Ensemble consensus | 15% | Fraction of momentum/MR/crossover signals that agree (0–3 → 0–1) |
| HMM convergence | 10% | Binary: did Baum-Welch converge? |
| Regime stability | 15% | Consecutive days in the current regime / 20 (saturates at 20 days) |
| Multi-lookback momentum | 10% | Fraction of lookback windows (10d/20d/40d) agreeing on direction |
| Base-rate alignment | +20% / −8% | Boost when the calibrated direction agrees with the empirical base rate; mild penalty when it fights the base rate |

Additional implementation heuristics:

- **Short-horizon crypto with near-zero R²** gets a small additive confidence bump
  before multiplicative penalties.

Penalties / multipliers applied after the weighted sum:

- **Structural break** detected: multiply by 0.6 by default
- **Short-horizon crypto with ≥2 trusted anchors and non-bad R²**: use a lighter
  break penalty of 0.8 instead of 0.6
- **Experimental Phase 4 flag** (`trendPenaltyOnlyBreakConfidence`, backtests only):
  keep the structural-break penalty only for break+trending windows (`bull` /
  `bear`) and skip it for break+`sideways` windows. This is **off by default**
  and does not change the public tool behavior unless explicitly enabled in the
  backtest pipeline.
- **Crypto** asset type: multiply by 0.7, or 0.85 for the short-horizon anchored
  crypto carve-out
- **Commodity** asset type: multiply by 0.85
- **ETF** asset type: multiply by 1.1
- **High volatility** (daily vol > 2%): linear penalty ramping from 1.0 at 2%
  to 0.7 at 8%

The Phase 4 experiment is exposed in metadata as
`trendPenaltyOnlyBreakConfidenceActive`. In the real walk-forward pipeline
validation (6 tickers × 3 horizons, `warmup=120`, `stride=5`), enabling the flag
changed exactly **313 break+sideways** steps and **0 of 874 break+trending**
steps, which confirms the implementation only touched the intended contexts.

`trendPenaltyOnlyBreakConfidenceActive` is **run-level provenance**: it means the
experimental policy was enabled for that prediction run. It does **not** imply
that every flagged step skipped the break penalty; break+trending steps still
retain the default break penalty under this experiment.

---

## Interpreting Results

### Probability Distribution

The `distribution` array is a **survival function** — a set of
`{price, probability}` points where `probability` = P(asset price > this
level at the horizon).

- Sorted ascending by price, with probability non-increasing.
- Covers roughly ±3 standard deviations from the current price (20+ points).
- `P(> currentPrice) > 0.5` → the model leans bullish.
- `P(> currentPrice) < 0.5` → the model leans bearish.

**Example:** If `P(> $580) = 0.73` for SPY at 14 days, the model estimates a
73% chance SPY finishes above $580.

### Probability sensitivity and price intervals

Each strike's `lowerBound` and `upperBound` describe sensitivity to model
perturbations. Their coverage as confidence intervals for probabilities is
unverified. Calibrated decision probabilities and both bounds use the same
transformations at the same price.

The **central price intervals** below were evaluated on 98,564 walk-forward
forecasts over 14 tickers and six horizons from 5 to 30 days. The forecast
volatility multiplier was 1.05.

| Period | 90% interval | 95% interval | 99% interval |
|--------|--------------|--------------|--------------|
| 2021 | 90.7% | 95.0% | 98.9% |
| 2022 (decline) | 89.9% | 95.6% | 99.3% |
| 2023 | 91.5% | 95.6% | 99.1% |
| 2024–25 | 90.5% | 94.9% | 98.9% |
| **All** | **90.6%** | **95.2%** | **99.0%** |

By asset type the 90% interval covered 89.8% (equities) to 92.0% (BTC-USD).

### Action Signals

The `actionSignal` object provides a concrete BUY / HOLD / SELL
recommendation:

| Field | Description |
|-------|-------------|
| `recommendation` | `'BUY'` / `'HOLD'` / `'SELL'` |
| `expectedReturn` | Probability-weighted expected return (e.g., 0.023 = +2.3%) |
| `riskRewardRatio` | Expected upside / expected downside (> 1 favours upside) |
| `confidence` | `'HIGH'` / `'MEDIUM'` / `'LOW'` (conviction relative to threshold) |
| `actionLevels.targetPrice` | Where P(> price) ≈ 30% — profit-taking level |
| `actionLevels.stopLoss` | Where P(> price) ≈ 90% — strong support level |
| `actionLevels.medianPrice` | Where P(> price) ≈ 50% — expected median outcome |
| `actionLevels.bullCase` | 80th-percentile upside |
| `actionLevels.bearCase` | 20th-percentile downside |

**How recommendations are decided:**

- Expected return is computed by integrating over the full distribution
  (trapezoid rule on the survival curve).
- **Dynamic thresholds** scale with asset volatility and horizon:
  `threshold = scaleFactor × dailyVol × √horizon`. This avoids the problem of
  fixed thresholds producing 74% HOLD predictions for low-vol assets.
- `BUY` when expected return exceeds the buy threshold.
- `SELL` when expected return is below the negative sell threshold.
- `HOLD` otherwise.

**Track record:** every BUY/SELL comes with the measured record of that call for
the asset type at the nearest measured horizon (1–30 days; none below 30 measured
calls), in the decision card
and in `diagnostics.callTrackRecord`: how often such calls were right over
2021–2025, next to the share of all days that moved the call's way. For example,
ETF BUY calls at 14 days were right 65% of the time while the price rose on 64%
of all days. The table lives in `markov-distribution/call-track-record-data.ts`
and is regenerated by `long-history-skill.ts track-record`.

### Prediction Confidence (0–1)

A model-agreement score, **not a reliability signal**. On the live-config
benchmark (7,302 forecasts) and 8 held-out tickers (10,998), the score ranked
traded accuracy backwards (AUROC 0.47–0.49): the highest-scored fifth of calls
was the least accurate, and no threshold separated better calls from worse ones
(2026-11-25). Do not filter or size trades by it. If the model abstains or
returns no calibrated distribution, skip the trade.

---

## Measured Accuracy

These are internal price-only recommendations before the tool filters its output.
A SELL counts as correct when the closing price falls or stays flat. See the
[replay results](markov-directional-performance-results.md) for the full 1–30 step
comparison and the calls the tool would actually have shown.

All 14 backtest tickers at 5/7/10/14/20/30 days, daily walk-forward over
2021–2025 with the live settings. Traded calls (BUY/SELL) are scored against
always calling "up" on the same days; P(up) against a coin flip (Brier 0.25).

| Period | Up-moves | Model hit rate | Always "up" | Gap [95% CI] | Brier − 0.25 [95% CI] |
|--------|----------|----------------|-------------|--------------|-----------------------|
| 2021 | 63% | 60.4% | 63.2% | −2.8pp [−3.5, −2.0] | −0.0065 [−0.0111, −0.0006] |
| 2022 (decline) | 43% | 40.2% | 42.6% | −2.4pp [−4.8, −0.2] | +0.0143 [+0.0123, +0.0166] |
| 2023 | 63% | 55.6% | 63.0% | −7.4pp [−8.4, −6.4] | +0.0022 [−0.0017, +0.0061] |
| 2024–25 | 64% | 61.1% | 64.4% | −3.3pp [−4.0, −2.7] | −0.0108 [−0.0133, −0.0075] |
| **All** | 59% | **55.6%** | **59.6%** | **−4.0pp** [−4.6, −3.4] | −0.0018 [−0.0037, +0.0002] |

The model calls "up" most of the time, so its hit rate tracks the share of
up-moves and stays below it in every period. Its probabilities beat a coin flip
in 2021 and 2024–25 and lose to one in the 2022 decline.

Reproduce with `src/tools/finance/backtest/long-history-skill.ts` (`run <ticker>`
for each ticker, then `report`). Earlier versions of this guide reported 63%
aggregate accuracy and 80–93% above confidence 0.4–0.5 from 484 predictions on
2024–25; scored against always calling "up" over 2021–2025, none of that holds.

---

## Per-Asset Results

Across 84 ticker and horizon combinations, no 95% block-bootstrap interval
showed an advantage on either metric. Sixteen cells trailed always calling
"up" on traded accuracy. Four trailed a coin flip on Brier score, TSLA at
7 and 10 days and BTC-USD at 5 and 10 days. Intervals are per comparison.

The per-asset table is in
[`markov-when-to-use.md`](markov-when-to-use.md#per-asset-all-periods-530d).

Earlier versions of this section listed "confirmed canonical coverage" per
asset and horizon, and win rates of 72–89% for confidence ≥ 0.25. Those came
from 2024–25 audits scored against a coin flip; they do not hold over 2021–2025
against always calling "up".

---

## Known Limitations

⚠️ **No directional edge.** Over 2021–2025 no asset and horizon pair showed
a statistically reliable advantage over always calling "up" (see [Measured Accuracy](#measured-accuracy)).

⚠️ **Declining markets.** The model calls "up" most of the time. In 2022
(43% up-moves) its calls were right 40.2% of the time and its probabilities
were worse than a coin flip (Brier +0.0143).

⚠️ **No fundamental data.** The model uses only price history — it cannot
capture earnings surprises, news events, macro announcements, or sector
rotation. Combine with Cramer-Short's other tools (SEC filings, financial metrics,
web search) for a complete picture.

⚠️ **Worse than a coin flip.** AMZN, TSLA and BTC-USD score above a coin
flip's Brier at every measured horizon from 5 to 30 days. Only TSLA 7d and
10d and BTC-USD 5d and 10d have intervals wholly above 0.25.

⚠️ **Horizon limits.** At **45–60d**, average `markovWeight` is near zero, so
those outcomes should not be attributed to the Markov chain signal itself.
Beyond 60d, the chain mixes toward its stationary distribution and loses
directional information.

---

## Backtest Methodology

The model was validated using a **walk-forward backtest** — the same design
used in production, with no look-ahead.

### Design

| Parameter | Value |
|-----------|-------|
| Data | `fixtures/backtest-prices-2021-2025.json` (Yahoo Finance daily closes) |
| History window | Live settings: 83 trading days for equities, 174 for gold, 252 for BTC-USD (with its live break policy) |
| Stride | 1 day (overlapping horizons; CIs use a block bootstrap with block = horizon) |
| Tickers | SPY, QQQ, VOO, VTI, DIA, GLD, IAU, MSFT, NVDA, GOOGL, AMZN, AAPL, TSLA, BTC-USD |
| Horizons | 5, 7, 10, 14, 20, 30 days |
| Forecast steps | ~102,000 |

At each step, the model sees only the trailing history window, makes a
prediction, then walks forward one day. No future data is used at any point.

### Metrics

| Metric | Value (2021–2025) | Description |
|--------|-------------------|-------------|
| Traded hit rate | 55.6% | % of BUY/SELL calls whose direction matched |
| Always "up" on the same days | 59.6% | The baseline the hit rate must beat |
| Brier − 0.25 | −0.0018 [−0.0037, +0.0002] | Mean squared error of P(up) minus a coin flip's |
| Central 90% interval coverage | 90.6% (2022: 89.9%) | % of outcomes inside the interval |

### Stressed Backtests

The model was also tested against synthetic scenarios:

- **Crash** — sudden 20% drawdown
- **V-recovery** — crash followed by sharp rebound
- **Sideways** — extended low-volatility range-bound market
- **Volatility spike** — sudden doubling of daily volatility
- **Regime flip** — abrupt transition from bull to bear (or reverse)

These stress tests validate that confidence intervals widen appropriately, the
structural break detector fires, and the model degrades gracefully rather than
producing dangerously confident wrong predictions.

---

## Code Examples

### Basic Usage

```typescript
import { computeMarkovDistribution } from './tools/finance/markov-distribution.js';

const result = await computeMarkovDistribution({
  ticker: 'SPY',
  horizon: 14,
  currentPrice: 580,
  historicalPrices: prices, // 120+ daily closes, oldest first
  polymarketMarkets: [],   // optional: Polymarket threshold anchors
});

// Action signal
console.log(result.actionSignal.recommendation); // 'BUY' | 'HOLD' | 'SELL'
console.log(result.actionSignal.expectedReturn);  // e.g., 0.023 (2.3%)
console.log(result.actionSignal.riskRewardRatio); // e.g., 1.4

// Model-agreement score (not a reliability signal; do not filter on it)
console.log(result.predictionConfidence); // 0.0 – 1.0

// Full probability distribution (survival curve)
for (const point of result.distribution) {
  console.log(`P(SPY > $${point.price}) = ${(point.probability * 100).toFixed(1)}%`);
}

// Key price levels
const { targetPrice, stopLoss, medianPrice } = result.actionSignal.actionLevels;
console.log(`Target: $${targetPrice}, Stop: $${stopLoss}, Median: $${medianPrice}`);
```

### Reading the Probability at a Specific Price

```typescript
import {
  computeMarkovDistribution,
  interpolateSurvival,
} from './tools/finance/markov-distribution.js';

const result = await computeMarkovDistribution({ /* ... */ });

// What's the probability SPY finishes above $600?
const pAbove600 = interpolateSurvival(result.distribution, 600);
console.log(`P(SPY > $600) = ${(pAbove600 * 100).toFixed(1)}%`);
```

### Inspecting Model Diagnostics

```typescript
const result = await computeMarkovDistribution({ /* ... */ });
const meta = result.metadata;

console.log(`Current regime: ${meta.regimeState}`);
console.log(`HMM converged: ${meta.hmm?.converged}`);
console.log(`Ensemble consensus: ${meta.ensemble.consensus}/3`);
console.log(`Structural break: ${meta.structuralBreakDetected}`);
console.log(`Trend-only break confidence active: ${meta.trendPenaltyOnlyBreakConfidenceActive}`);
console.log(`Sparse states: ${meta.sparseStates.join(', ') || 'none'}`);
console.log(`Goodness-of-fit p-value: ${meta.goodnessOfFit?.pValue.toFixed(3)}`);
console.log(`Out-of-sample R²: ${meta.outOfSampleR2?.toFixed(4)}`);
```

---

## Configuration & Tuning

### Asset Profiles

The model applies per-asset-class parameter overrides. These are selected
automatically based on the ticker symbol.

| Parameter | ETF | Equity | Crypto |
|-----------|-----|--------|--------|
| Kappa multiplier | 0.85× (less shrinkage) | 1.0× (baseline) | 1.3× (more shrinkage) |
| HMM weight multiplier | 1.1× (trust HMM more) | 0.9× | 0.5× (HMM less reliable) |
| Student-t degrees of freedom | 5 (lighter tails) | 4 | 3 (fattest tails) |
| Transition matrix decay rate | 0.97 | 0.96 | 0.94 (faster adaptation) |

The degrees-of-freedom parameter (`ν`, nu) is used in the Student-t survival
function for probability calibration and is resolved from the asset profile.
It is threaded consistently through all internal calls (calibration,
distribution interpolation, and Monte Carlo CI bounds) so the same nu value
applies throughout.

**Recognized tickers:**
- **ETFs:** SPY, QQQ, IWM, DIA, VOO, VTI, GLD, SLV, TLT, XLF, XLK, ARKK,
  and ~40 more common US ETFs.
- **Crypto:** Any ticker containing BTC, ETH, SOL, DOGE, XRP, or ending in
  `-USD` / `USDT`.
- **Equity:** Everything else (default).

### Horizon Guidance

| Horizon | Notes |
|---------|-------|
| 5–30 days | Measured for all 14 tickers over 2021–2025: no horizon beats always calling "up" (see [Per-Asset Results](#per-asset-results)) |
| 45–60 days | Average `markovWeight` is near zero; do not attribute outcomes to the Markov signal |
| 90+ days | Not recommended; the chain loses directional information |

### Default Parameters

All defaults are optimized for the walk-forward backtest and should not need
adjustment for typical use. Key internal defaults:

- **Dirichlet smoothing:** `α = max(0.01, 5/N)` — auto-tuned per window size
- **Transition decay:** 0.94–0.97 depending on asset type
- **Calibration kappa:** 0.15–0.55 (adaptive per prediction)
- **HMM:** 3-state Gaussian HMM, max 50 Baum-Welch iterations, convergence
  threshold 1e-3
- **Minimum data:** 60 returns for HMM fitting, 30 transitions for matrix
  estimation, 120+ daily prices recommended
- **Monte Carlo simulations:** 1,000 per distribution point (for CI bounds)
- **Grid:** 20+ price levels spanning approximately ±3σ from current price

### Experimental Backtest Flags

These switches are for research / backtest plumbing, not the public
`markov_distribution` tool schema. They are disabled unless a caller in the
backtest harness opts in explicitly.

#### `trendPenaltyOnlyBreakConfidence?: boolean`

- **Default (`false`)**: every structural-break window gets the usual confidence
  penalty (`×0.6`, or `×0.8` in the short-horizon anchored-crypto carve-out).
- **Experimental (`true`)**: keep that penalty only when the break window is
  still trending (`bull` / `bear`). If the break window is `sideways`, skip the
  structural-break confidence penalty entirely.
- **Metadata / reporting**: surfaced as
  `metadata.trendPenaltyOnlyBreakConfidenceActive`, propagated into
  `BacktestStep.trendPenaltyOnlyBreakConfidenceActive`, and summarized at the
  report level as run provenance.

**Phase 4 implementation verification (real end-to-end walk-forward, not just
post-hoc rescoring):**

| Slice | Baseline | `trendPenaltyOnlyBreakConfidence=true` |
|-------|----------|----------------------------------------|
| Overall RC @ conf ≥ 0.2 | 64.5% acc / 57.9% cov | **65.4% acc / 65.8% cov** |
| Overall RC @ conf ≥ 0.3 | 62.6% acc / 15.4% cov | **65.5% acc / 28.3% cov** |
| Break-context RC @ conf ≥ 0.2 | 64.9% acc / 54.2% cov | **65.9% acc / 62.9% cov** |
| Break-context RC @ conf ≥ 0.3 | 60.7% acc / 9.4% cov | **65.7% acc / 23.8% cov** |

Those results are directionally consistent with the earlier Phase 3 offline
ablation, but the feature remains **experimental and non-default** until it is
explicitly promoted.

#### `breakFallbackCandidate?: BreakFallbackCandidate`

- **Default (`undefined`)**: structural-break windows keep the current hard
  replacement fallback matrix (`0.60` diagonal / `0.20` off-diagonal).
- **Experimental**: provide a candidate only in backtest / replay harnesses to
  compare alternative structural-break transition handling against the **Phase 4
  baseline**.
- **Supported modes**:
  - `hard`: replace the estimated break-window matrix with the candidate fallback
  - `blended`: interpolate between the estimated matrix and the candidate
    fallback using divergence-bucket severity weights
  - `blended_capped`: same as `blended`, but cap the blend weight
- **Metadata / reporting**:
  - `metadata.breakFallbackCandidateId`
  - `metadata.breakFallbackMode`
  - `BacktestStep.breakFallbackCandidateId`
  - `BacktestStep.breakFallbackMode`

The candidate type is backtest-only and currently lives in
`src/tools/finance/markov-distribution.ts`:

```ts
interface BreakFallbackCandidate {
  id: string;
  mode: 'hard' | 'blended' | 'blended_capped';
  conservativeDiagonal: number;
  profileDiagonals: {
    equity: number;
    etf: number;
    commodity: number;
    crypto: number;
  };
  conservativeWeight: number;
  severityWeights: {
    mild: number;    // divergence in [0.05, 0.10)
    medium: number;  // divergence in [0.10, 0.20)
    high: number;    // divergence >= 0.20
  };
  maxBlendWeight?: number;
}
```

**Phase 5 evaluation result (validated with the current script):** no tested
candidate passed the approved promotion thresholds against the Phase 4 baseline.

The strongest tested candidate on the primary target was:

- `HYB_L025_M050_H075_lambda025`
  - break+trending directional accuracy: **+0.5pp** vs Phase 4
  - non-break directional accuracy: **no change**
  - overall Brier: **+0.0061** worse
  - result: **FAIL** (did not clear the +2.0pp primary target and exceeded the
    Brier guardrail)

#### `divergencePenaltySchedule?: DivergencePenaltySchedule`

- **Default (`undefined`)**: no divergence-weighted adjustment to break confidence.
- **Experimental**: provide a schedule to apply regime-conditional divergence-penalty
  multipliers (mild/medium/high buckets) when a structural break is detected.
- **Metadata / reporting**:
  - `metadata.divergenceWeightedBreakConfidenceActive`
  - `BacktestStep.divergenceWeightedBreakConfidenceActive`

**Phase 6 evaluation result (validated with the current script):** no tested
candidate passed the approved promotion thresholds against the Phase 4 baseline.

All five divergence-penalty schedules produced identical break+trending directional
accuracy to the Phase 4 control (62.9%, Δ=+0.0pp), failing the +1.0pp primary
target.

Summary (validated output):

```text
Candidate comparison:
  DW_M080_M070_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M085_M075_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M090_M075_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M090_M080_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M095_M080_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL

Result: No candidate passed all Phase 6 thresholds.
```

This command writes:

- `.sisyphus/artifacts/phase6-divergence-weighted-confidence.json`

#### `postBreakShortWindow?: boolean`

- **Default (`false`)**: structural-break windows continue to use the full warmup
  length for the transition matrix.
- **Experimental (`true`)**: after a structural break is detected, shrink the
  transition-matrix training window to `postBreakWindowSize` (default: 60) to
  reduce lookback contamination from pre-break regimes.
- **Metadata / reporting**:
  - `metadata.postBreakShortWindowActive`
  - `BacktestStep.postBreakShortWindowActive`

Historical ablation result: negative. `postBreakShortWindow=60` was broadly
harmful across all tested configurations and was not promoted. No standalone
harness file was created; the result is documented here. Phase 8 does not
revisit this parameter.

#### `regimeSpecificSigma?: boolean`

- **Default (`false`)**: horizon volatility uses the usual regime-mixture
  variance.
- **Experimental (`true`)**: when projected regime weights are sufficiently
  concentrated, use the dominant regime's own sigma instead of the mixture sigma.
- **Related threshold**: `regimeSpecificSigmaThreshold?: number` (default `0.60`)
- **Metadata / reporting**:
  - `metadata.regimeSpecificSigmaActive`
  - `BacktestStep.regimeSpecificSigmaActive`

**Phase 7 evaluation result:** negative result. The planned thresholds
(`0.55/0.60/0.70`) were effectively inert in the 6-ticker 7d/14d/30d fixture
universe, and lower thresholds did not produce a credible win. The strongest
observed low-threshold variants produced only tiny directional gains while
slightly worsening Brier and/or coverage, so regime-specific sigma was not
promoted.

#### Warmup-window tuning

The warmup parameter controls how many historical observations feed the Markov
transition matrix. Reducing it changes regime detection, break detection, and
calibration quality at different horizons. Phases 8 and 9 tested warmup
candidates against the Phase 4 control (warmup=120,
trendPenaltyOnlyBreakConfidence=true).

**Phase 8 evaluation result (validated with the current script):**

| Candidate | Δdir | Δbrier | ΔciCov | ΔbrkCtx | ΔnonBrk | Result |
|-----------|------|--------|--------|---------|---------|--------|
| warmup=90 | +1.4pp | −0.0055 | +0.3pp | +1.4pp | +0.0pp | **PASS** |
| warmup=60 | +0.9pp | −0.0007 | −0.1pp | +0.9pp | +0.0pp | **FAIL** |

warmup=60 failed on break+sideways RC@0.2 accuracy (−1.2pp < −1.0pp guardrail).
warmup=90 passed all guardrails and showed per-horizon break-context improvements
at all three horizons (7d +1.4pp, 14d +1.8pp, 30d +1.1pp).

**Winner: warmup=90**

warmup=90 remains **experimental and non-default** in runtime code. It has not
been promoted to production defaults.

**Phase 9 promotion confirmation (validated with the current script):**

Phase 9 re-runs the warmup=90 candidate through the same Phase 8 guardrails as a
standalone confirmation harness, producing a formal promotion verdict artifact.

Validated output:

```text
Overall deltas vs baseline:
  warmup-90          | Δdir=+1.4pp | Δbrier=-0.0055 | ΔciCov=+0.3pp | ΔbrkCtx=+1.4pp | ΔnonBrk=+0.0pp | PASS

Per-horizon break-context deltas:
  warmup-90          | 7d=+1.4pp | 14d=+1.8pp | 30d=+1.1pp

RC@0.2/0.3 deltas (break-context):
  warmup-90          | Δrc020=+2.2pp/+1.5pp | Δrc030=+2.4pp/+1.9pp

Verdict: PROMOTED — warmup=90 passes all Phase 9 confirmation thresholds.
  warmup=90 remains experimental / non-default in runtime code.
```

**Verdict: PROMOTED** (experimental-only confirmation; warmup=90 is not a
production default change).

This command writes:

- `.sisyphus/artifacts/phase9-warmup90-promotion.json`

### Validated usage examples for experimental backtests

These commands were run against the current repository state while updating this
documentation.

#### Phase 4 comparison report

```bash
bun run src/tools/finance/backtest/phase4-trend-penalty-comparison.ts
```

Validated output summary:

```text
Overall:
  baseline   rc@0.2=64.5%/57.9%  rc@0.3=62.6%/15.4%
  experiment rc@0.2=65.4%/65.8%  rc@0.3=65.5%/28.3%

Break-context:
  baseline   rc@0.2=64.9%/54.2%  rc@0.3=60.7%/9.4%
  experiment rc@0.2=65.9%/62.9%  rc@0.3=65.7%/23.8%

Changed steps: 313 (break+chop: 313, break+trending: 0)
```

This command writes:

- `.sisyphus/artifacts/phase4-trend-penalty-comparison.json`

#### Phase 5 hybrid-fallback report

```bash
bun run src/tools/finance/backtest/phase5-hybrid-break-fallback.ts
```

Validated output summary:

```text
Candidate comparison:
  C60                                  | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | CIcov=93.9%
  HYB_L025_M050_H075_lambda025         | trend+brk=63.4% | non-brk=59.4% | Δtrend+brk=+0.5pp | Δbrier=0.0061 | CIcov=94.3%

Result: No candidate passed all Phase 5 thresholds.
```

This command writes:

- `.sisyphus/artifacts/phase5-hybrid-break-fallback.json`

#### Using a candidate directly in a backtest harness

```ts
import { walkForward } from './src/tools/finance/backtest/walk-forward.js';

const candidate = {
  id: 'HYB_L025_M050_H075_lambda025',
  mode: 'blended',
  conservativeDiagonal: 0.60,
  profileDiagonals: { etf: 0.55, equity: 0.60, commodity: 0.65, crypto: 0.70 },
  conservativeWeight: 0.25,
  severityWeights: { mild: 0.25, medium: 0.50, high: 0.75 },
};

const result = await walkForward({
  ticker: 'SPY',
  prices,
  horizon: 14,
  warmup: 120,
  stride: 5,
  trendPenaltyOnlyBreakConfidence: true,
  breakFallbackCandidate: candidate,
});

console.log(result.steps[0]?.breakFallbackCandidateId);
console.log(result.steps[0]?.breakFallbackMode);
```

What to expect:

- `breakFallbackCandidateId` is populated on experiment runs
- `breakFallbackMode` is populated when a candidate is threaded into the run
- this does **not** promote the candidate to production behavior; it only changes
  the backtest / replay experiment path

#### Validating the experimental harnesses

```bash
bun test src/tools/finance/backtest/hybrid-break-fallback.test.ts
bun test src/tools/finance/backtest/phase4-trend-penalty-comparison.test.ts
```

Validated result at the time of writing:

- `hybrid-break-fallback.test.ts`: **11 passing tests**
- `phase4-trend-penalty-comparison.test.ts`: **1 passing integration test**

#### Phase 6 divergence-weighted confidence report

```bash
bun run src/tools/finance/backtest/phase6-divergence-weighted-confidence.ts
```

Validated output summary:

```text
Candidate comparison:
  DW_M080_M070_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M085_M075_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M090_M075_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M090_M080_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL
  DW_M095_M080_H060            | trend+brk=62.9% | non-brk=59.4% | Δtrend+brk=+0.0pp | Δbrier=0.0000 | FAIL

Result: No candidate passed all Phase 6 thresholds.
```

This command writes:

- `.sisyphus/artifacts/phase6-divergence-weighted-confidence.json`

#### Phase 8 warmup-window comparison report

```bash
bun run src/tools/finance/backtest/phase8-warmup-window-comparison.ts
```

Validated output summary:

```text
Overall deltas vs baseline:
  warmup-90        | Δdir=+1.4pp | Δbrier=-0.0055 | ΔciCov=+0.3pp | ΔbrkCtx=+1.4pp | ΔnonBrk=+0.0pp | PASS
  warmup-60        | Δdir=+0.9pp | Δbrier=-0.0007 | ΔciCov=-0.1pp | ΔbrkCtx=+0.9pp | ΔnonBrk=+0.0pp | FAIL
    reasons: break+sideways RC@0.2 accuracy -1.2pp < -1.0pp guardrail

Per-horizon break-context deltas:
  warmup-90        | 7d=+1.4pp | 14d=+1.8pp | 30d=+1.1pp
  warmup-60        | 7d=+0.5pp | 14d=+0.6pp | 30d=+1.6pp

RC@0.2/0.3 deltas (break-context):
  warmup-90        | Δrc020=+2.2pp/+1.5pp | Δrc030=+2.4pp/+1.9pp
  warmup-60        | Δrc020=+1.3pp/+0.9pp | Δrc030=+0.1pp/+2.0pp

Winner: warmup-90
```

This command writes:

- `.sisyphus/artifacts/phase8-warmup-window-comparison.json`

Phase 8 unit tests:

```bash
bun test src/tools/finance/backtest/phase8-warmup-window-comparison.test.ts
```

Validated result: **9 passing tests** (1 integration test filtered by default).

#### Phase 9 warmup=90 promotion confirmation report

```bash
bun run src/tools/finance/backtest/phase9-warmup90-promotion.ts
```

Validated output summary:

```text
Overall deltas vs baseline:
  warmup-90          | Δdir=+1.4pp | Δbrier=-0.0055 | ΔciCov=+0.3pp | ΔbrkCtx=+1.4pp | ΔnonBrk=+0.0pp | PASS

Per-horizon break-context deltas:
  warmup-90          | 7d=+1.4pp | 14d=+1.8pp | 30d=+1.1pp

RC@0.2/0.3 deltas (break-context):
  warmup-90          | Δrc020=+2.2pp/+1.5pp | Δrc030=+2.4pp/+1.9pp

Verdict: PROMOTED — warmup=90 passes all Phase 9 confirmation thresholds.
  warmup=90 remains experimental / non-default in runtime code.
```

This command writes:

- `.sisyphus/artifacts/phase9-warmup90-promotion.json`

Phase 9 unit tests:

```bash
bun test src/tools/finance/backtest/phase9-warmup90-promotion.test.ts
```

Validated result: **6 passing tests** (1 integration test filtered by default).

### Polymarket Anchors

When Polymarket threshold markets are available (e.g., "Will AAPL exceed $200
by March?"), the model uses them as real-money anchors:

- Raw probabilities are corrected for **YES-bias** (multiplicative adjustment
  based on Reichenbach & Walther, 2025).
- Trust scoring based on liquidity and market age filters out thin markets.
- Optional **Kalshi cross-platform validation** flags price levels where
  Polymarket and Kalshi disagree by more than 5 percentage points.
- When anchors are available, the distribution blends Markov projections with
  anchor probabilities, weighted by the spectral gap (mixing time) of the
  transition matrix.

The model works without any Polymarket data — pass an empty array for
`polymarketMarkets` to use pure Markov + HMM + momentum signals.

---

## Day-by-Day Price Trajectory

Each simulated path moves between regimes using the transition row for its
previous state. Daily price means, probabilities of exceeding spot and
percentiles use the same paths. Displayed ranges can widen for uncertainty
and to preserve the preceding day's width. The separately calibrated
terminal forecast can differ because it includes adjustments such as anchors.

A trajectory table is produced **only when the model can return a calibrated
distribution for the requested asset and horizon**. If the model abstains
(because trusted anchors are missing or the signal is too weak), the tool
returns a summary instead of a trajectory table. See
[Trajectory Limitations](#trajectory-limitations) below.

### Usage

Set `trajectory: true` when calling the tool. Optionally specify `trajectoryDays`
(1–30, defaults to the horizon value):

```
"Give me a 14-day price trajectory for SPY"
"Show me day-by-day IAU forecast for the next 20 days"
```

When the run emits a calibrated distribution, the tool returns a full day-by-day
table; when it abstains, it returns a qualitative summary instead. Either way the
direction carries no measured edge (see [Measured Accuracy](#measured-accuracy));
read the interval.

### Output Format (illustrative example)

```
═══ 14-DAY PRICE TRAJECTORY: SPY ═══
Current: $520.50 | Regime: bull | Confidence: 0.32

Day │ Expected │     90% CI Range    │ P(up) │ Return
────┼──────────┼─────────────────────┼───────┼────────
  1 │  $521.10 │ $515.20 – $527.00   │   54% │ +0.12%
  3 │  $523.50 │ $509.80 – $537.20   │   58% │ +0.58%
  5 │  $525.60 │ $505.00 – $546.20   │   61% │ +0.98%
  7 │  $527.70 │ $500.30 – $555.10   │   63% │ +1.38%
 14 │  $534.20 │ $488.10 – $580.30   │   68% │ +2.63%

📈 Trend: Bullish drift, CI widens ~$6.50/day
⚠️  Point estimates are probability-weighted means, not forecasts.
    The CI range is the honest measure of uncertainty.
```

> This example is illustrative, not a guaranteed output format. Actual values
> will vary by run date, asset, and market conditions.

### Columns Explained

| Column | Description |
|--------|-------------|
| **Day** | Trading days from today (1 = tomorrow) |
| **Expected** | Regime-weighted expected price (mean of Monte Carlo paths) |
| **90% CI Range** | 5th–95th percentiles with any widening described above |
| **P(up)** | Probability price exceeds current price at this horizon |
| **Return** | Cumulative expected return from current price |

### How It Works

1. **Shared Monte Carlo paths**: 1,000 random walks are generated using Student-t
   variates (fat tails, ν determined by regime). Each path is sampled at every day.
2. **Analytical drift/vol**: At each day d, `computeHorizonDriftVol(d, ...)` provides
   the regime-weighted drift and volatility from the transition matrix. The
   volatility term includes both within-regime variance (`E[σ²]`) and the
   between-regime variance of mean returns (`Var(μ)`), so mixed-regime
   forecasts appropriately widen to reflect regime uncertainty.
3. **CI bounds**: 5th and 95th percentiles of the Monte Carlo price distribution at day d.
4. **P(up)**: From the Student-t survival function `S(currentPrice; drift_d, vol_d)`.
5. **Regime**: Most likely regime state from `P^d` (d-step transition matrix).

### Key Properties

- **CI widths monotonically increase** — uncertainty grows with time (guaranteed by
  shared random walks).
- **Compatible with calibration** — the drift-based calibration preserves the S-shape
  of the survival curve at each day.
- **Maximum 30 days** — beyond this, weekly or monthly summaries would be more useful.
  For longer horizons, use the standard single-snapshot mode.

### Interpreting the Trajectory

- **P(up) near 50%**: No strong directional signal — focus on the CI range.
- **P(up) > 60%**: Moderate bullish signal. The expected price is above current.
- **Wide CI**: High uncertainty — the range matters more than the point estimate.
- **Narrow CI**: Relatively stable asset — the expected price is more meaningful.

### Limitations

- Trajectory assumes **no regime changes** within the forecast window. For volatile
  assets (BTC, TSLA), a regime flip mid-trajectory is possible but not modeled.
- **Day 1-2 signals are very weak** — P(up) will be close to 50% for most assets.
- The trajectory is **not a prediction** — it's a probability-weighted projection.
  Always quote the CI range, not just the expected price.

### Trajectory Limitations

- **Unsupported assets or horizons** may return an abstain or a qualitative summary
  instead of a trajectory table. When this happens, do not treat the summary as a
  Markov edge.
- **Trajectory availability is conditional**: a trajectory table is only produced
  when the model has sufficient data, a calibrated distribution, and trusted
  anchors for the requested asset/horizon. If any of these are missing, the tool
  falls back to a summary or abstains entirely.
