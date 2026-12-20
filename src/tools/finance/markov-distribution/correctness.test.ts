import { describe, expect, it } from 'bun:test';
import {
  calibrateProbabilities, computeActionLevels, computeActionSignal, computeBaseRateFloor, computeMarkovDistribution,
  computeScenarioProbabilities, isCompositeValidationAcceptable, markovDistributionTool,
} from '../markov-distribution.js';
import { computeHorizonDriftVol, computeTrajectory, interpolateDistribution } from './confidence-intervals.js';
import { jumpDriftCompensator } from '../jump-diffusion.js';
import { estimateForecastTransitionMatrix, stationaryDistribution } from './transition.js';
import { baumWelch, forward } from '../hmm.js';
import { computeR2OS } from './diagnostics.js';

const alternating = [100];
for (let i = 0; i < 401; i++) alternating.push(alternating.at(-1)! * Math.exp(i % 2 ? -0.01 : 0.01));

describe('forecast correctness', () => {
  for (const horizon of [1, 2, 3]) {
    it(`preserves the caller's quote during the ${horizon}-day BTC break rerun`, async () => {
      const prices = [65000];
      for (let i = 1; i < 252; i++) {
        const shock = i < 200 ? (i % 2 ? 0.02 : -0.02) : 0.01 * Math.sin(i * 0.36) + 0.004;
        prices.push(prices.at(-1)! * (1 + shock));
      }
      const currentPrice = prices.at(-1)! * 1.03;
      const input = markovDistributionTool.schema.parse({
        ticker: 'BTC-USD', horizon, historicalPrices: prices, currentPrice,
        polymarketMarkets: [{ question: 'No matching threshold', probability: 0.5, volume: 0 }],
      });
      const { canonical, decisionDistribution } = JSON.parse(await markovDistributionTool.func(input)).data;
      expect(canonical.diagnostics.btcShortHorizonRerunTriggered).toBe(true);
      expect(canonical.currentPrice).toBe(currentPrice);
      expect(canonical.diagnostics.status).toBe('ok');
      expect(canonical.scenarios).toEqual(computeScenarioProbabilities(decisionDistribution, currentPrice));
      expect(canonical.actionSignal.actionLevels).toEqual(computeActionLevels(decisionDistribution, currentPrice));
      for (const point of decisionDistribution) {
        expect(point.lowerBound).toBeLessThanOrEqual(point.probability);
        expect(point.upperBound).toBeGreaterThanOrEqual(point.probability);
      }
    });
  }

  it('uses the origin regime for gains following a bull day', async () => {
    const result = await computeMarkovDistribution({
      ticker: 'SPY', historicalPrices: alternating, currentPrice: alternating.at(-1)!,
      horizon: 1, polymarketMarkets: [], randomState: 42,
    });
    expect(result.metadata.regimeState).toBe('bull');
    expect(result.scenarios.pUp).toBeLessThan(0.5);
  });

  it('keeps calibrated decisions on the same curve and reports coherent probability bands', async () => {
    const result = await computeMarkovDistribution({
      ticker: 'SPY', historicalPrices: alternating, currentPrice: alternating.at(-1)!,
      horizon: 1, polymarketMarkets: [], randomState: 42,
    });
    for (const p of result.decisionDistribution) {
      expect(p.lowerBound).toBeLessThanOrEqual(p.probability);
      expect(p.upperBound).toBeGreaterThanOrEqual(p.probability);
    }
    expect(result.decisionDistribution).toEqual(result.distribution);
  });

  it('does not use a fit p-value as a crypto forecast gate', () => {
    const opts = { assetType: 'crypto', horizon: 7, validationMetric: 'horizon_return', outOfSampleR2: -0.055,
      anchorCoverage: { quality: 'good', trustedAnchors: 2 } } as const;
    expect(isCompositeValidationAcceptable({ ...opts, goodnessOfFit: { passes: false } }))
      .toBe(isCompositeValidationAcceptable({ ...opts, goodnessOfFit: { passes: true } }));
  });
});

const persistent = [[0.945, 0.045, 0.01], [0.045, 0.945, 0.01], [0.495, 0.495, 0.01]];
const mixture = { bull: 0.495, bear: 0.495, sideways: 0.01 };
const stats = {
  bull: { meanReturn: 0.01, stdReturn: 0.002 },
  bear: { meanReturn: -0.01, stdReturn: 0.002 },
  sideways: { meanReturn: 0, stdReturn: 0.002 },
};

it('includes persistent-state autocovariance in the cumulative return variance', () => {
  const result = computeHorizonDriftVol(10, persistent, stats, 'bull', 0, undefined, mixture);
  let variance = 10 * (0.99 * 0.01 ** 2 + 0.002 ** 2);
  for (let k = 1; k < 10; k++) variance += 2 * (10 - k) * 0.99 * 0.01 ** 2 * 0.9 ** k;
  expect(result.sigma_n).toBeCloseTo(1.05 * Math.sqrt(variance), 12);
});

it('uses each day’s variance, including GARCH scale, on a deterministic cycle', () => {
  const cycle = [[0, 1, 0], [0, 0, 1], [1, 0, 0]];
  const result = computeHorizonDriftVol(2, cycle, { ...stats, bear: { meanReturn: -0.01, stdReturn: 0.04 } },
    'bull', 0, undefined, undefined, false, undefined, [2, 1]);
  expect(result.sigma_n).toBeCloseTo(1.05 * Math.hypot(0.08, 0.002), 12);
});

it('samples persistent state paths instead of independent daily mixtures', () => {
  const point = computeTrajectory(100, 10, persistent, stats, 'bull', 0, undefined, 1000, 5,
    undefined, mixture, undefined, undefined, 1, 7)[9];
  expect(point.lowerBound).toBeLessThan(91);
  expect(point.upperBound).toBeGreaterThan(110);
});

it('reports mean and up probability of the same simulated Bernoulli jumps', () => {
  const flat = { meanReturn: 0, stdReturn: 0 };
  const jumps = [{ id: 'binary', dailyIntensity: 0.2, meanLogJump: 0.1, stdLogJump: 0 }];
  const point = computeTrajectory(100, 1, persistent, { bull: flat, bear: flat, sideways: flat },
    'bull', 0, undefined, 5000, 5, undefined, undefined, jumps, undefined, 1, 42)[0];
  expect(point.pUp).toBeCloseTo(0.2, 1);
  expect(Math.abs(point.expectedPrice - 100)).toBeLessThan(0.25);
  expect(jumpDriftCompensator(jumps)).toBeCloseTo(Math.log1p(0.2 * Math.expm1(0.1)), 14);
});

it('solves periodic and slowly mixing irreducible chains', () => {
  for (const step of [1, 0.001]) {
    const p = [[0, 0.5, 0.5], [1, 0, 0], [1, 0, 0]].map((row, i) =>
      row.map((x, j) => step * x + (i === j ? 1 - step : 0)));
    const pi = stationaryDistribution(p);
    for (const [i, expected] of [0.5, 0.25, 0.25].entries()) expect(pi[i]).toBeCloseTo(expected, 10);
  }
  expect(() => stationaryDistribution([[NaN, 1], [1, 0]])).toThrow(/finite/);
});

it('reports the likelihood of returned parameters when EM stops at the iteration cap', () => {
  const x = Array.from({ length: 100 }, (_, i) => 0.01 * Math.sin(i / 6) + 0.002 * Math.cos(i));
  const result = baumWelch(x, 2, 1);
  expect(result.converged).toBe(false);
  expect(result.logLikelihood).toBeCloseTo(forward(x, result.params).logLikelihood, 10);
});

it('uses the causal benchmark error as R² denominator, with null for a perfect baseline', () => {
  expect(computeR2OS([1, 3], [1, 2], [0, 0])).toBeCloseTo(0.9, 12);
  expect(computeR2OS([1, 1], [2, 2], [1, 1])).toBeNull();
});

it('refits conditional transitions inside the BTC validation splits', async () => {
  const prices = (await import('../fixtures/backtest-prices.json')).default.tickers['BTC-USD'].closes.slice(0, 252);
  const input = {
    ticker: 'BTC-USD', horizon: 7, historicalPrices: prices, currentPrice: prices.at(-1)!,
    polymarketMarkets: [], btcReturnThresholdMultiplier: 0.6771, transitionDecayOverride: 0.9494,
    btcBreakDivergenceThreshold: 0.15,
  };
  const base = await computeMarkovDistribution(input);
  const conditional = await computeMarkovDistribution({ ...input, useMetaRegime: true, useConditionalTransitions: true });
  expect(conditional.metadata.outOfSampleR2).not.toEqual(base.metadata.outOfSampleR2);
});

it('does not inject regime persistence into a balanced transition history', () => {
  // A cycle covering all nine directed pairs exactly once.
  const cycle = ['bull', 'bull', 'bear', 'bull', 'sideways', 'bear', 'bear', 'sideways', 'sideways'] as const;
  const matrix = estimateForecastTransitionMatrix([...cycle, ...cycle, ...cycle, ...cycle, 'bull']);
  for (const row of matrix) for (const v of row) expect(v).toBeCloseTo(1 / 3, 10);
});

it('gives finite degenerate bounds when probability sampling is disabled', () => {
  const dist = interpolateDistribution(100, 1, persistent, stats, 'bull', [], 0.9, 20, 0);
  for (const p of dist) expect([p.lowerBound, p.upperBound]).toEqual([p.probability, p.probability]);
});

it('scales the minimum action threshold with the same factor as forecast drift', () => {
  const signal = (price: number, scale: number) => computeActionSignal(
    [price - 0.1, price + 0.1].map((p, i) => ({
      price: p, probability: 1 - i, lowerBound: 1 - i, upperBound: 1 - i, source: 'markov',
    })), 100, undefined, undefined, 1, 0.004, undefined, 'etf', scale,
  );
  expect(signal(100.08, 1).recommendation).toBe('HOLD');
  expect(signal(100.08, 0.5).recommendation).toBe('BUY');
  expect(signal(99.92, 0.5).recommendation).toBe('SELL');
  expect(signal(100.04, 0.5).recommendation).toBe('HOLD');
});

it('keeps the probability floor below the capped calibration target', () => {
  const { pUpFloor, bearMargin } = computeBaseRateFloor(0.95, 0.99, false, 7);
  expect(pUpFloor).toBeCloseTo(0.8 - bearMargin, 12);
});

it('does not let a long return tail override clearly opposite odds', () => {
  for (const direction of [1, -1]) {
    const center = 100 + direction;
    const points = [center - 0.1, center + 0.1].map((price, i) => ({
      price, probability: 1 - i, lowerBound: 1 - i, upperBound: 1 - i, source: 'markov' as const,
    }));
    const scenarios = { ...computeScenarioProbabilities(points, 100), pUp: direction > 0 ? 0.4 : 0.6 };
    expect(computeActionSignal(points, 100).recommendation).toBe(direction > 0 ? 'BUY' : 'SELL');
    expect(computeActionSignal(points, 100, undefined, undefined, 30, undefined, scenarios).recommendation).toBe('HOLD');
  }
});

it('keeps bounds coherent when fallback calibration repairs non-monotone inputs', () => {
  const [first, second] = calibrateProbabilities([0.15, 0.85].map((p, i) => ({
    price: 90 + 10 * i, probability: p, lowerBound: p, upperBound: p, source: 'markov',
  })));
  expect(first.probability).toBe(second.probability);
  expect(first.upperBound).toBeGreaterThanOrEqual(first.probability);
});
