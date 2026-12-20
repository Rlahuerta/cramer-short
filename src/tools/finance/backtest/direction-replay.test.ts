import { describe, expect, it } from 'bun:test';
import * as markov from '../markov-distribution.js';
import { anchorsAtFromHistory } from './polymarket-anchor-history.js';

const clock = Date.parse('2025-02-01T23:59:59Z');
const replay = { referenceTimeMs: clock, randomState: 42 };
const prices = [65000];
for (let i = 1; i < 252; i++) {
  prices.push(Math.round(prices[i - 1] * (i < 200 && i % 2 ? 0.98 : 1.02) * 100) / 100);
}
const input = {
  ticker: 'BTC-USD', horizon: 1, historicalPrices: prices, currentPrice: prices.at(-1)! * 1.03,
  trajectory: false, polymarketMarkets: [],
};

describe('offline wrapper replay', () => {
  it('refuses incomplete history instead of fetching, and allows a genuinely empty market snapshot', async () => {
    await expect(markov.replayMarkovTool({ ...input, historicalPrices: [] }, replay)).rejects.toThrow(/history/);
    const { forecast, output, fits } = await markov.replayMarkovTool({ ...input, ticker: 'SPY' }, replay);
    expect(output.canonical.actionSignal).toBeNull();
    expect(output.canonical.diagnostics.status).toBe('abstain');
    expect(output.canonical.diagnostics.anchorWeight).toBe(0);
    expect(output.canonical.diagnostics.markovWeight).toBe(1);
    expect(forecast.currentPrice).toBe(input.currentPrice);
    expect(fits[0].action.buy).toBeLessThan(forecast.actionSignal.buyThreshold);
    expect(fits[0].posterior.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(fits[0].mature).toBe(250);
  });

  it('preserves the full-window eligibility boundary and the two fits on BTC breaks', async () => {
    for (const [horizon, width] of [[1, 60], [2, 120], [3, 45], [14, 0]]) {
      for (const n of [251, 252]) {
        const { forecast, output, fits } = await markov.replayMarkovTool({
          ...input, horizon, historicalPrices: prices.slice(-n),
        }, replay);
        const rerun = n === 252 && width > 0;
        expect(fits.map(f => f.closes)).toEqual(rerun ? [252, width] : [n]);
        expect(forecast.currentPrice).toBe(input.currentPrice);
        expect(output.canonical.diagnostics.btcShortHorizonRerunTriggered).toBe(rerun);
        expect(forecast.actionSignal.recommendation).toBe(fits.at(-1)!.recommendation);
        expect(forecast.actionSignal.expectedReturn).toBe(fits.at(-1)!.mean);
        expect(forecast.metadata.outOfSampleR2).toBe(fits[0].r2);
      }
    }
  });

  it('ignores future quotes and metadata of markets that have not opened', async () => {
    const market = { question: 'Will Bitcoin be above $100,000?', createdAt: '2025-02-02',
      endDate: '2025-02-04', daily: { '2025-02-01': 0.4, '2025-02-02': 0.6 }, volume: 300 };
    const run = async () => {
      const snapshot = anchorsAtFromHistory(['2025-02-01'], [market])(0);
      return markov.replayMarkovTool({ ...input, polymarketMarkets: snapshot.markets }, replay);
    };
    const before = await run();
    market.daily['2025-02-02'] = 0.99;
    market.volume = 100000;
    market.createdAt = '2025-02-03';
    expect((await run()).forecast.distribution).toEqual(before.forecast.distribution);
  });
});

it('freezes origin, settlement, input identity, and price ties independently of forecast output', async () => {
  const { schedule } = await import('./direction-replay.js');
  const data = { closes: [5, 6, 6, 7, 6, 7], dates: ['01','02','05','06','07','08'].map(d => '2025-01-' + d) };
  const expected = schedule(data, [2], 2, 2);
  expect(() => schedule(data, [0], 2, 2)).toThrow();
  expect(() => schedule(data, [1.5], 2, 2)).toThrow();
  expect(expected.map(({ t, date, settle, spot, realized, y }) => [t, date, settle, spot, realized, y])).toEqual([
    [2, '2025-01-05', '2025-01-07', 6, 6, 0],
    [3, '2025-01-06', '2025-01-08', 7, 7, 0],
  ]);
  data.closes[4] = 9;
  expect(schedule(data, [2], 2, 2)[0].snapshot).toBe(expected[0].snapshot);
  data.closes[1] = 3;
  expect(schedule(data, [2], 2, 2)[0].snapshot).not.toBe(expected[0].snapshot);
  data.dates[1] = data.dates[0];
  expect(() => schedule(data, [2], 2, 2)).toThrow();
});

it('pools only mature gain labels with their original decay and keeps the daily base component', async () => {
  const close = [100, 99, 101, 100, 98];
  const { computeGainRates } = await import('../markov-distribution/regime.js');
  const g = computeGainRates(['bear', 'bull', 'bear', 'bear'], [0,0,0,0], 2, 0.5, close);
  expect(g.rates).toEqual({ bear: 1, bull: 0, sideways: 0.5 });
  expect(g.pooled).toBeCloseTo(1 / 3);
  expect(computeGainRates(['bull'], [0], 2).pooled).toBe(0.5);
  const historicalPrices = Array.from({ length: 83 }, (_, i) => 100 + 5 * Math.sin(i / 4) + i / 20);
  const run = async (gain?: 'pooled' | 'half') => markov.replayMarkovTool({
    ...input, ticker: 'SPY', historicalPrices, currentPrice: historicalPrices.at(-1), horizon: 30,
  }, { ...replay, gain });
  const a = (await run()).fits[0], b = (await run('pooled')).fits[0], c = (await run('half')).fits[0];
  const q = historicalPrices.slice(1,53).filter((x,i) => historicalPrices[i+31] > x).length / 52;
  const daily = historicalPrices.slice(1).filter((x,i) => x > historicalPrices[i]).length / 82;
  expect(a.mature).toBe(52);
  expect(b.center).toBeCloseTo(0.8 * q + 0.2 * daily, 12);
  expect(b.center).not.toBe(a.center);
  expect(c.center).toBeCloseTo((a.center + b.center) / 2, 12);
  expect(a.raw).toBe(b.raw);
});

it('applies break candidates to the affected training slice only and leaves BTC unchanged', async () => {
  const fixture = await Bun.file(import.meta.dir + '/../fixtures/backtest-prices-2021-2025.json').json();
  const run = (t: number, nonBtcBreak?: 'frequency' | 'refit') => markov.replayMarkovTool({
    ...input, ticker: 'SPY', historicalPrices: fixture.tickers.SPY.closes.slice(t-82,t+1),
    currentPrice: fixture.tickers.SPY.closes[t],
  }, { ...replay, nonBtcBreak });
  // These windows contain a final break only, a validation break only, then neither.
  for (const candidate of ['frequency', 'refit'] as const) {
    const final = await run(115, candidate), split = await run(145, candidate);
    const refFinal = await run(115), refSplit = await run(145);
    expect(final.fits[0].breakDetected).toBe(true);
    expect(final.fits[0].r2).toBe(refFinal.fits[0].r2);
    expect(final.forecast.rawDistribution).not.toEqual(refFinal.forecast.rawDistribution);
    expect(split.fits[0].breakDetected).toBe(false);
    expect(split.fits[0].r2).not.toBe(refSplit.fits[0].r2);
    expect(split.forecast.rawDistribution).toEqual(refSplit.forecast.rawDistribution);
    expect((await run(83, candidate)).forecast).toEqual((await run(83)).forecast);
    const btc = await markov.replayMarkovTool(input, { ...replay, nonBtcBreak: candidate });
    expect(btc.forecast).toEqual((await markov.replayMarkovTool(input, replay)).forecast);
  }
});

it('evaluates the next state with thresholds from the prefix and applies neither change to BTC', async () => {
  const { stateForecast } = await import('./direction-states.js');
  const fixture = await Bun.file(import.meta.dir + '/../fixtures/backtest-prices-2021-2025.json').json();
  const prices = fixture.tickers.SPY.closes.slice(33,116);
  const a = stateForecast('SPY', prices, 1);
  const b = stateForecast('SPY', prices, 1000);
  expect(a.break).toBe(true);
  expect(a.current).toEqual(b.current);
  expect(a.observed).not.toBe(b.observed);
  expect(a.frequency).toEqual(a.unconditional);
  expect(a.refit).not.toEqual(a.current);
  expect(stateForecast('IAU', prices, 1).threshold).toBe(.12);
  const btc = stateForecast('BTC-USD', input.historicalPrices, 1);
  expect(btc.break).toBe(true);
  expect(btc.frequency).toEqual(btc.current);
  expect(btc.refit).toEqual(btc.current);
});
