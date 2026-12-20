import { expect, it } from 'bun:test';
import { chartToDailyCloses } from '../../../../scripts/build-backtest-prices-long.js';
import { schedule } from './direction-replay.js';

it('retains numerical source closes only for an explicit research export', () => {
  const chart = { meta: { gmtoffset: 0 }, timestamp: [0, 86400, 172800],
    indicators: { quote: [{ close: [1.001, null, 1.004] }] } };
  expect(chartToDailyCloses(chart)).toEqual({ dates: ['1970-01-01','1970-01-03'], closes: [1,1] });
  expect(chartToDailyCloses(chart, true).closes).toEqual([1.001,1.004]);
});

it('rejects invalid trading dates that Date.parse normalizes', () => {
  expect(() => schedule({ dates: ['2023-02-29','2023-03-02'], closes: [1,2] }, [1], 1, 0)).toThrow();
});

it('reindexes the dated history without changing the short snapshot or looking ahead', async () => {
  const { datedSchedule } = await import('./long-history-replay.js');
  const data = { dates: ['01','02','03','04','05'].map(n => '2025-01-' + n),
    closes: [1,2,3,4,5], width: 2, start: 3, horizons: [1], prefix: ['a','b','c','d','e'] };
  const first = datedSchedule(data)[0];
  expect(first.prefix).toBe('d');
  expect(first.date).toBe('2025-01-04');
  data.closes[4] = 1;
  data.closes[0] = 3;
  data.prefix[3] = 'new';
  const after = datedSchedule(data)[0];
  expect(after.y).not.toBe(first.y);
  expect(after.snapshot).toBe(first.snapshot);
  expect(after.prefix).not.toBe(first.prefix);
  data.closes[2] = 33;
  expect(datedSchedule(data)[0].snapshot).not.toBe(first.snapshot);
  expect(() => datedSchedule({ ...data, prefix: [] })).toThrow();
});

it('records the actual pre-Platt floor for the input eligibility check', async () => {
  const { replayMarkovTool } = await import('../markov-distribution.js');
  const prices = Array.from({length: 83}, (_,i) => 100 + 5*Math.sin(i/4));
  const { fits } = await replayMarkovTool({ ticker: 'SPY', historicalPrices: prices, horizon: 1,
    currentPrice: prices.at(-1), trajectory: false, polymarketMarkets: [] },
  { randomState: 42, referenceTimeMs: Date.UTC(2025,1,1) });
  expect(fits[0].pUpFloor).toBeGreaterThanOrEqual(.35);
  expect(fits[0].pUpFloor).toBeLessThan(1);
});

it('isolates learned transition rows in every fit and validation split', async () => {
  const { replayMarkovTool } = await import('../markov-distribution.js');
  const prices = (await Bun.file(import.meta.dir + '/../fixtures/backtest-prices-2021-2025.json').json()).tickers.SPY.closes;
  const run = (t: number, marginalTransitions?: boolean) => replayMarkovTool({
    ticker: 'SPY', historicalPrices: prices.slice(t-82,t+1), currentPrice: prices[t],
    horizon: 1, trajectory: false, polymarketMarkets: [],
  }, { randomState: 42, referenceTimeMs: 1, marginalTransitions });
  const control = await run(115);
  expect((await run(115, false)).forecast).toEqual(control.forecast);
  const a = await run(115,true), b = await run(145,true);
  expect(a.forecast.distribution).toEqual(control.forecast.distribution);
  expect(a.fits[0].transitions?.map(x => [x.branch,x.changed])).toEqual([['break',false],['ordinary',true]]);
  expect(b.fits[0].transitions?.map(x => [x.branch,x.changed])).toEqual([['ordinary',true],['break',false]]);
  expect(b.forecast.metadata.outOfSampleR2).toBe((await run(145)).forecast.metadata.outOfSampleR2);
  expect(b.forecast.distribution).not.toEqual((await run(145)).forecast.distribution);
  const fit = b.fits[0].transitions![0];
  expect(fit.mass.reduce((a,b) => a+b,0)).toBe(81);
  expect(fit.after[0]).toEqual(fit.after[1]);
  expect(fit.after[0]).toEqual(fit.after[2]);
});

it('keeps rerun triggers and traces both fits without applying the intervention to anchors', async () => {
  const { replayMarkovTool } = await import('../markov-distribution.js');
  const prices = [65000];
  for (let i=1; i<252; i++) prices.push(Math.round(prices[i-1]*(i<200 && i%2 ? .98 : 1.02)*100)/100);
  const input = { ticker: 'BTC-USD', historicalPrices: prices, currentPrice: prices.at(-1), trajectory: false,
    horizon: 1, polymarketMarkets: [] };
  const options = { randomState: 42, referenceTimeMs: 1, marginalTransitions: true };
  for (const h of [1,2,3]) {
    const { fits } = await replayMarkovTool({ ...input, horizon: h }, options);
    expect(fits.length).toBe(2);
    for (const fit of fits) expect(fit.transitions?.[0].observations).toBe(fit.closes-1);
  }
  await expect(replayMarkovTool({ ...input, polymarketMarkets: [{ question:'BTC', probability:.5 }] },
    options)).rejects.toThrow(/price-only/);
});
