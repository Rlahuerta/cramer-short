/**
 * Tests for the async functions in auto-store.ts.
 * Uses the injectable _getManager parameter to avoid module-level mock contamination.
 */

import { FIXED_TEST_DATE, FIXED_TEST_NOW_MS, deterministicRandom, nextTestId } from '@/utils/test-determinism.js';
import { mock, describe, it, expect, beforeEach, afterEach, setSystemTime } from 'bun:test';
// Import from auto-store-core.ts — deliberately separate from auto-store.ts so that
// mock.module('../memory/auto-store.js', stubs) in controller tests never contaminates here.
import { seedWatchlistEntriesCore as seedWatchlistEntries, autoStoreFromRunCore as autoStoreFromRun } from './auto-store-core.js';

beforeEach(() => {
  setSystemTime(FIXED_TEST_DATE);
});

afterEach(() => {
  setSystemTime();
});

// ---------------------------------------------------------------------------
// Shared mock setup
// ---------------------------------------------------------------------------

const mockStoreInsight = mock(async (_opts: unknown) => undefined);
const mockRecallByTicker = mock((_ticker: string): unknown[] => []);

const mockGetFinancialStore = mock(() => ({
  storeInsight: mockStoreInsight,
  recallByTicker: mockRecallByTicker,
}));

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const mockManagerGet = mock(async () => ({
  getFinancialStore: mockGetFinancialStore,
})) as any;

beforeEach(() => {
  mockStoreInsight.mockClear();
  mockRecallByTicker.mockClear();
  mockGetFinancialStore.mockClear();
  mockManagerGet.mockClear();

  mockRecallByTicker.mockImplementation(() => []);
  mockGetFinancialStore.mockImplementation(() => ({
    storeInsight: mockStoreInsight,
    recallByTicker: mockRecallByTicker,
  }));
  mockManagerGet.mockImplementation(async () => ({
    getFinancialStore: mockGetFinancialStore,
  }));
  mockStoreInsight.mockImplementation(async () => undefined);
});

// ---------------------------------------------------------------------------
// seedWatchlistEntries
// ---------------------------------------------------------------------------

describe('seedWatchlistEntries', () => {
  it('opens storage to reconcile an empty watchlist', async () => {
    await seedWatchlistEntries([], mockManagerGet);
    expect(mockManagerGet).toHaveBeenCalledTimes(1);
    expect(mockStoreInsight).not.toHaveBeenCalled();
  });

  it('stores an insight for a ticker with no existing record', async () => {
    await seedWatchlistEntries([{ ticker: 'AAPL' }], mockManagerGet);
    expect(mockManagerGet).toHaveBeenCalledTimes(1);
    expect(mockStoreInsight).toHaveBeenCalledTimes(1);
    const call = mockStoreInsight.mock.calls[0]![0] as { ticker: string; source: string; tags: string[] };
    expect(call.ticker).toBe('AAPL');
    expect(call.source).toBe('watchlist');
    expect(call.tags).toContain('source:watchlist');
    expect(call.tags).toContain('ticker:AAPL');
  });

  it('includes cost basis and shares in the content when provided', async () => {
    await seedWatchlistEntries([{ ticker: 'TSLA', costBasis: 250, shares: 10 }], mockManagerGet);
    const call = mockStoreInsight.mock.calls[0]![0] as { content: string };
    expect(call.content).toContain('cost basis $250');
    expect(call.content).toContain('10 shares');
  });

  it('skips tickers that already have a watchlist record', async () => {
    mockRecallByTicker.mockImplementation(() => [
      { source: 'watchlist', tags: ['source:watchlist', 'ticker:MSFT'] },
    ]);
    await seedWatchlistEntries([{ ticker: 'MSFT' }], mockManagerGet);
    expect(mockStoreInsight).not.toHaveBeenCalled();
  });

  it('processes multiple entries, skipping already-stored ones', async () => {
    mockRecallByTicker.mockImplementation((ticker: string) => {
      if (ticker === 'GOOG') return [{ source: 'watchlist', tags: ['source:watchlist'] }];
      return [];
    });
    await seedWatchlistEntries([{ ticker: 'AAPL' }, { ticker: 'GOOG' }, { ticker: 'META' }], mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(2);
  });

  it('does not throw when manager factory rejects', async () => {
    const failGet = mock(async () => { throw new Error('DB unavailable'); }) as () => Promise<never>;
    await expect(seedWatchlistEntries([{ ticker: 'AAPL' }], failGet)).resolves.toBeUndefined();
  });

  it('does not throw when getFinancialStore returns null', async () => {
    mockGetFinancialStore.mockImplementation((() => null) as any);
    await expect(seedWatchlistEntries([{ ticker: 'AAPL' }], mockManagerGet)).resolves.toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// autoStoreFromRun — guard conditions
// ---------------------------------------------------------------------------

describe('autoStoreFromRun — guard conditions', () => {
  it('does nothing when no financial tool was used', async () => {
    await autoStoreFromRun('Tell me a joke', 'Why did the chicken?', [
      { tool: 'skill', args: {}, result: 'ha' },
    ], mockManagerGet);
    expect(mockManagerGet).not.toHaveBeenCalled();
  });

  it('does nothing when store_financial_insight was already called', async () => {
    await autoStoreFromRun('AAPL analysis', 'Results', [
      { tool: 'get_financials', args: {}, result: 'revenue: $394B' },
      { tool: 'store_financial_insight', args: {}, result: 'stored' },
    ], mockManagerGet);
    expect(mockManagerGet).not.toHaveBeenCalled();
  });

  it('does nothing when no tickers are found in the query', async () => {
    await autoStoreFromRun('what is the weather like today?', 'Sunny', [
      { tool: 'web_search', args: {}, result: 'sunny in SF' },
    ], mockManagerGet);
    expect(mockManagerGet).not.toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// autoStoreFromRun — storage paths
// ---------------------------------------------------------------------------

describe('autoStoreFromRun — storage', () => {
  const evidence = (ticker: string) => ({
    tool: 'get_market_data', args: {}, result: JSON.stringify({ data: {
      ['quote_' + ticker]: { price: 178 },
      _observations: [{ ticker, key: 'quote_' + ticker, provider: 'fmp', observedAt: FIXED_TEST_NOW_MS }],
    } }),
  });

  it('requires structured ticker-specific success and never copies answer or query text', async () => {
    await autoStoreFromRun('AAPL MSFT private', 'private answer', [evidence('AAPL')], mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(1);
    expect(mockStoreInsight.mock.calls[0]![0]).toMatchObject({
      ticker: 'AAPL', routing: 'fmp-ok', source: 'auto-run', tags: expect.arrayContaining(['routing:fmp-ok']),
    });
    expect(JSON.stringify(mockStoreInsight.mock.calls)).not.toContain('private');
  });

  it('ignores web results, price errors and premium mentions', async () => {
    await autoStoreFromRun('AAPL price', 'AAPL revenue', [
      { tool: 'get_market_data', args: { ticker: 'AAPL' }, result: 'Error: price unavailable' },
      { tool: 'get_financials', args: {}, result: 'AAPL premium' },
      { tool: 'web_search', args: {}, result: 'AAPL price $123' },
    ], mockManagerGet);
    expect(mockStoreInsight).not.toHaveBeenCalled();
  });

  it('allows unrelated recent notes and failed saves, deduplicates equivalent observations', async () => {
    mockRecallByTicker.mockImplementation(() => [{ source: 'watchlist', updatedAt: FIXED_TEST_NOW_MS }]);
    await autoStoreFromRun('AAPL', '', [evidence('AAPL'),
      { tool: 'store_financial_insight', args: { ticker: 'AAPL' }, result: 'Error: failed' },
    ], mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(1);
    const saved = mockStoreInsight.mock.calls[0]![0] as object;
    mockRecallByTicker.mockImplementation(() => [{ ...saved, updatedAt: FIXED_TEST_NOW_MS }]);
    await autoStoreFromRun('AAPL', '', [evidence('AAPL')], mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(1);
    mockRecallByTicker.mockImplementation(() => [{ ...saved, updatedAt: FIXED_TEST_NOW_MS - 25 * 3600000 }]);
    await autoStoreFromRun('AAPL', '', [evidence('AAPL')], mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(2);
  });

  it('bounds large batches and handles unavailable storage', async () => {
    const query = 'AAPL MSFT GOOG AMZN META NVDA TSLA';
    const calls = query.split(' ').map(evidence);
    await autoStoreFromRun(query, '', calls, mockManagerGet);
    expect(mockStoreInsight).toHaveBeenCalledTimes(6);
    await expect(autoStoreFromRun(query, '', calls, async () => { throw Error('DB error'); })).resolves.toBeUndefined();
  });
});
