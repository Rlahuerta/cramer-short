/**
 * Tests for memory namespace support.
 * Verifies that FinancialMemoryStore correctly scopes insights by namespace.
 */

import { describe, test, expect, beforeAll, afterAll } from 'bun:test';
import { MemoryDatabase } from './database.js';
import { FinancialMemoryStore, type FinancialInsight } from './financial-store.js';

let db: MemoryDatabase;
let store: FinancialMemoryStore;
beforeAll(async () => {
  db = await MemoryDatabase.create(':memory:');
  store = new FinancialMemoryStore(db);
  for (const insight of sampleInsights) await store.storeInsight(insight);
});
afterAll(() => db.close());

const sampleInsights: FinancialInsight[] = [
  {
    ticker: 'AAPL',
    tags: ['ticker:AAPL', 'analysis:thesis'],
    content: 'DCF valuation: WACC 8%, terminal growth 2.5%',
    namespace: 'dcf',
    routing: 'fmp-ok',
  },
  {
    ticker: 'AAPL',
    tags: ['ticker:AAPL', 'analysis:thesis'],
    content: 'Bear case: margin compression, market share loss',
    namespace: 'short-thesis',
  },
  {
    ticker: 'AAPL',
    tags: ['ticker:AAPL', 'routing:fmp-ok'],
    content: 'Global routing insight for AAPL',
    namespace: undefined,
    routing: 'fmp-ok',
  },
  {
    ticker: 'NVDA',
    tags: ['ticker:NVDA'],
    content: 'Semiconductor valuation with WACC 10%',
    namespace: 'dcf',
  },
];

describe('memory namespace filtering', () => {
  describe('recallByTicker with namespace', () => {
    test('returns only insights matching namespace', () => {
      const results = store.recallByTicker('AAPL', 'dcf');
      expect(results).toHaveLength(1);
      expect(results[0].id).toBe(1);
    });

    test('returns different insights for different namespace', () => {
      const results = store.recallByTicker('AAPL', 'short-thesis');
      expect(results).toHaveLength(1);
      expect(results[0].id).toBe(2);
    });

    test('returns only global insights (null namespace) when namespace is null-string', () => {
      const results = store.recallByTicker('AAPL', undefined);
      // No namespace filter — returns all AAPL insights
      expect(results).toHaveLength(3);
    });

    test('returns empty when namespace has no matching insights', () => {
      const results = store.recallByTicker('AAPL', 'peer-comparison');
      expect(results).toHaveLength(0);
    });

    test('ticker filter is case-insensitive', () => {
      const results = store.recallByTicker('aapl', 'dcf');
      expect(results).toHaveLength(1);
    });
  });

  describe('search with namespace', () => {
    test('scopes search results to namespace', () => {
      const results = store.search('WACC', { namespace: 'dcf' });
      // Both AAPL and NVDA have WACC in dcf namespace
      expect(results).toHaveLength(2);
      expect(results.every((r) => r.namespace === 'dcf')).toBe(true);
    });

    test('without namespace, returns all matching insights', () => {
      const results = store.search('WACC');
      expect(results).toHaveLength(2);
    });

    test('namespace scoping prevents cross-contamination', () => {
      const dcfResults = store.search('margin', { namespace: 'dcf' });
      expect(dcfResults).toHaveLength(0); // "margin" is in short-thesis, not dcf

      const shortResults = store.search('margin', { namespace: 'short-thesis' });
      expect(shortResults).toHaveLength(1);
    });
  });

  describe('getRouting with namespace', () => {
    test('returns routing from namespaced insight', () => {
      const routing = store.getRouting('AAPL', 'dcf');
      expect(routing).toBe('fmp-ok');
    });

    test('returns null when namespace has no routing', () => {
      const routing = store.getRouting('AAPL', 'short-thesis');
      expect(routing).toBeNull();
    });

    test('without namespace, returns routing from any matching insight', () => {
      const routing = store.getRouting('AAPL');
      expect(routing).toBe('fmp-ok');
    });

    test('returns null for ticker with no insights in namespace', () => {
      const routing = store.getRouting('MSFT', 'dcf');
      expect(routing).toBeNull();
    });
  });

  test('excludes expired, cross-scope and other-subject edges in direct recall', async () => {
    const id = (await store.storeInsight({ ticker: 'ABC', namespace: 'dcf', content: 'Root', tags: [] }));
    for (const [ticker, namespace] of [['XYZ', 'dcf'], ['ABC', 'peer'], ['ABC', 'dcf']]) {
      const other = await store.storeInsight({ ticker, namespace, content: 'Related', tags: [] });
      store.addEdge(id, other, 'causes');
      if (ticker === 'ABC' && namespace === 'dcf') {
        db['db'].query('UPDATE financial_insights SET updated_at=0 WHERE id=?').run(other);
      }
    }
    expect(store.getRelatedInsights(id, 'ABC')).toEqual([]);
  });

  test('finds a fresh result beyond a full page of expired hits', async () => {
    for (let i = 0; i < 70; i++) {
      const id = await store.storeInsight({ ticker: 'ZZZ', content: 'ebitda ebitda ' + i, tags: [] });
      db['db'].query('UPDATE financial_insights SET updated_at=0 WHERE id=?').run(id);
    }
    const last = await store.storeInsight({ ticker: 'ZZZ', content: 'new estimate of ebitda', tags: [] });
    expect(store.search('ebitda', { ticker: 'ZZZ', maxResults: 1 })[0]?.id).toBe(last);
  });
});
