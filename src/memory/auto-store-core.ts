/**
 * Core implementation of auto-store async functions.
 *
 * Deliberately has NO import of MemoryManager and NO import of auto-store.ts,
 * so that mock.module('../memory/auto-store.js', ...) in controller tests never
 * contaminates these implementations.
 *
 * Uses duck-typed interfaces for the manager/store objects.
 */

import type { ToolCallRecord } from '../agent/scratchpad.js';

// ---------------------------------------------------------------------------
// Ticker extraction
// ---------------------------------------------------------------------------

const TICKER_RE = /\b([A-Z]{1,5}(?:\.[A-Z]{2,3})?)\b/g;

const SKIP_TOKENS = new Set([
  'A', 'AN', 'I', 'BE', 'DO', 'GO', 'MY', 'AT', 'BY', 'ME', 'NO', 'OR',
  'SO', 'UP', 'US', 'WE', 'HE', 'IT', 'IN', 'IS', 'IF', 'OF', 'ON', 'TO',
  'AS', 'AND', 'ARE', 'BUT', 'CAN', 'FOR', 'HAS', 'HIM', 'HIS', 'ITS',
  'NOT', 'OUR', 'SHE', 'THE', 'WAS', 'YOU', 'ALL', 'ANY', 'EACH', 'ELSE',
  'FROM', 'HAVE', 'THAT', 'THEM', 'THEN', 'THEY', 'THIS', 'WERE', 'WHAT',
  'WITH', 'YOUR', 'ALSO', 'BEEN', 'BOTH', 'EACH', 'EVEN', 'JUST', 'LESS',
  'LIKE', 'LONG', 'MANY', 'MORE', 'MOST', 'MUCH', 'NEED', 'ONLY', 'OVER',
  'SAME', 'SUCH', 'THAN', 'VERY', 'WELL', 'WILL', 'WHEN', 'YEAR',
  'DCF', 'EPS', 'ETF', 'FMP', 'FTS', 'GDP', 'INC', 'IPO', 'LLC',
  'LTM', 'NAV', 'NAN', 'OTC', 'P/E', 'PE', 'PEG', 'SEC', 'TTM',
  'USD', 'EUR', 'GBP', 'JPY', 'CAD', 'AUD', 'CHF', 'CNY',
  'CEO', 'CFO', 'COO', 'CTO', 'CFR', 'CWD', 'ENV', 'FAQ',
  'API', 'FMT', 'HTML', 'HTTP', 'JSON', 'URL', 'UTC',
  'BUY', 'CALL', 'COME', 'FIND', 'GET', 'GIVE', 'GOOD', 'HELP',
  'HIGH', 'HOLD', 'INTO', 'KEEP', 'KNOW', 'LOOK', 'MAKE', 'NEXT',
  'READ', 'SELL', 'SHOW', 'TAKE', 'TELL', 'THEIR', 'USE', 'WANT',
  'YEAR', 'YOY', 'QOQ', 'FY', 'Q1', 'Q2', 'Q3', 'Q4',
  'SELECT', 'FROM', 'WHERE', 'JOIN', 'INNER', 'OUTER', 'NULL',
]);

export function extractTickers(text: string): string[] {
  const matches = new Set<string>();
  TICKER_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = TICKER_RE.exec(text)) !== null) {
    const t = m[1]!.toUpperCase();
    if (t.length >= 2 && !SKIP_TOKENS.has(t)) matches.add(t);
  }
  return Array.from(matches);
}

// ---------------------------------------------------------------------------
// Minimal interface for the financial store (duck-typed, no MemoryManager dep)
// ---------------------------------------------------------------------------

interface FinancialStorelike {
  reconcileWatchlist?(expected: Map<string, string>): void;
  storeInsight(opts: {
    ticker: string;
    content: string;
    tags: string[];
    routing?: 'fmp-ok' | 'yahoo-ok';
    source: string;
  }): Promise<unknown>;
  recallByTicker(ticker: string): Array<{ content?: string; source?: string; tags?: string[]; updatedAt?: number }>;
}

interface ManagerLike {
  getFinancialStore(): FinancialStorelike | null;
}

// ---------------------------------------------------------------------------
// Public injectable implementations
// ---------------------------------------------------------------------------

export interface WatchlistEntryLike {
  ticker: string;
  costBasis?: number;
  shares?: number;
}

export async function seedWatchlistEntriesCore(
  entries: WatchlistEntryLike[],
  getManager: () => Promise<ManagerLike>,
): Promise<void> {
  try {
    const manager = await getManager();
    const store = manager.getFinancialStore();
    if (!store) return;

    const expected = new Map<string, string>();
    for (const entry of entries) {
      const posDetails: string[] = [];
      if (entry.costBasis !== undefined) posDetails.push(`cost basis $${entry.costBasis}`);
      if (entry.shares !== undefined) posDetails.push(`${entry.shares} shares`);
      const posStr = posDetails.length > 0 ? ` (${posDetails.join(', ')})` : '';

      expected.set(entry.ticker.toUpperCase(), `User is tracking ${entry.ticker} in their investment watchlist${posStr}.`);
    }
    store.reconcileWatchlist?.(expected);
    for (const [ticker, content] of expected) {
      if (store.recallByTicker(ticker).some(row => row.source === 'watchlist' && (!row.content || row.content === content))) continue;
      await store.storeInsight({ ticker, content, tags: ['source:watchlist', 'ticker:' + ticker], source: 'watchlist' });
    }
  } catch {
    // Memory persistence is non-critical — never throw to the caller.
  }
}

export async function autoStoreFromRunCore(
  query: string,
  _answer: string,
  toolCalls: ToolCallRecord[],
  getManager: () => Promise<ManagerLike>,
): Promise<void> {
  const subjects = new Set(extractTickers(query).slice(0, 6));
  const seen = new Set<string>();
  for (const call of toolCalls) {
    if (call.tool !== 'get_financials' && call.tool !== 'get_market_data') continue;
    try {
      const data = JSON.parse(call.result)?.data;
      if (!Array.isArray(data?._observations)) continue;
      for (const item of data._observations) {
        const { ticker, key, provider, observedAt } = item;
        if (!subjects.has(ticker) || !Number.isFinite(observedAt) ||
            Math.abs(Date.now() - observedAt) > 86400000 || typeof key !== 'string' ||
            !key.endsWith('_' + ticker) || !data[key] || data[key].error) continue;
        if (!['fmp', 'yahoo', 'financial-datasets', 'robinhood'].includes(provider)) continue;
        const routing = provider === 'yahoo' ? 'yahoo-ok' : provider === 'fmp' ? 'fmp-ok' : undefined;
        const content = `${key} returned data from ${provider}.`;
        if (seen.has(content) || toolCalls.some(tc => tc.tool === 'store_financial_insight' &&
            tc.args.ticker === ticker && !tc.args.namespace && tc.args.content === content &&
            tc.result.startsWith('Stored insight #'))) continue;
        seen.add(content);
        const store = (await getManager()).getFinancialStore();
        if (!store || store.recallByTicker(ticker).some(row => row.source === 'auto-run' &&
            row.content === content && (row.updatedAt ?? 0) > Date.now() - 86400000)) continue;
        await store.storeInsight({
          ticker, content, source: 'auto-run', routing,
          tags: ['source:auto-run', 'ticker:' + ticker, ...(routing ? ['routing:' + routing] : [])],
        });
      }
    } catch {
      // Unstructured results and unavailable storage are not evidence.
    }
  }
}
