/**
 * Build fixtures/backtest-prices-2021-2025.json: daily closes for the backtest tickers from 2021 through 2025, so the
 * benchmark can be measured across the 2022 decline and not only the 2024-25 rise that backtest-prices.json covers.
 * Same source and format as backtest-prices.json (Yahoo Finance daily chart, raw close: split-adjusted, not
 * dividend-adjusted, rounded to cents), kept as a separate file so tests pinned to the 2024-25 fixture do not move.
 *
 *   bun run scripts/build-backtest-prices-long.ts [out] [start=2021-01-01] [end=2025-12-31] [tickers=all, comma-separated] [--source-precision]
 */
import { join } from 'node:path';

const TICKERS: Record<string, 'etf' | 'stock' | 'crypto'> = {
  SPY: 'etf', AAPL: 'stock', TSLA: 'stock', GLD: 'etf', QQQ: 'etf', 'BTC-USD': 'crypto', VOO: 'etf',
  DIA: 'etf', VTI: 'etf', IAU: 'etf', MSFT: 'stock', NVDA: 'stock', GOOGL: 'stock', AMZN: 'stock',
};
const START = '2021-01-01';
const END = '2025-12-31';
const UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36';

interface ChartResult {
  meta: { gmtoffset: number; symbol?: string; currency?: string; exchangeName?: string; exchangeTimezoneName?: string };
  timestamp: number[];
  indicators: { quote: Array<{ close: Array<number | null> }> };
}

/** Exchange-local trading dates with their closes; days Yahoo reports without a close are skipped. */
export function chartToDailyCloses(result: ChartResult, sourcePrecision = false): { dates: string[]; closes: number[] } {
  const dates: string[] = [];
  const closes: number[] = [];
  result.timestamp.forEach((ts, i) => {
    const close = result.indicators.quote[0].close[i];
    if (close === null || !Number.isFinite(close)) return;
    dates.push(new Date((ts + result.meta.gmtoffset) * 1000).toISOString().slice(0, 10));
    closes.push(sourcePrecision ? close : Math.round(close * 100) / 100);
  });
  return { dates, closes };
}

async function fetchDailyCloses(ticker: string, start: string, end: string, exact: boolean) {
  const period1 = Date.parse(`${start}T00:00:00Z`) / 1000;
  const period2 = Date.parse(`${end}T23:59:59Z`) / 1000;
  const res = await fetch(
    `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(ticker)}?period1=${period1}&period2=${period2}&interval=1d`,
    { headers: { 'User-Agent': UA, Accept: 'application/json' }, signal: AbortSignal.timeout(20_000) },
  );
  if (!res.ok) throw new Error(`Yahoo chart ${res.status} for ${ticker}`);
  const json = await res.json() as { chart: { result: ChartResult[] } };
  const chart = json.chart.result[0];
  const { symbol, currency, exchangeName, exchangeTimezoneName } = chart.meta;
  if (exact && (ticker !== symbol || currency !== 'USD' || !exchangeName || !exchangeTimezoneName)) {
    throw new Error(`Unexpected chart identity for ${ticker}`);
  }
  return { ...chartToDailyCloses(chart, exact), ...(exact ? {
    provenance: { symbol, currency, exchangeName, exchangeTimezoneName, retrieved: new Date().toISOString() },
  } : {}) };
}

if (import.meta.main) {
  const exact = process.argv.includes('--source-precision');
  const args = process.argv.slice(2).filter(arg => arg !== '--source-precision');
  if (exact && !args[0]) throw new Error('Provide a separate research output path');
  const [out = join(import.meta.dir, '..', 'src/tools/finance/fixtures/backtest-prices-2021-2025.json'), start = START, end = END, tickerList] = args;
  const tickers: Record<string, { type: string; closes: number[]; dates: string[]; count: number }> = {};
  for (const ticker of tickerList ? tickerList.split(',') : Object.keys(TICKERS)) {
    const type = TICKERS[ticker] ?? 'crypto'; // tickers outside the list are crypto pairs such as ETH-USD
    const data = await fetchDailyCloses(ticker, start, end, exact);
    const { dates, closes } = data;
    tickers[ticker] = { type: exact && !ticker.endsWith('-USD') ? TICKERS[ticker] ?? 'etf' : type,
      closes, dates, count: closes.length, ...(exact ? { provenance: data.provenance } : {}) };
    console.log(`${ticker}: ${closes.length} closes, ${dates[0]}..${dates[dates.length - 1]}`);
  }
  await Bun.write(out, JSON.stringify({
    generatedAt: new Date().toISOString(),
    startDate: start,
    endDate: end,
    source: 'Yahoo Finance daily chart, raw close (split-adjusted, not dividend-adjusted), ' + (exact ? 'source precision' : 'rounded to cents'),
    tickers,
  }));
  console.log(`-> ${out}`);
}
