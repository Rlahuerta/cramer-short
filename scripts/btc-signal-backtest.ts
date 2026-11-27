/**
 * Can the Markov + Polymarket combination be used to buy or sell BTC? A walk-forward trading backtest of the live
 * BTC signal. Simulation only: no orders, no exchange connection.
 *
 * Signals: btcLiveCell(h) (GARCH off) with the Polymarket markets open at each origin's daily close (the combination
 * as shipped, anchor rescaling on), and the same without markets (Markov alone). Daily origins from the first market
 * day (2024-03-17) to 2026-11, h = 1/2/3/7/14 days, seed 42. The tool's recommendation is the signal (BUY long, SELL
 * short, HOLD flat); an origin where the live tool would abstain (its emission gate: crypto model-only R² >= -0.03,
 * or trusted anchors with good coverage, or sparse coverage at R² >= -0.05, plus isCompositeValidationAcceptable)
 * trades nothing.
 *
 * Measures:
 * 1. Precision: share of BUY calls whose price was higher h days later, and of SELL calls lower, against the better
 *    constant (the period's up-share for BUY, down-share for SELL).
 * 2. Trading: non-overlapping h-day positions started on every offset 0..h-1 (averaged), 0.25% round-trip cost per
 *    position (0.1% taker per side plus slippage; shorts assume a perpetual at zero average funding), long-short and
 *    long-only; annualised return, Sharpe and max drawdown against buy-and-hold BTC and staying in cash.
 * CIs: 95% day-block bootstrap (28-day blocks), 1,000 draws.
 *
 * Rule, fixed before any run. The combination is "usable as a BTC trading signal" only if, pooled over the five
 * horizons, for the combined arm and emitted signals: (a) BUY precision minus the up-share AND SELL precision minus
 * the down-share both have CI lower bounds > 0; and (b) the long-short strategy after costs has an annualised Sharpe
 * CI lower bound > 0. Per-horizon results are reported but a single horizon passing on its own is not a verdict
 * (five horizons tested). Otherwise: not usable as a standalone trading signal.
 *
 *   bun run scripts/btc-signal-backtest.ts run <h> <model|combined>
 *   bun run scripts/btc-signal-backtest.ts score
 */
import { join } from 'node:path';
import { btcLiveCell } from '../src/tools/finance/backtest/live-config-benchmark.js';
import { anchorsAtFromHistory, type AnchorHistoryFixture } from '../src/tools/finance/backtest/polymarket-anchor-history.js';
import { walkForward } from '../src/tools/finance/backtest/walk-forward.js';
import { isCompositeValidationAcceptable } from '../src/tools/finance/markov-distribution.js';

const HORIZONS = [1, 2, 3, 7, 14];
const COST = 0.0025;
const FIXTURES = join(import.meta.dir, '..', 'src/tools/finance/fixtures');
const OUT = join(process.cwd(), '.cramer-short', 'btc-signal-backtest');
const SEAM = '2026-01-01';

interface Closes { dates: string[]; closes: number[] }
interface Row { date: string; ret: number; rec: 'BUY' | 'SELL' | 'HOLD'; p: number; emitted: boolean; trusted: number }

async function loadCloses(): Promise<Closes> {
  const fx = async (n: string) => ((await Bun.file(join(FIXTURES, n)).json()) as { tickers: Record<string, Closes> }).tickers['BTC-USD']!;
  const early = await fx('backtest-prices-2021-2025.json');
  const late = await fx('crypto-prices-2025-2026.json');
  const pairs = [
    ...early.dates.flatMap((d, i) => (d < SEAM ? [[d, early.closes[i]!] as const] : [])),
    ...late.dates.flatMap((d, i) => (d >= SEAM ? [[d, late.closes[i]!] as const] : [])),
  ];
  return { dates: pairs.map(([d]) => d), closes: pairs.map(([, c]) => c) };
}

/** The live tool's emission gate for a crypto forecast at <= 14 days (markov-distribution.ts tool output). */
function emittedLikeLive(s: {
  trustedAnchors?: number; anchorQuality?: string; outOfSampleR2?: number | null; validationMetric?: string; gofPasses?: boolean | null;
}, h: number): boolean {
  const r2 = typeof s.outOfSampleR2 === 'number' && Number.isFinite(s.outOfSampleR2) ? s.outOfSampleR2 : null;
  const trusted = s.trustedAnchors ?? 0;
  const quality = (s.anchorQuality ?? 'none') as 'good' | 'sparse' | 'none';
  const metric = (s.validationMetric ?? 'daily_return') as 'daily_return' | 'horizon_return';
  const cryptoModelOnly = trusted === 0 && r2 !== null && r2 >= -0.03;
  if (cryptoModelOnly) return true;
  if (trusted === 0) return false;
  const sparseAllowed = metric === 'horizon_return' && quality === 'sparse' && r2 !== null && r2 >= -0.05;
  if (quality !== 'good' && !sparseAllowed) return false;
  return isCompositeValidationAcceptable({
    assetType: 'crypto', horizon: h, outOfSampleR2: r2, validationMetric: metric,
    anchorCoverage: { quality, trustedAnchors: trusted }, goodnessOfFit: s.gofPasses == null ? null : { passes: s.gofPasses },
  });
}

async function run(h: number, arm: 'model' | 'combined') {
  const { dates, closes } = await loadCloses();
  const markets = ((await Bun.file(join(FIXTURES, 'polymarket-btc-anchor-history.json')).json()) as AnchorHistoryFixture).markets;
  const firstMarketDay = markets.flatMap((m) => Object.keys(m.daily)).sort()[0]!;
  const cell = btcLiveCell(h);
  const res = await walkForward({
    ...cell.config, ...(arm === 'combined' ? { anchorsAt: anchorsAtFromHistory(dates, markets) } : {}),
    ticker: 'BTC-USD', prices: closes, horizon: h, warmup: Math.max(cell.maxHistoryPrices, dates.findIndex((d) => d >= firstMarketDay)),
    stride: 1, maxHistoryPrices: cell.maxHistoryPrices, randomState: 42,
  });
  if (res.errors.length) throw new Error(`${h}d ${arm}: ${res.errors.length} errors, first ${res.errors[0]!.error}`);
  const rows: Row[] = res.steps.map((s) => ({
    date: dates[s.t]!, ret: s.actualReturn, rec: s.recommendation as Row['rec'], p: s.predictedProb,
    emitted: emittedLikeLive(s as never, h), trusted: s.trustedAnchors ?? 0,
  }));
  await Bun.write(join(OUT, arm, `BTC-${h}.json`), JSON.stringify(rows));
  console.log(`BTC ${h}d ${arm}: ${rows.length} origins, emitted ${rows.filter((r) => r.emitted).length}, BUY ${rows.filter((r) => r.emitted && r.rec === 'BUY').length}, SELL ${rows.filter((r) => r.emitted && r.rec === 'SELL').length}`);
}

const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN);
const sd = (v: number[]) => { const m = mean(v); return Math.sqrt(mean(v.map((x) => (x - m) ** 2))); };
const pct = (x: number, d = 1) => (Number.isFinite(x) ? (100 * x).toFixed(d) : 'n/a');
const sgn = (x: number, d = 1) => (Number.isFinite(x) ? (x >= 0 ? '+' : '') + (100 * x).toFixed(d) : 'n/a');

/** 95% CI of stat over circular 28-day blocks of dates; every item of a date moves together. */
function blockCi<T extends { date: string }>(items: T[], stat: (s: T[]) => number, reps = 1000, block = 28): [number, number] {
  const byDate = new Map<string, T[]>();
  for (const x of items) (byDate.get(x.date) ?? byDate.set(x.date, []).get(x.date)!).push(x);
  const days = [...byDate.keys()].sort().map((d) => byDate.get(d)!);
  if (days.length === 0) return [NaN, NaN];
  let seed = 7;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const draws: number[] = [];
  for (let k = 0; k < reps; k++) {
    const sample: T[] = [];
    while (sample.length < items.length) {
      const start = Math.floor(rand() * days.length);
      for (let j = 0; j < block && sample.length < items.length; j++) sample.push(...days[(start + j) % days.length]!);
    }
    const v = stat(sample);
    if (Number.isFinite(v)) draws.push(v);
  }
  draws.sort((a, b) => a - b);
  return [draws[Math.floor(0.025 * draws.length)]!, draws[Math.floor(0.975 * draws.length)]!];
}

type Sig = { date: string; h: number; ret: number; rec: Row['rec'] };
/** Precision edge: BUY hit rate minus the up-share, and SELL hit rate minus the down-share, over the same origins. */
const buyEdge = (s: Sig[]) => mean(s.filter((x) => x.rec === 'BUY').map((x) => (x.ret > 0 ? 1 : 0))) - mean(s.map((x) => (x.ret > 0 ? 1 : 0)));
const sellEdge = (s: Sig[]) => mean(s.filter((x) => x.rec === 'SELL').map((x) => (x.ret < 0 ? 1 : 0))) - mean(s.map((x) => (x.ret < 0 ? 1 : 0)));

/** Non-overlapping h-day positions on every offset; returns the per-position net returns (dated by entry). */
function trades(rows: Row[], h: number, mode: 'long-short' | 'long-only' | 'buy-hold', emittedOnly: boolean): { date: string; r: number }[] {
  const out: { date: string; r: number }[] = [];
  for (let offset = 0; offset < h; offset++) {
    for (let i = offset; i < rows.length; i += h) {
      const row = rows[i]!;
      const active = !emittedOnly || row.emitted;
      const pos = mode === 'buy-hold' ? 1 : !active ? 0 : row.rec === 'BUY' ? 1 : row.rec === 'SELL' && mode === 'long-short' ? -1 : 0;
      out.push({ date: row.date, r: pos === 0 ? 0 : pos * row.ret - (mode === 'buy-hold' ? 0 : COST) });
    }
  }
  return out;
}
const sharpe = (t: { r: number }[], h: number) => (mean(t.map((x) => x.r)) * (365 / h)) / (sd(t.map((x) => x.r)) * Math.sqrt(365 / h));
const annualised = (t: { r: number }[], h: number) => mean(t.map((x) => x.r)) * (365 / h);
function maxDrawdown(t: { date: string; r: number }[], h: number): number {
  // Offset 0 path only, compounding position by position.
  let eq = 1, peak = 1, dd = 0;
  for (const x of t.slice(0, Math.ceil(t.length / h))) { eq *= 1 + x.r; peak = Math.max(peak, eq); dd = Math.min(dd, eq / peak - 1); }
  return dd;
}

async function score() {
  for (const arm of ['combined', 'model'] as const) {
    console.log(`\n## ${arm === 'combined' ? 'Markov + Polymarket (as shipped)' : 'Markov alone'}\n`);
    console.log('| h | emitted | BUY n, precision (edge vs up-share [CI]) | SELL n, precision (edge vs down-share [CI]) | long-short Sharpe [CI], ann. return, max DD | long-only Sharpe, ann. return | buy-and-hold Sharpe, ann. return |');
    console.log('|---|---|---|---|---|---|---|');
    const pooled: Sig[] = [];
    const pooledTrades: { date: string; r: number; h: number }[] = [];
    for (const h of HORIZONS) {
      const rows: Row[] = await Bun.file(join(OUT, arm, `BTC-${h}.json`)).json();
      const sig: Sig[] = rows.filter((r) => r.emitted).map((r) => ({ date: r.date, h, ret: r.ret, rec: r.rec }));
      pooled.push(...sig);
      const buys = sig.filter((x) => x.rec === 'BUY'), sells = sig.filter((x) => x.rec === 'SELL');
      const [be, se] = [blockCi(sig, buyEdge), blockCi(sig, sellEdge)];
      const ls = trades(rows, h, 'long-short', true), lo = trades(rows, h, 'long-only', true), bh = trades(rows, h, 'buy-hold', true);
      pooledTrades.push(...ls.map((x) => ({ ...x, h })));
      const lsCi = blockCi(ls, (s) => sharpe(s, h));
      console.log(`| ${h}d | ${pct(sig.length / rows.length, 0)}% | ${buys.length}, ${pct(mean(buys.map((x) => (x.ret > 0 ? 1 : 0))))}% (${sgn(buyEdge(sig))} [${sgn(be[0])}, ${sgn(be[1])}]) | ${sells.length}, ${pct(mean(sells.map((x) => (x.ret < 0 ? 1 : 0))))}% (${sgn(sellEdge(sig))} [${sgn(se[0])}, ${sgn(se[1])}]) | ${sharpe(ls, h).toFixed(2)} [${lsCi[0].toFixed(2)}, ${lsCi[1].toFixed(2)}], ${sgn(annualised(ls, h))}%, ${sgn(maxDrawdown(ls, h))}% | ${sharpe(lo, h).toFixed(2)}, ${sgn(annualised(lo, h))}% | ${sharpe(bh, h).toFixed(2)}, ${sgn(annualised(bh, h))}% |`);
    }
    const [be, se] = [blockCi(pooled, buyEdge), blockCi(pooled, sellEdge)];
    // Pooled Sharpe: per-position returns annualised by their own horizon, averaged over horizons.
    const pooledSharpe = (s: typeof pooledTrades) => mean(HORIZONS.map((h) => { const t = s.filter((x) => x.h === h); return t.length ? sharpe(t, h) : NaN; }).filter(Number.isFinite));
    const shCi = blockCi(pooledTrades, pooledSharpe);
    const a = be[0] > 0 && se[0] > 0, b = shCi[0] > 0;
    console.log(`\nPooled (emitted): BUY edge ${sgn(buyEdge(pooled))} [${sgn(be[0])}, ${sgn(be[1])}], SELL edge ${sgn(sellEdge(pooled))} [${sgn(se[0])}, ${sgn(se[1])}], long-short Sharpe (mean over horizons) ${pooledSharpe(pooledTrades).toFixed(2)} [${shCi[0].toFixed(2)}, ${shCi[1].toFixed(2)}].`);
    if (arm === 'combined') console.log(`RULE: (a) precision ${a ? 'pass' : 'FAIL'}; (b) Sharpe ${b ? 'pass' : 'FAIL'} => ${a && b ? 'USABLE as a BTC trading signal' : 'NOT usable as a standalone BTC trading signal'}`);
  }
}

const [cmd, a1, a2] = process.argv.slice(2);
if (cmd === 'run' && (a2 === 'model' || a2 === 'combined')) await run(Number(a1), a2);
else if (cmd === 'score') await score();
else throw new Error('usage: run <h> <model|combined> | score');
