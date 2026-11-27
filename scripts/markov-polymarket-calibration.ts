/**
 * Markov + Polymarket combination as shipped (anchor rescaling on, GARCH off for live BTC): how well calibrated are
 * its price intervals and its probabilities? Measurement only; nothing here changes the forecast.
 *
 * Arms, on the same origins: `model` (Markov alone) and `combined` (Markov with the Polymarket markets open at each
 * origin's daily close, through walkForward's anchorsAt, as the live tool blends them). BTC-USD uses btcLiveCell(h),
 * ETH-USD the defaults on 120 prices. Origins run daily from each asset's first market day (BTC 2024-03, ETH
 * 2025-08) to 2026-11, horizons 1/2/3/7/14 days, seed 42.
 *
 * Scores:
 * 1. Price intervals: coverage at 90/95/99% and the interval score (mean over the three levels, log price), per arm,
 *    with the paired combined - model difference.
 * 2. The markets' own questions ("above $K on <date>"): for every market resolving h days after an origin, the YES
 *    price at the origin's close, Markov's P(> K) and the combination's P(> K), scored against the asset's daily
 *    close on the resolution date (the markets resolve at 17:00 UTC, about 7 h earlier, which slightly handicaps the
 *    market). Brier, log loss, reliability bins and ECE, with paired Brier differences.
 * CIs: 95% day-block bootstrap (28-day blocks; every record of a date moves together), 1,000 draws.
 *
 *   bun run scripts/markov-polymarket-calibration.ts run <BTC-USD|ETH-USD> <h> <model|combined>
 *   bun run scripts/markov-polymarket-calibration.ts score
 */
import { join } from 'node:path';
import { btcLiveCell } from '../src/tools/finance/backtest/live-config-benchmark.js';
import { anchorsAtFromHistory, type AnchorHistoryFixture } from '../src/tools/finance/backtest/polymarket-anchor-history.js';
import { walkForward } from '../src/tools/finance/backtest/walk-forward.js';
import { interpolateSurvival } from '../src/tools/finance/markov-distribution.js';

const ASSETS = ['BTC-USD', 'ETH-USD'] as const;
type Asset = (typeof ASSETS)[number];
const HORIZONS = [1, 2, 3, 7, 14];
const LEVELS = [0.9, 0.95, 0.99];
const FIXTURES = join(import.meta.dir, '..', 'src/tools/finance/fixtures');
const OUT = join(process.cwd(), '.cramer-short', 'mp-calibration');
const SEAM = '2026-01-01';
const HISTORY: Record<Asset, string> = {
  'BTC-USD': 'polymarket-btc-anchor-history.json', 'ETH-USD': 'polymarket-eth-ladder-history-2025-2026.json',
};

interface Closes { dates: string[]; closes: number[] }
interface Row { date: string; realized: number; p: number; lo: number[]; hi: number[]; trusted: number; dist: [number, number][] }

async function loadCloses(asset: Asset): Promise<Closes> {
  const fx = async (n: string) => ((await Bun.file(join(FIXTURES, n)).json()) as { tickers: Record<string, Closes> }).tickers[asset]!;
  const early = await fx(asset === 'BTC-USD' ? 'backtest-prices-2021-2025.json' : 'crypto-peer-prices.json');
  const late = await fx('crypto-prices-2025-2026.json');
  const pairs = [
    ...early.dates.flatMap((d, i) => (d < SEAM ? [[d, early.closes[i]!] as const] : [])),
    ...late.dates.flatMap((d, i) => (d >= SEAM ? [[d, late.closes[i]!] as const] : [])),
  ];
  return { dates: pairs.map(([d]) => d), closes: pairs.map(([, c]) => c) };
}

const markets = async (asset: Asset) => ((await Bun.file(join(FIXTURES, HISTORY[asset])).json()) as AnchorHistoryFixture).markets;

async function run(asset: Asset, h: number, arm: 'model' | 'combined') {
  const { dates, closes } = await loadCloses(asset);
  const ms = await markets(asset);
  const firstMarketDay = ms.flatMap((m) => Object.keys(m.daily)).sort()[0]!;
  const cell = asset === 'BTC-USD' ? btcLiveCell(h) : { config: {}, maxHistoryPrices: 120 };
  const warmup = Math.max(cell.maxHistoryPrices, dates.findIndex((d) => d >= firstMarketDay));
  const res = await walkForward({
    ...cell.config, ...(arm === 'combined' ? { anchorsAt: anchorsAtFromHistory(dates, ms) } : {}),
    ticker: asset, prices: closes, horizon: h, warmup, stride: 1, maxHistoryPrices: cell.maxHistoryPrices, randomState: 42,
  });
  if (res.errors.length) throw new Error(`${asset} ${h}d ${arm}: ${res.errors.length} errors, first ${res.errors[0]!.error}`);
  const rows: Row[] = res.steps.map((s) => ({
    date: dates[s.t]!, realized: s.realizedPrice, p: s.predictedProb, trusted: s.trustedAnchors ?? 0,
    lo: [s.central90CiLower!, s.central95CiLower!, s.central99CiLower!], hi: [s.central90CiUpper!, s.central95CiUpper!, s.central99CiUpper!],
    dist: (s.forecastDistribution ?? []).map((pt) => [pt.price, pt.probability] as [number, number]),
  }));
  await Bun.write(join(OUT, arm, `${asset}-${h}.json`), JSON.stringify(rows));
  console.log(`${asset} ${h}d ${arm}: ${rows.length} origins ${rows[0]?.date}..${rows.at(-1)?.date}`);
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const f = (x: number, d = 4) => (x >= 0 ? '+' : '') + x.toFixed(d);
const pct = (x: number) => (100 * x).toFixed(1);

/** 95% CI of stat over circular 28-day blocks of dates; every record of a date moves with it. */
function blockCi<T extends { date: string }>(items: T[], stat: (s: T[]) => number, reps = 1000, block = 28): [number, number] {
  const byDate = new Map<string, T[]>();
  for (const x of items) (byDate.get(x.date) ?? byDate.set(x.date, []).get(x.date)!).push(x);
  const days = [...byDate.keys()].sort().map((d) => byDate.get(d)!);
  let seed = 7;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const draws: number[] = [];
  for (let k = 0; k < reps; k++) {
    const sample: T[] = [];
    while (sample.length < items.length) {
      const start = Math.floor(rand() * days.length);
      for (let j = 0; j < block && sample.length < items.length; j++) sample.push(...days[(start + j) % days.length]!);
    }
    draws.push(stat(sample));
  }
  draws.sort((a, b) => a - b);
  return [draws[Math.floor(0.025 * reps)]!, draws[Math.floor(0.975 * reps)]!];
}

const intervalScore = (r: Row) => LEVELS.reduce((s, lv, i) => {
  const a = 1 - lv, l = Math.log(r.lo[i]!), u = Math.log(r.hi[i]!), y = Math.log(r.realized);
  return s + (u - l) + (2 / a) * Math.max(0, l - y) + (2 / a) * Math.max(0, y - u);
}, 0) / LEVELS.length;
const inside = (r: Row, i: number) => (r.realized >= r.lo[i]! && r.realized <= r.hi[i]! ? 1 : 0);
const survival = (r: Row, k: number) => interpolateSurvival(r.dist.map(([price, probability]) => ({ price, probability })) as never, k);

interface Pair { date: string; asset: Asset; h: number; model: Row; combined: Row }
interface Question { date: string; asset: Asset; h: number; strike: number; y: number; market: number; model: number; combined: number }
const SOURCES = ['market', 'model', 'combined'] as const;

async function score() {
  const pairs: Pair[] = [];
  const questions: Question[] = [];
  for (const asset of ASSETS) {
    const { dates, closes } = await loadCloses(asset);
    const closeOn = new Map(dates.map((d, i) => [d, closes[i]!]));
    const byResolution = new Map<string, { strike: number; daily: Record<string, number> }[]>();
    for (const m of await markets(asset)) {
      const k = /above \$([\d,]+(?:\.\d+)?)(k)?/i.exec(m.question);
      if (!k) continue;
      const strike = Number(k[1]!.replace(/,/g, '')) * (k[2] ? 1000 : 1);
      const day = m.endDate.slice(0, 10);
      (byResolution.get(day) ?? byResolution.set(day, []).get(day)!).push({ strike, daily: m.daily });
    }
    for (const h of HORIZONS) {
      const model: Row[] = await Bun.file(join(OUT, 'model', `${asset}-${h}.json`)).json();
      const combined: Row[] = await Bun.file(join(OUT, 'combined', `${asset}-${h}.json`)).json();
      const cm = new Map(combined.map((r) => [r.date, r]));
      for (const r of model) {
        const c = cm.get(r.date);
        if (!c) continue;
        pairs.push({ date: r.date, asset, h, model: r, combined: c });
        const resolve = new Date(Date.parse(`${r.date}T00:00:00Z`) + h * 86_400_000).toISOString().slice(0, 10);
        const close = closeOn.get(resolve);
        if (close === undefined) continue;
        for (const q of byResolution.get(resolve) ?? []) {
          const market = q.daily[r.date];
          if (market === undefined) continue;
          questions.push({ date: r.date, asset, h, strike: q.strike, y: close > q.strike ? 1 : 0, market, model: survival(r, q.strike), combined: survival(c, q.strike) });
        }
      }
    }
  }

  console.log('## 1. Price intervals (combined = Markov + Polymarket as shipped)\n');
  console.log('| set | n | coverage 90 / 95 / 99, model -> combined | interval score model -> combined | paired diff [95% CI] | origins with a trusted anchor |');
  console.log('|---|---|---|---|---|---|');
  const groups: [string, Pair[]][] = [['all', pairs]];
  for (const a of ASSETS) {
    groups.push([a, pairs.filter((p) => p.asset === a)]);
    for (const h of HORIZONS) groups.push([`${a} ${h}d`, pairs.filter((p) => p.asset === a && p.h === h)]);
  }
  for (const [label, set] of groups) {
    if (!set.length) continue;
    const cov = LEVELS.map((_, i) => `${pct(mean(set.map((p) => inside(p.model, i))))} -> ${pct(mean(set.map((p) => inside(p.combined, i))))}`).join(' / ');
    const d = (s: Pair[]) => mean(s.map((p) => intervalScore(p.combined) - intervalScore(p.model)));
    const ci = blockCi(set, d);
    console.log(`| ${label} | ${set.length} | ${cov} | ${mean(set.map((p) => intervalScore(p.model))).toFixed(4)} -> ${mean(set.map((p) => intervalScore(p.combined))).toFixed(4)} | ${f(d(set))} [${f(ci[0])}, ${f(ci[1])}] | ${pct(mean(set.map((p) => (p.combined.trusted > 0 ? 1 : 0))))}% |`);
  }
  const covCi = (set: Pair[], arm: 'model' | 'combined') => LEVELS.map((lv, i) => {
    const ci = blockCi(set, (s) => mean(s.map((p) => inside(p[arm], i))));
    return `${pct(lv)}%: ${pct(mean(set.map((p) => inside(p[arm], i))))} [${pct(ci[0])}, ${pct(ci[1])}]`;
  }).join('; ');
  console.log(`\nPooled coverage with CIs. Model: ${covCi(pairs, 'model')}. Combined: ${covCi(pairs, 'combined')}.`);

  console.log('\n## 2. Probabilities on the markets\' own questions\n');
  const brier = (s: Question[], src: (typeof SOURCES)[number]) => mean(s.map((q) => (q[src] - q.y) ** 2));
  const logLoss = (s: Question[], src: (typeof SOURCES)[number]) =>
    mean(s.map((q) => { const p = Math.min(1 - 1e-4, Math.max(1e-4, q[src])); return -(q.y * Math.log(p) + (1 - q.y) * Math.log(1 - p)); }));
  const ece = (s: Question[], src: (typeof SOURCES)[number]) => {
    let e = 0;
    for (let b = 0; b < 10; b++) {
      const bin = s.filter((q) => Math.min(9, Math.floor(q[src] * 10)) === b);
      if (bin.length) e += (bin.length / s.length) * Math.abs(mean(bin.map((q) => q.y)) - mean(bin.map((q) => q[src])));
    }
    return e;
  };
  console.log('| set | questions | days | Brier market / model / combined | log loss market / model / combined | ECE market / model / combined | combined - market Brier [CI] | combined - model Brier [CI] |');
  console.log('|---|---|---|---|---|---|---|---|');
  const qGroups: [string, Question[]][] = [['all', questions]];
  for (const a of ASSETS) {
    qGroups.push([a, questions.filter((q) => q.asset === a)]);
    for (const h of HORIZONS) qGroups.push([`${a} ${h}d`, questions.filter((q) => q.asset === a && q.h === h)]);
  }
  for (const [label, s] of qGroups) {
    if (s.length < 20) continue;
    const dm = (x: Question[]) => brier(x, 'combined') - brier(x, 'market');
    const dk = (x: Question[]) => brier(x, 'combined') - brier(x, 'model');
    const [cm, ck] = [blockCi(s, dm), blockCi(s, dk)];
    console.log(`| ${label} | ${s.length} | ${new Set(s.map((q) => q.date)).size} | ${SOURCES.map((src) => brier(s, src).toFixed(4)).join(' / ')} | ${SOURCES.map((src) => logLoss(s, src).toFixed(3)).join(' / ')} | ${SOURCES.map((src) => ece(s, src).toFixed(3)).join(' / ')} | ${f(dm(s))} [${f(cm[0])}, ${f(cm[1])}] | ${f(dk(s))} [${f(ck[0])}, ${f(ck[1])}] |`);
  }
  console.log('\nReliability, all questions (bin of the stated probability: mean stated -> share that came true, n):\n');
  console.log('| bin | market | model | combined |');
  console.log('|---|---|---|---|');
  for (let b = 0; b < 10; b++) {
    const cells = SOURCES.map((src) => {
      const bin = questions.filter((q) => Math.min(9, Math.floor(q[src] * 10)) === b);
      return bin.length ? `${pct(mean(bin.map((q) => q[src])))} -> ${pct(mean(bin.map((q) => q.y)))} (${bin.length})` : '-';
    });
    console.log(`| ${b * 10}-${b * 10 + 10}% | ${cells.join(' | ')} |`);
  }
}

const [cmd, a1, a2, a3] = process.argv.slice(2);
if (cmd === 'run' && (a1 === 'BTC-USD' || a1 === 'ETH-USD') && (a3 === 'model' || a3 === 'combined')) await run(a1, Number(a2), a3);
else if (cmd === 'score') await score();
else throw new Error('usage: run <BTC-USD|ETH-USD> <h> <model|combined> | score');
