/**
 * Can DeepSeek (v4.1 Flash, reasoning "max") forecast BTC itself? Two probes against the shipped forecast. Measurement
 * only; nothing here changes the agent or the forecast.
 *
 * Probes (h = 7 days, one call per origin, structured output):
 * - paths: DeepSeek sees only the last 90 daily log returns (percent; no ticker, dates or price level) and returns
 *   P(7-day return > 0) and the 1/2.5/5/25/50/75/95/97.5/99th percentiles of the 7-day log return.
 * - judgmental: the same series plus the shipped Markov + Polymarket forecast for that origin (P(up), median, 90/95/99%
 *   ranges as returns); DeepSeek returns its own forecast in the same shape.
 * Windows: 2026-07-01..2026-11-18 (most recent, most likely after the model's training cutoff) for both probes; paths
 * also on 2022-07-01..2022-11-18 as a hindsight check (the FTX crash window a model may remember).
 * Comparators: the shipped BTC 7d forecast (combined: Markov + Polymarket, rows from scripts/markov-polymarket-
 * calibration.ts), and Markov alone (model-only) for the hindsight check in both windows.
 *
 * Rule, fixed before any call (interval-test target): a probe passes in the 2026 window if its paired interval score
 * (mean over 90/95/99%, log price) minus the shipped forecast's has a 95% day-block CI (14-day blocks) entirely below
 * 0, its pooled coverage CI contains nominal at each level, and its Brier on P(up) is no worse than the shipped
 * forecast's (point estimate). Hindsight: if paths beats Markov alone by clearly more in 2022 than in 2026, treat any
 * 2026 result with suspicion. About 140 origins per window, so CIs are wide.
 *
 * Correction (2026-11-27, after the first score): the shipped 99% range is its 0.5th..99.5th percentiles, but DeepSeek
 * gives the 1st/99th (a 98% range) and the first score paired the two. Scores now use 90/95/98% on both sides, the
 * shipped 98% read from its distribution. The probes' verdicts do not change: both also fail on Brier.
 *
 * Blend follow-up (rule fixed before scoring; no new calls): four candidates built only from what is known at the
 * origin, each against the shipped forecast on 2026: pool-50 and pool-25 (paths' and the shipped log-price percentiles
 * and P(up) averaged with DeepSeek weight 0.5 / 0.25), judgmental pool-50 (weight 0.5), and conformal paths (each
 * level widened by the finite-sample conformal quantile of past misses, P(up) minus its past mean error, both from
 * origins resolved by the origin date; at least 28, earlier origins not scored). Same pass rule as above with
 * Bonferroni-adjusted 98.75% CIs (0.05 / 4) for the interval score and coverage; Brier no worse (point estimate).
 *
 *   bun run scripts/deepseek-forecast-probe.ts run <paths|judgmental> <2026|2022>
 *   bun run scripts/deepseek-forecast-probe.ts score
 *   bun run scripts/deepseek-forecast-probe.ts blend
 *
 * Another model: set PROBE_MODEL (answers go to .cramer-short/deepseek-probe/<model>/; score and blend read that
 * model's answers). The two 2026 runs (paths, judgmental) are about 280 calls; reasoning "max" is sent only to
 * DeepSeek v4.1 Flash (src/model/llm.ts), other models use their default.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { z } from 'zod';
import { callLlm } from '../src/model/llm.js';
import { btcLiveCell } from '../src/tools/finance/backtest/live-config-benchmark.js';
import { walkForward } from '../src/tools/finance/backtest/walk-forward.js';

const DEFAULT_MODEL = 'ollama:deepseek-v4.1-flash:cloud';
/** Any provider-prefixed model id (src/providers.ts), e.g. to check a new model before trusting it with numbers. */
const MODEL = process.env.PROBE_MODEL ?? DEFAULT_MODEL;
const H = 7;
const LOOKBACK = 90;
const CONCURRENCY = 4;
const WINDOWS = { '2026': ['2026-07-01', '2026-11-18'], '2022': ['2022-07-01', '2022-11-18'] } as const;
type Window = keyof typeof WINDOWS;
type Probe = 'paths' | 'judgmental';
const FIXTURES = join(import.meta.dir, '..', 'src/tools/finance/fixtures');
const ROOT = join(process.cwd(), '.cramer-short', 'deepseek-probe');
/** Answers per model, so one model's cached answers never count as done for another; the default keeps ROOT. */
const OUT = MODEL === DEFAULT_MODEL ? ROOT : join(ROOT, MODEL.replace(/[^\w.-]+/g, '_'));
const MP = join(process.cwd(), '.cramer-short', 'mp-calibration');
const SEAM = '2026-01-01';
const LEVELS = [0.9, 0.95, 0.99]; // the shipped ranges shown in the judgmental prompt
/** Scored levels: DeepSeek's widest range is its 1st..99th percentiles, a 98% range. */
const SCORE_LEVELS = [0.9, 0.95, 0.98];
const QS = ['q01', 'q025', 'q05', 'q25', 'q50', 'q75', 'q95', 'q975', 'q99'] as const;

const Forecast = z.object({
  p_up: z.number().describe('Probability that the 7-day cumulative log return is positive, 0..1'),
  q01: z.number().describe('1st percentile of the 7-day cumulative log return, in percent'),
  q025: z.number().describe('2.5th percentile, percent'),
  q05: z.number().describe('5th percentile, percent'),
  q25: z.number().describe('25th percentile, percent'),
  q50: z.number().describe('Median, percent'),
  q75: z.number().describe('75th percentile, percent'),
  q95: z.number().describe('95th percentile, percent'),
  q975: z.number().describe('97.5th percentile, percent'),
  q99: z.number().describe('99th percentile, percent'),
});
type F = z.infer<typeof Forecast>;

const SYSTEM = 'You are a quantitative forecaster. You forecast the probability distribution of an anonymous liquid '
  + "asset's cumulative log return over the next 7 days. Think carefully about volatility clustering, fat tails and "
  + 'drift. Be calibrated: a 90% interval should contain the outcome 90% of the time, no more and no less.';

interface Closes { dates: string[]; closes: number[] }
interface MarkovRow { date: string; realized: number; p: number; lo: number[]; hi: number[]; dist?: [number, number][] }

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

const fmt = (x: number) => x.toFixed(2);
const returnsBefore = (c: Closes, t: number) =>
  Array.from({ length: LOOKBACK }, (_, k) => 100 * Math.log(c.closes[t - LOOKBACK + 1 + k]! / c.closes[t - LOOKBACK + k]!));

function promptFor(probe: Probe, rets: number[], markov?: { p: number; q50: number; ranges: [number, number][] }): string {
  const series = `Daily log returns in percent, oldest first (last ${LOOKBACK} days):\n${rets.map(fmt).join(', ')}`;
  const ask = '\n\nForecast horizon: 7 days. Give the probability that the 7-day cumulative log return is positive, '
    + 'and the 1st, 2.5th, 5th, 25th, 50th, 75th, 95th, 97.5th and 99th percentiles of the 7-day cumulative log '
    + 'return in percent.';
  if (probe === 'paths' || !markov) return series + ask;
  const r = markov.ranges.map(([a, b], i) => `${[90, 95, 99][i]}% range [${fmt(a)}, ${fmt(b)}]%`).join('; ');
  return `${series}\n\nA regime-switching Markov model blended with prediction-market prices forecasts for the same `
    + `7 days: P(up) = ${markov.p.toFixed(3)}; median ${fmt(markov.q50)}%; ${r}. Use the series and this forecast to `
    + `give your own calibrated forecast.${ask}`;
}

/** Price where the forecast's survival curve crosses 0.5 (dist is [price, P(price > x)], prices ascending). */
function median(row: MarkovRow): number {
  return quantileOf(row.dist!, 0.5);
}

/** p-th percentile of a survival curve ([price, P(price > x)], prices ascending), interpolated linearly. */
export function quantileOf(d: [number, number][], p: number): number {
  const s = 1 - p;
  const i = d.findIndex(([, si], k) => si >= s && (d[k + 1]?.[1] ?? -1) < s);
  const [x0, s0] = d[i]!, [x1, s1] = d[i + 1]!;
  return x0 + ((s0 - s) / (s0 - s1)) * (x1 - x0);
}

const markovRows = (arm: 'combined' | 'model'): MarkovRow[] =>
  JSON.parse(readFileSync(join(MP, arm, `BTC-USD-${H}.json`), 'utf-8')) as MarkovRow[];

async function run(probe: Probe, window: Window) {
  const c = await loadCloses();
  const idx = new Map(c.dates.map((d, i) => [d, i]));
  const [from, to] = WINDOWS[window];
  const origins = c.dates.filter((d) => d >= from && d <= to);
  const shipped = window === '2026' ? new Map(markovRows('combined').map((r) => [r.date, r])) : new Map<string, MarkovRow>();
  mkdirSync(OUT, { recursive: true });
  const file = join(OUT, `${probe}-${window}.jsonl`);
  const lines = existsSync(file) ? readFileSync(file, 'utf-8').split('\n').filter(Boolean) : [];
  const done = new Set(lines.map((l) => JSON.parse(l) as { date: string; f?: F }).filter((r) => r.f).map((r) => r.date));
  const todo = origins.filter((d) => !done.has(d));
  console.log(`${probe} ${window}: ${origins.length} origins, ${todo.length} to call`);
  let next = 0;
  const worker = async () => {
    while (next < todo.length) {
      const date = todo[next++]!;
      const t = idx.get(date)!;
      const p0 = c.closes[t]!;
      let markov: { p: number; q50: number; ranges: [number, number][] } | undefined;
      if (probe === 'judgmental') {
        const row = shipped.get(date);
        if (!row) continue;
        const toRet = (x: number) => 100 * Math.log(x / p0);
        markov = { p: row.p, q50: toRet(median(row)), ranges: LEVELS.map((_, i) => [toRet(row.lo[i]!), toRet(row.hi[i]!)]) as [number, number][] };
      }
      const started = Date.now();
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const { response } = await callLlm(promptFor(probe, returnsBefore(c, t), markov), {
            model: MODEL, systemPrompt: SYSTEM, outputSchema: Forecast, timeoutMs: 600_000,
          });
          const f = Forecast.parse(response);
          appendFileSync(file, `${JSON.stringify({ date, f, ms: Date.now() - started })}\n`);
          break;
        } catch (e) {
          if (attempt === 3) appendFileSync(file, `${JSON.stringify({ date, error: (e as Error).message.slice(0, 300) })}\n`);
        }
      }
    }
  };
  await Promise.all(Array.from({ length: CONCURRENCY }, worker));
  console.log(`${probe} ${window}: done`);
}

/** Markov alone for the 2022 hindsight window (the saved rows start in 2024). */
async function markov2022(): Promise<MarkovRow[]> {
  const cacheFile = join(ROOT, 'markov-model-2022-dist.json');
  if (existsSync(cacheFile)) return JSON.parse(readFileSync(cacheFile, 'utf-8'));
  const c = await loadCloses();
  const end = c.dates.findIndex((d) => d > '2022-12-10');
  const cell = btcLiveCell(H);
  const res = await walkForward({
    ...cell.config, ticker: 'BTC-USD', prices: c.closes.slice(0, end), horizon: H,
    warmup: c.dates.indexOf(WINDOWS['2022'][0]), stride: 1, maxHistoryPrices: cell.maxHistoryPrices, randomState: 42,
  });
  if (res.errors.length) throw new Error(`Markov 2022: ${res.errors.length} errors, first ${res.errors[0]!.error}`);
  const rows = res.steps.map((s) => ({
    date: c.dates[s.t]!, realized: s.realizedPrice, p: s.predictedProb,
    lo: [s.central90CiLower!, s.central95CiLower!, s.central99CiLower!], hi: [s.central90CiUpper!, s.central95CiUpper!, s.central99CiUpper!],
    dist: (s.forecastDistribution ?? []).map((pt) => [pt.price, pt.probability] as [number, number]),
  }));
  mkdirSync(ROOT, { recursive: true });
  await Bun.write(cacheFile, JSON.stringify(rows));
  return rows;
}

/** A forecast as scored: log-price bounds at SCORE_LEVELS and P(up). */
interface Fc { date: string; b: [number, number][]; p: number }
interface Outcome extends Fc { y: number; up: number }

const plus = (d: string) => new Date(Date.parse(`${d}T00:00:00Z`) + H * 86_400_000).toISOString().slice(0, 10);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const sgn = (x: number, d = 4) => (x >= 0 ? '+' : '') + x.toFixed(d);

export function dsBounds(f: F, p0: number): [number, number][] {
  const q = QS.map((k) => f[k]).sort((a, b) => a - b).map((v) => Math.log(p0) + v / 100);
  return [[q[2]!, q[6]!], [q[1]!, q[7]!], [q[0]!, q[8]!]];
}
const refFc = (r: MarkovRow): Fc => ({
  date: r.date, p: r.p, b: SCORE_LEVELS.map((lv) => [Math.log(quantileOf(r.dist!, (1 - lv) / 2)), Math.log(quantileOf(r.dist!, (1 + lv) / 2))]),
});
const pool = (a: Fc, r: Fc, w: number): Fc => ({
  date: a.date, p: w * a.p + (1 - w) * r.p, b: a.b.map(([l, u], i) => [w * l + (1 - w) * r.b[i]![0], w * u + (1 - w) * r.b[i]![1]]),
});

/** Widen each level by the finite-sample conformal quantile of misses resolved by the origin; debias P(up) likewise. */
export function conformal(rows: Outcome[], minPast = 28): Fc[] {
  return rows.flatMap((t) => {
    const past = rows.filter((x) => plus(x.date) <= t.date);
    const n = past.length;
    if (n < minPast) return [];
    const b = SCORE_LEVELS.map((lv, i) => {
      const e = past.map((x) => Math.max(x.b[i]![0] - x.y, x.y - x.b[i]![1])).sort((a, c) => a - c);
      const q = e[Math.min(n, Math.ceil((n + 1) * lv)) - 1]!;
      return [t.b[i]![0] - q, t.b[i]![1] + q] as [number, number];
    });
    return [{ date: t.date, b, p: Math.min(0.99, Math.max(0.01, t.p - mean(past.map((x) => x.p - x.up)))) }];
  });
}

function blockCi<T extends { date: string }>(items: T[], stat: (s: T[]) => number, alpha = 0.05, reps = 4000, block = 14): [number, number] {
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
  return [draws[Math.floor((alpha / 2) * reps)]!, draws[Math.ceil((1 - alpha / 2) * reps) - 1]!];
}

const intervalScore = (b: [number, number][], y: number) => SCORE_LEVELS.reduce((s, lv, i) => {
  const [l, u] = b[i]!, a = 1 - lv;
  return s + (u - l) + (2 / a) * Math.max(0, l - y) + (2 / a) * Math.max(0, y - u);
}, 0) / SCORE_LEVELS.length;

interface Pair { date: string; y: number; up: number; c: Fc; r: Fc }
/** Reference forecasts, read lazily: rows outside the scored windows may not reach the 1st/99th percentiles. */
interface Ref { get(date: string): Fc | undefined }
const TABLE_HEAD = '| comparison | n | interval score candidate vs ref, diff [CI] | coverage 90/95/98 candidate ; ref | Brier P(up) candidate ; ref, diff [CI] | verdict |\n|---|---|---|---|---|---|';

/** One table row: the candidate against the reference on the origins both have; verdict only if judged. */
function compare(label: string, cands: Fc[], ref: Ref, outcome: Map<string, { y: number; up: number }>, judged: boolean, alpha: number) {
  const pairs: Pair[] = cands.flatMap((c) => {
    const r = ref.get(c.date), o = outcome.get(c.date);
    return r && o ? [{ date: c.date, ...o, c, r }] : [];
  });
  if (!pairs.length) return console.log(`| ${label} | 0 | - | - | - | not run |`);
  const isOf = (s: Pair[], k: 'c' | 'r') => mean(s.map((x) => intervalScore(x[k].b, x.y)));
  const brOf = (s: Pair[], k: 'c' | 'r') => mean(s.map((x) => (x[k].p - x.up) ** 2));
  const inside = (x: Pair, k: 'c' | 'r', i: number) => (x.y >= x[k].b[i]![0] && x.y <= x[k].b[i]![1] ? 1 : 0);
  const dIs = (s: Pair[]) => isOf(s, 'c') - isOf(s, 'r');
  const dBr = (s: Pair[]) => brOf(s, 'c') - brOf(s, 'r');
  const isCi = blockCi(pairs, dIs, alpha), brCi = blockCi(pairs, dBr, alpha);
  const cov = (k: 'c' | 'r') => SCORE_LEVELS.map((_, i) => (100 * mean(pairs.map((x) => inside(x, k, i)))).toFixed(1)).join('/');
  const covOk = SCORE_LEVELS.every((lv, i) => { const ci = blockCi(pairs, (s) => mean(s.map((x) => inside(x, 'c', i))), alpha); return ci[0] <= lv && lv <= ci[1]; });
  const fails = [dIs(pairs) < 0 && isCi[1] < 0 ? '' : 'interval score', covOk ? '' : 'coverage', dBr(pairs) <= 0 ? '' : 'Brier'].filter(Boolean);
  const verdict = judged ? (fails.length ? `fails (${fails.join(', ')})` : 'PASSES') : 'reference';
  console.log(`| ${label} | ${pairs.length} | ${isOf(pairs, 'c').toFixed(4)} vs ${isOf(pairs, 'r').toFixed(4)}, ${sgn(dIs(pairs))} [${sgn(isCi[0])}, ${sgn(isCi[1])}] | ${cov('c')} ; ${cov('r')} | ${brOf(pairs, 'c').toFixed(4)} ; ${brOf(pairs, 'r').toFixed(4)}, ${sgn(dBr(pairs))} [${sgn(brCi[0])}, ${sgn(brCi[1])}] | ${verdict} |`);
}

async function loadScoring() {
  const c = await loadCloses();
  const close = new Map(c.dates.map((d, i) => [d, c.closes[i]!]));
  const outcome = new Map(c.dates.flatMap((d) => {
    const p0 = close.get(d)!, pT = close.get(plus(d));
    return pT === undefined ? [] : [[d, { y: Math.log(pT), up: pT > p0 ? 1 : 0 }] as const];
  }));
  const deepseek = (probe: Probe, window: Window): Fc[] => {
    const file = join(OUT, `${probe}-${window}.jsonl`);
    if (!existsSync(file)) return [];
    return readFileSync(file, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as { date: string; f?: F })
      .flatMap((r) => (r.f ? [{ date: r.date, b: dsBounds(r.f, close.get(r.date)!), p: Math.min(1, Math.max(0, r.f.p_up)) }] : []))
      .sort((a, b) => a.date.localeCompare(b.date));
  };
  const refMap = (rows: MarkovRow[]): Ref => {
    const byDate = new Map(rows.map((r) => [r.date, r]));
    return { get: (d) => { const r = byDate.get(d); return r && refFc(r); } };
  };
  return { outcome, deepseek, shipped: refMap(markovRows('combined')), refMap };
}

async function score() {
  const { outcome, deepseek, shipped, refMap } = await loadScoring();
  console.log(TABLE_HEAD);
  compare('paths vs shipped, 2026', deepseek('paths', '2026'), shipped, outcome, true, 0.05);
  compare('judgmental vs shipped, 2026', deepseek('judgmental', '2026'), shipped, outcome, true, 0.05);
  compare('paths vs Markov alone, 2026', deepseek('paths', '2026'), refMap(markovRows('model')), outcome, false, 0.05);
  compare('paths vs Markov alone, 2022 (hindsight)', deepseek('paths', '2022'), refMap(await markov2022()), outcome, false, 0.05);
}

async function blend() {
  const { outcome, deepseek, shipped } = await loadScoring();
  const paths = deepseek('paths', '2026'), judg = deepseek('judgmental', '2026');
  const pooled = (cs: Fc[], w: number) => cs.flatMap((c) => { const r = shipped.get(c.date); return r ? [pool(c, r, w)] : []; });
  const withOutcome = paths.flatMap((c) => { const o = outcome.get(c.date); return o ? [{ ...c, ...o }] : []; });
  const alpha = 0.05 / 4;
  console.log(TABLE_HEAD);
  compare('pool-50 (paths 0.5, shipped 0.5)', pooled(paths, 0.5), shipped, outcome, true, alpha);
  compare('pool-25 (paths 0.25, shipped 0.75)', pooled(paths, 0.25), shipped, outcome, true, alpha);
  compare('judgmental pool-50', pooled(judg, 0.5), shipped, outcome, true, alpha);
  compare('conformal paths', conformal(withOutcome), shipped, outcome, true, alpha);
}

if (import.meta.main) {
  const [cmd, a1, a2] = process.argv.slice(2);
  if (cmd === 'run' && (a1 === 'paths' || a1 === 'judgmental') && (a2 === '2026' || a2 === '2022')) await run(a1, a2);
  else if (cmd === 'score') await score();
  else if (cmd === 'blend') await blend();
  else throw new Error('usage: run <paths|judgmental> <2026|2022> | score | blend');
  process.exit(0);
}
