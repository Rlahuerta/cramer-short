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
 *   bun run scripts/deepseek-forecast-probe.ts run <paths|judgmental> <2026|2022>
 *   bun run scripts/deepseek-forecast-probe.ts score
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { z } from 'zod';
import { callLlm } from '../src/model/llm.js';
import { btcLiveCell } from '../src/tools/finance/backtest/live-config-benchmark.js';
import { walkForward } from '../src/tools/finance/backtest/walk-forward.js';

const MODEL = 'ollama:deepseek-v4.1-flash:cloud';
const H = 7;
const LOOKBACK = 90;
const CONCURRENCY = 4;
const WINDOWS = { '2026': ['2026-07-01', '2026-11-18'], '2022': ['2022-07-01', '2022-11-18'] } as const;
type Window = keyof typeof WINDOWS;
type Probe = 'paths' | 'judgmental';
const FIXTURES = join(import.meta.dir, '..', 'src/tools/finance/fixtures');
const OUT = join(process.cwd(), '.cramer-short', 'deepseek-probe');
const MP = join(process.cwd(), '.cramer-short', 'mp-calibration');
const SEAM = '2026-01-01';
const LEVELS = [0.9, 0.95, 0.99];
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
  const d = row.dist!;
  const i = d.findIndex(([, s], k) => s >= 0.5 && (d[k + 1]?.[1] ?? 0) < 0.5);
  const [x0, s0] = d[i]!, [x1, s1] = d[i + 1]!;
  return x0 + ((s0 - 0.5) / (s0 - s1)) * (x1 - x0);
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
  const cacheFile = join(OUT, 'markov-model-2022.json');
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
  }));
  mkdirSync(OUT, { recursive: true });
  await Bun.write(cacheFile, JSON.stringify(rows));
  return rows;
}

interface Scored { date: string; y: number; dsIs: number; refIs: number; dsIn: number[]; refIn: number[]; dsP: number; refP: number }
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const sgn = (x: number, d = 4) => (x >= 0 ? '+' : '') + x.toFixed(d);

function blockCi<T extends { date: string }>(items: T[], stat: (s: T[]) => number, reps = 1000, block = 14): [number, number] {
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

const isFromLogBounds = (bounds: [number, number][], y: number) => LEVELS.reduce((s, lv, i) => {
  const [l, u] = bounds[i]!, a = 1 - lv;
  return s + (u - l) + (2 / a) * Math.max(0, l - y) + (2 / a) * Math.max(0, y - u);
}, 0) / LEVELS.length;

async function score() {
  const c = await loadCloses();
  const close = new Map(c.dates.map((d, i) => [d, c.closes[i]!]));
  const plus = (d: string) => new Date(Date.parse(`${d}T00:00:00Z`) + H * 86_400_000).toISOString().slice(0, 10);
  const load = (probe: Probe, window: Window) => {
    const file = join(OUT, `${probe}-${window}.jsonl`);
    if (!existsSync(file)) return [];
    return readFileSync(file, 'utf-8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as { date: string; f?: F; ms?: number; error?: string });
  };
  const sets: [string, Probe, Window, MarkovRow[]][] = [
    ['paths vs shipped, 2026', 'paths', '2026', markovRows('combined')],
    ['judgmental vs shipped, 2026', 'judgmental', '2026', markovRows('combined')],
    ['paths vs Markov alone, 2026', 'paths', '2026', markovRows('model')],
    ['paths vs Markov alone, 2022 (hindsight)', 'paths', '2022', await markov2022()],
  ];
  console.log('| comparison | n (errors) | median call | interval score DeepSeek vs ref, diff [95% CI] | coverage 90/95/99 DeepSeek ; ref | Brier P(up) DeepSeek ; ref, diff [CI] | verdict |');
  console.log('|---|---|---|---|---|---|---|');
  for (const [label, probe, window, refRows] of sets) {
    const ref = new Map(refRows.map((r) => [r.date, r]));
    const recs = load(probe, window);
    const errors = recs.filter((r) => !r.f).length;
    const scored: Scored[] = recs.flatMap((r) => {
      const m = ref.get(r.date);
      const p0 = close.get(r.date), pT = close.get(plus(r.date));
      if (!r.f || !m || p0 === undefined || pT === undefined) return [];
      const q = QS.map((k) => r.f![k]).sort((a, b) => a - b).map((v) => Math.log(p0) + v / 100);
      const ds: [number, number][] = [[q[2]!, q[6]!], [q[1]!, q[7]!], [q[0]!, q[8]!]];
      const rf: [number, number][] = LEVELS.map((_, i) => [Math.log(m.lo[i]!), Math.log(m.hi[i]!)]);
      const y = Math.log(pT);
      const up = pT > p0 ? 1 : 0;
      return [{ date: r.date, y: up, dsIs: isFromLogBounds(ds, y), refIs: isFromLogBounds(rf, y),
        dsIn: ds.map(([l, u]) => (y >= l && y <= u ? 1 : 0)), refIn: rf.map(([l, u]) => (y >= l && y <= u ? 1 : 0)),
        dsP: Math.min(1, Math.max(0, r.f.p_up)), refP: m.p }];
    });
    if (!scored.length) { console.log(`| ${label} | 0 (${errors}) | - | - | - | - | not run |`); continue; }
    const dIs = (s: Scored[]) => mean(s.map((x) => x.dsIs - x.refIs));
    const dBr = (s: Scored[]) => mean(s.map((x) => (x.dsP - x.y) ** 2 - (x.refP - x.y) ** 2));
    const isCi = blockCi(scored, dIs), brCi = blockCi(scored, dBr);
    const cov = (k: 'dsIn' | 'refIn') => LEVELS.map((_, i) => (100 * mean(scored.map((x) => x[k][i]!))).toFixed(1)).join('/');
    const covOk = LEVELS.every((lv, i) => { const ci = blockCi(scored, (s) => mean(s.map((x) => x.dsIn[i]!))); return ci[0] <= lv && lv <= ci[1]; });
    const ms = recs.filter((r) => r.ms).map((r) => r.ms!).sort((a, b) => a - b);
    const verdict = window === '2026' && label.includes('shipped')
      ? (isCi[1] < 0 && covOk && dBr(scored) <= 0 ? 'PASSES' : `fails (${[isCi[1] < 0 ? '' : 'interval score', covOk ? '' : 'coverage', dBr(scored) <= 0 ? '' : 'Brier'].filter(Boolean).join(', ')})`)
      : 'reference';
    console.log(`| ${label} | ${scored.length} (${errors}) | ${ms.length ? (ms[Math.floor(ms.length / 2)]! / 1000).toFixed(0) + 's' : '-'} | ${mean(scored.map((x) => x.dsIs)).toFixed(4)} vs ${mean(scored.map((x) => x.refIs)).toFixed(4)}, ${sgn(dIs(scored))} [${sgn(isCi[0])}, ${sgn(isCi[1])}] | ${cov('dsIn')} ; ${cov('refIn')} | ${mean(scored.map((x) => (x.dsP - x.y) ** 2)).toFixed(4)} ; ${mean(scored.map((x) => (x.refP - x.y) ** 2)).toFixed(4)}, ${sgn(dBr(scored))} [${sgn(brCi[0])}, ${sgn(brCi[1])}] | ${verdict} |`);
  }
}

const [cmd, a1, a2] = process.argv.slice(2);
if (cmd === 'run' && (a1 === 'paths' || a1 === 'judgmental') && (a2 === '2026' || a2 === '2022')) await run(a1, a2);
else if (cmd === 'score') await score();
else throw new Error('usage: run <paths|judgmental> <2026|2022> | score');
process.exit(0);
