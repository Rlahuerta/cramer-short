/**
 * Does Deribit's DVOL (30-day option-implied volatility index) give better BTC/ETH range widths than the shipped
 * forecast's own? Measurement only; nothing here changes the forecast.
 *
 * Shipped forecast: the combined (Markov + Polymarket) rows from scripts/markov-polymarket-calibration.ts, live
 * configuration, h = 1/2/3/7/14 days; BTC from 2024-03-17, ETH from 2025-08-25. Candidate: the same forecast with
 * every range scaled around its log median by k = sigma* / sigma_fc, where sigma_fc is the forecast's sigma read from
 * its 90% range, sigma_dvol = DVOL/100 x sqrt(h/365) at the origin's daily close, and
 * sigma* = sigma_fc^(1-w) x (c x sigma_dvol)^w. P(up) moves with the same map (shape and median unchanged).
 * c (0.50..1.50 by 0.05) and w (0, .25, .5, .75, 1) are fitted per horizon by mean interval score on BTC origins
 * resolved before 2025-01-01 (ETH has no rows then); w = 0 is the shipped forecast and wins ties.
 *
 * Rule, fixed before scoring (interval-test target). Test set: every origin from 2025-01-01, both assets, all five
 * horizons, pooled. DVOL passes if the paired interval score (mean over 90/95/99%, log price; candidate minus shipped)
 * has a 95% day-block CI (28-day blocks) entirely below 0, and the guards hold: the candidate's pooled coverage CI
 * contains nominal at each level; no level's paired change in |coverage - nominal| has a CI entirely above 0; the
 * paired Brier on P(up) has CI upper bound <= +0.0005. Reported, not judged: by asset, horizon, year and the
 * 2026-07..11 window. If w = 0 is fitted at every horizon the candidate is the shipped forecast and DVOL fails.
 *
 *   bun run scripts/dvol-width-test.ts fetch   # writes src/tools/finance/fixtures/deribit-dvol-2021-2026.json
 *   bun run scripts/dvol-width-test.ts score
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { dayBlockCi, stitchCloses } from '../src/tools/finance/backtest/crypto-interval-coverage.js';
import { interpolateSurvival } from '../src/tools/finance/markov-distribution.js';

const ASSETS = ['BTC-USD', 'ETH-USD'] as const;
export type Asset = (typeof ASSETS)[number];
const HORIZONS = [1, 2, 3, 7, 14];
const LEVELS = [0.9, 0.95, 0.99];
const Z90 = 1.6448536;
const FIT_END = '2025-01-01';
const C_GRID = Array.from({ length: 21 }, (_, i) => Math.round((0.5 + 0.05 * i) * 100) / 100);
const W_GRID = [0.25, 0.5, 0.75, 1];
const FIXTURES = join(import.meta.dir, '..', 'src/tools/finance/fixtures');
const DVOL_FILE = join(FIXTURES, 'deribit-dvol-2021-2026.json');
const ROWS = join(process.cwd(), '.cramer-short', 'mp-calibration', 'combined');

interface Row { date: string; realized: number; p: number; lo: number[]; hi: number[]; dist: [number, number][] }
export interface Series { dates: string[]; closes: number[] }
interface Fc { lo: number[]; hi: number[]; p: number }
interface Case { asset: Asset; h: number; date: string; y: number; up: number; p0: number; sFc: number; sig: number[]; row: Row }
/** A sigma for the h-day log return at an origin (undefined where the source has no value). */
export interface SigmaSource { name: string; at: (asset: Asset, date: string, h: number) => number | undefined }

export const sigmaOf = (r: Pick<Row, 'lo' | 'hi'>) => (Math.log(r.hi[0]!) - Math.log(r.lo[0]!)) / (2 * Z90);
export const widthRatio = (sFc: number, sDv: number, c: number, w: number) => (sFc ** (1 - w) * (c * sDv) ** w) / sFc;

const survival = (r: Row, x: number) =>
  interpolateSurvival(r.dist.map(([price, probability]) => ({ price, probability })) as never, x);
function median(r: Row): number {
  const d = r.dist;
  const i = d.findIndex(([, s], k) => s >= 0.5 && (d[k + 1]?.[1] ?? -1) < 0.5);
  const [x0, s0] = d[i]!, [x1, s1] = d[i + 1]!;
  return x0 + ((s0 - 0.5) / (s0 - s1)) * (x1 - x0);
}

/** Every range scaled by k around the log median; P(up) shifted by the change the same map makes at the origin. */
export function rescale(r: Row, p0: number, k: number): Fc {
  const m = Math.log(median(r));
  const s = (b: number) => m + k * (Math.log(b) - m);
  const shift = survival(r, Math.exp(m + (Math.log(p0) - m) / k)) - survival(r, p0);
  return { lo: r.lo.map(s), hi: r.hi.map(s), p: Math.min(1, Math.max(0, r.p + shift)) };
}
const shipped = (r: Row): Fc => ({ lo: r.lo.map(Math.log), hi: r.hi.map(Math.log), p: r.p });

const intervalScore = (f: Fc, y: number) => LEVELS.reduce((s, lv, i) => {
  const a = 1 - lv, l = f.lo[i]!, u = f.hi[i]!;
  return s + (u - l) + (2 / a) * Math.max(0, l - y) + (2 / a) * Math.max(0, y - u);
}, 0) / LEVELS.length;
const inside = (f: Fc, y: number, i: number) => (y >= f.lo[i]! && y <= f.hi[i]! ? 1 : 0);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const plus = (d: string, h: number) => new Date(Date.parse(`${d}T00:00:00Z`) + h * 86_400_000).toISOString().slice(0, 10);
const sgn = (x: number, d = 4) => (x >= 0 ? '+' : '') + x.toFixed(d);

async function fetchDvol() {
  const out: Record<string, { dates: string[]; closes: number[] }> = {};
  for (const cur of ['BTC', 'ETH']) {
    const rows = new Map<number, number>();
    let end = Date.now();
    for (let page = 0; page < 20; page++) {
      const res = await fetch(`https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=${cur}&start_timestamp=${Date.parse('2021-01-01')}&end_timestamp=${end}&resolution=1D`);
      if (!res.ok) throw new Error(`Deribit DVOL ${cur}: HTTP ${res.status}`);
      const j = (await res.json()) as { result: { data: number[][]; continuation: number | null } };
      for (const [t, , , , close] of j.result.data) rows.set(t!, close!);
      if (!j.result.continuation || !j.result.data.length) break;
      end = j.result.continuation;
    }
    const ts = [...rows.keys()].sort((a, b) => a - b);
    out[cur] = { dates: ts.map((t) => new Date(t).toISOString().slice(0, 10)), closes: ts.map((t) => rows.get(t)!) };
    console.log(`${cur}: ${ts.length} days ${out[cur].dates[0]}..${out[cur].dates.at(-1)}`);
  }
  await Bun.write(DVOL_FILE, JSON.stringify({ source: 'Deribit public/get_volatility_index_data, 1D candle close (end of UTC day)', ...out }));
}

const fx = async (n: string) => (await Bun.file(join(FIXTURES, n)).json()) as { tickers: Record<string, Series> };
/** Daily closes as the backtests stitch them: the 2021-2025 (BTC) or peer (ETH) fixture, then 2025-2026 from 2026. */
export async function loadCloses(asset: Asset): Promise<Series> {
  const early = (await fx(asset === 'BTC-USD' ? 'backtest-prices-2021-2025.json' : 'crypto-peer-prices.json')).tickers[asset]!;
  return stitchCloses(early, (await fx('crypto-prices-2025-2026.json')).tickers[asset]!, '2026-01-01');
}

async function loadCases(sources: SigmaSource[], horizons: number[]): Promise<Case[]> {
  const cases: Case[] = [];
  for (const asset of ASSETS) {
    const c = await loadCloses(asset);
    const close = new Map(c.dates.map((d, i) => [d, c.closes[i]!]));
    for (const h of horizons) {
      for (const row of JSON.parse(readFileSync(join(ROWS, `${asset}-${h}.json`), 'utf-8')) as Row[]) {
        const p0 = close.get(row.date), sig = sources.map((src) => src.at(asset, row.date, h));
        if (p0 === undefined || sig.some((v) => v === undefined)) continue;
        cases.push({ asset, h, date: row.date, y: Math.log(row.realized), up: row.realized > p0 ? 1 : 0, p0,
          sFc: sigmaOf(row), sig: sig as number[], row });
      }
    }
  }
  return cases;
}

async function dvolSource(): Promise<SigmaSource> {
  const dvol = (await Bun.file(DVOL_FILE).json()) as Record<string, Series>;
  const byCur = new Map(['BTC', 'ETH'].map((cur) => [cur, new Map(dvol[cur]!.dates.map((d, i) => [d, dvol[cur]!.closes[i]!]))]));
  return { name: 'DVOL', at: (asset, date, h) => {
    const v = byCur.get(asset.slice(0, 3))!.get(date);
    return v === undefined ? undefined : (v / 100) * Math.sqrt(h / 365);
  } };
}

/**
 * Fit (source, c, w) per horizon on BTC origins resolved before FIT_END, score every origin from FIT_END against the
 * shipped forecast and print the tables and the rule. w = 0 (the shipped forecast) wins ties.
 */
export async function scoreWidth(sources: SigmaSource[], horizons: number[], name: string) {
  const cases = await loadCases(sources, horizons);
  const fitSet = cases.filter((x) => x.asset === 'BTC-USD' && plus(x.date, x.h) < FIT_END);
  const testSet = cases.filter((x) => x.date >= FIT_END);
  const candidate = (x: Case, p: { si: number; c: number; w: number }) =>
    (p.w === 0 ? shipped(x.row) : rescale(x.row, x.p0, widthRatio(x.sFc, x.sig[p.si]!, p.c, p.w)));
  const params = new Map<number, { si: number; c: number; w: number }>();
  console.log('Fitted per horizon (BTC, origins resolved before 2025-01-01):');
  for (const h of horizons) {
    const fs = fitSet.filter((x) => x.h === h);
    const isOf = (p: { si: number; c: number; w: number }) => mean(fs.map((x) => intervalScore(candidate(x, p), x.y)));
    let best = { si: 0, c: 1, w: 0, s: isOf({ si: 0, c: 1, w: 0 }) };
    const base = best.s;
    for (const si of sources.keys()) for (const w of W_GRID) for (const c of C_GRID) {
      const s = isOf({ si, c, w });
      if (s < best.s - 1e-12) best = { si, c, w, s };
    }
    params.set(h, best);
    const ratios = sources.map((src, si) => `${src.name} ${mean(fs.map((x) => x.sig[si]! / x.sFc)).toFixed(2)}`).join(', ');
    console.log(`  h=${h}: n=${fs.length}, source ${best.w === 0 ? '-' : sources[best.si]!.name}, c=${best.c.toFixed(2)}, w=${best.w}, fit interval score ${best.s.toFixed(4)} vs shipped ${base.toFixed(4)}; mean sigma / sigma_fc: ${ratios}`);
  }

  interface Pair { date: string; asset: Asset; h: number; y: number; up: number; c: Fc; s: Fc }
  const pairs: Pair[] = testSet.map((x) => ({ date: x.date, asset: x.asset, h: x.h, y: x.y, up: x.up, s: shipped(x.row),
    c: candidate(x, params.get(x.h)!) }));
  const dIs = (ps: Pair[]) => mean(ps.map((x) => intervalScore(x.c, x.y) - intervalScore(x.s, x.y)));
  const dBr = (ps: Pair[]) => mean(ps.map((x) => (x.c.p - x.up) ** 2 - (x.s.p - x.up) ** 2));
  const cov = (ps: Pair[], k: 'c' | 's', i: number) => mean(ps.map((x) => inside(x[k], x.y, i)));
  const covTxt = (ps: Pair[], k: 'c' | 's') => LEVELS.map((_, i) => (100 * cov(ps, k, i)).toFixed(1)).join('/');

  const line = (label: string, ps: Pair[]) => {
    if (!ps.length) return console.log(`| ${label} | 0 | - | - |`);
    const ci = dayBlockCi(ps, dIs);
    console.log(`| ${label} | ${ps.length} | ${sgn(dIs(ps))} [${sgn(ci[0])}, ${sgn(ci[1])}] | ${covTxt(ps, 'c')} ; ${covTxt(ps, 's')} | ${sgn(dBr(ps), 5)} |`);
  };
  console.log('\n| test set | n | interval score diff, candidate - shipped [95% CI] | coverage 90/95/99 candidate ; shipped | Brier diff |\n|---|---|---|---|---|');
  line('pooled (rule)', pairs);
  for (const a of ASSETS) line(a, pairs.filter((x) => x.asset === a));
  for (const h of horizons) line(`h = ${h}`, pairs.filter((x) => x.h === h));
  for (const y of ['2025', '2026']) line(`year ${y}`, pairs.filter((x) => x.date.startsWith(y)));
  line('2026-07..11', pairs.filter((x) => x.date >= '2026-07-01'));

  const isCi = dayBlockCi(pairs, dIs), brCi = dayBlockCi(pairs, dBr);
  const covOk = LEVELS.map((lv, i) => { const ci = dayBlockCi(pairs, (ps) => cov(ps, 'c', i)); return ci[0] <= lv && lv <= ci[1]; });
  const missOk = LEVELS.map((lv, i) => dayBlockCi(pairs, (ps) => Math.abs(cov(ps, 'c', i) - lv) - Math.abs(cov(ps, 's', i) - lv))[0] <= 0);
  const allShipped = [...params.values()].every((p) => p.w === 0);
  const checks: [string, boolean][] = [
    [`${name} used at some horizon (w > 0)`, !allShipped],
    [`interval score CI upper < 0 (${sgn(isCi[1])})`, isCi[1] < 0],
    [`coverage CI contains nominal at 90/95/99 (${covOk.join('/')})`, covOk.every(Boolean)],
    [`no level's |coverage - nominal| worsens significantly (${missOk.join('/')})`, missOk.every(Boolean)],
    [`Brier CI upper <= +0.0005 (${sgn(brCi[1], 5)})`, brCi[1] <= 0.0005],
  ];
  console.log('\nRule:');
  for (const [label, ok] of checks) console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${label}`);
  console.log(`Verdict: ${name} ${checks.every(([, ok]) => ok) ? 'PASSES' : 'fails'}`);
}

if (import.meta.main) {
  const cmd = process.argv[2];
  if (cmd === 'fetch') await fetchDvol();
  else if (cmd === 'score') await scoreWidth([await dvolSource()], HORIZONS, 'DVOL');
  else throw new Error('usage: fetch | score');
  process.exit(0);
}
