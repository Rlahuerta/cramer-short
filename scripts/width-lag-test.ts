/**
 * Do the shipped 7- and 14-day BTC/ETH ranges follow the wrong volatility? Measurement only; nothing here changes the
 * forecast.
 *
 * Diagnosis (2026-11-28, descriptive, data before 2025 only): the 7-day forecast width follows the last 7-14 days'
 * volatility (Spearman 0.61 on 2024 origins; 251-day window 0.29), but for 7-14 day BTC moves (2021-2024) the long
 * windows rank the coming |move| best (120 days 0.125 at 7d, 251 days 0.104 at 14d) and 7-30 days barely do
 * (-0.07..+0.06). The width rises after a spike as volatility is about to calm down (width vs next |move|: -0.03 at
 * 7d, -0.18 at 14d on 2024 origins).
 *
 * Candidate: the shipped combined forecast (scripts/markov-polymarket-calibration.ts rows, h = 7 and 14 only) with its
 * ranges scaled toward c x sigma_long, sigma_long = root mean square of the last W daily log returns at the origin x
 * sqrt(h), W in {120, 251}; (W, c, w) fitted per horizon exactly as the DVOL test fits (c, w)
 * (scripts/dvol-width-test.ts: BTC origins resolved before 2025-01-01, mean interval score, w = 0 wins ties).
 *
 * Rule, fixed before scoring: the DVOL test's rule on h = 7 and 14 pooled, every origin from 2025-01-01, BTC and ETH:
 * paired interval score 95% day-block CI (28-day blocks) entirely below 0; candidate pooled coverage CI contains
 * nominal at 90/95/99; no level's paired |coverage - nominal| change has a CI entirely above 0; paired Brier CI upper
 * <= +0.0005; and w > 0 at some horizon.
 *
 *   bun run scripts/width-lag-test.ts score
 */
import { type Asset, loadCloses, scoreWidth, type SigmaSource } from './dvol-width-test.js';

const WINDOWS = [120, 251];

/** Root mean square of the w daily log returns ending at index t; undefined without w returns before it. */
export function trailingVol(closes: readonly number[], t: number, w: number): number | undefined {
  if (t < w) return undefined;
  let s = 0;
  for (let i = t - w + 1; i <= t; i++) s += Math.log(closes[i]! / closes[i - 1]!) ** 2;
  return Math.sqrt(s / w);
}

async function longWindowSources(): Promise<SigmaSource[]> {
  const series = new Map<Asset, { closes: number[]; idx: Map<string, number> }>();
  for (const asset of ['BTC-USD', 'ETH-USD'] as const) {
    const c = await loadCloses(asset);
    series.set(asset, { closes: c.closes, idx: new Map(c.dates.map((d, i) => [d, i])) });
  }
  return WINDOWS.map((w) => ({
    name: `${w}-day vol`,
    at: (asset, date, h) => {
      const s = series.get(asset)!, t = s.idx.get(date);
      const v = t === undefined ? undefined : trailingVol(s.closes, t, w);
      return v === undefined ? undefined : v * Math.sqrt(h);
    },
  }));
}

if (import.meta.main) {
  if (process.argv[2] !== 'score') throw new Error('usage: score');
  await scoreWidth(await longWindowSources(), [7, 14], 'Long-window volatility');
  process.exit(0);
}
