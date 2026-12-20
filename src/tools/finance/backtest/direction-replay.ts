/** Offline, origin-by-origin wrapper replay. See docs/markov-directional-performance-plan.md. */
import { createHash } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { interpolateSurvival, replayMarkovTool } from '../markov-distribution.js';
import { anchorsAtFromHistory, type AnchorHistoryFixture } from './polymarket-anchor-history.js';
import { LONG_HISTORY_TICKERS } from './long-history-skill.js';
import { extractCentralCI, fitHmm } from './walk-forward.js';

type Series = { closes: number[]; dates: string[] };
const hash = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const seed = 42;

export function schedule(series: Series, horizons: number[], width: number, start: number,
  anchorsAt?: ReturnType<typeof anchorsAtFromHistory>) {
  const { closes, dates } = series;
  if (dates.length !== closes.length || !Number.isInteger(width) || width < 1 ||
      !Number.isInteger(start) || start < width - 1 || new Set(horizons).size !== horizons.length ||
      !horizons.length || horizons.some(h => !Number.isInteger(h) || h < 1) ||
      dates.some((d, i) => !Number.isFinite(Date.parse(d)) || new Date(d).toISOString().slice(0, 10) !== d ||
        (i > 0 && dates[i - 1] >= d)) ||
      closes.some(p => !Number.isFinite(p) || p <= 0)) throw new Error('Invalid price calendar or schedule');
  return horizons.flatMap(h => {
    const rows = [];
    for (let t = start; t + h < dates.length; t++) {
      const spot = closes[t], realized = closes[t + h];
      const snapshot = hash([dates[t], h, closes.slice(t + 1 - width, t + 1), anchorsAt?.(t)]);
      rows.push({ t, h, date: dates[t], settle: dates[t + h], spot, realized, y: Number(realized > spot), snapshot });
    }
    return rows;
  });
}

async function fixture(name: string) {
  return Bun.file(join(import.meta.dir, '../fixtures', name + '.json')).json();
}

async function panelData(id: string) {
  const [panel, ticker] = id.split('.');
  const history = panel === 'history';
  const btc = ticker === 'BTC-USD';
  const width = btc ? 252 : ticker === 'ETH-USD' ? 120 : ['GLD', 'IAU'].includes(ticker) ? 174 : 83;
  const series: Series = (await fixture(ticker === 'ETH-USD' ? 'crypto-peer-prices' : 'backtest-prices-2021-2025')).tickers[ticker];
  const start = history ? width : series.closes.length;
  const horizons = history ? [1, 2, 3, 5, 7, 10, 14, 20, 30] : [1, 2, 3, 7, 14];
  if (!history) {
    const late: Series = (await fixture('crypto-prices-2025-2026')).tickers[ticker];
    const seam = late.dates.indexOf('2026-01-01');
    if (seam < 0 || series.dates.at(-1) !== '2025-12-31') throw new Error('Invalid crypto seam');
    series.closes.push(...late.closes.slice(seam));
    series.dates.push(...late.dates.slice(seam));
    if (series.dates.some((d, i) => i && Date.parse(d) - Date.parse(series.dates[i - 1]) !== 86400000)) {
      throw new Error('Missing daily crypto close');
    }
  }
  let anchorsAt;
  if (panel === 'anchors') {
    const archive: AnchorHistoryFixture = await fixture(btc ? 'polymarket-btc-anchor-history' : 'polymarket-eth-ladder-history-2025-2026');
    anchorsAt = anchorsAtFromHistory(series.dates, archive.markets);
  }
  return { ticker, series, width, anchorsAt, rows: schedule(series, horizons, width, start, anchorsAt) };
}

async function plan(dir: string) {
  const ids = [...LONG_HISTORY_TICKERS.map(t => 'history.' + t),
    'stress.BTC-USD', 'stress.ETH-USD', 'anchors.BTC-USD', 'anchors.ETH-USD'];
  await mkdir(join(dir, 'schedule'), { recursive: true });
  const panels = [];
  for (const id of ids) {
    const { rows, width, series } = await panelData(id);
    panels.push({ id, width, count: rows.length, digest: hash(rows), prices: hash(series) });
    await Bun.write(join(dir, 'schedule', id + '.json'), JSON.stringify(rows));
  }
  await Bun.write(join(dir, 'manifest.json'), JSON.stringify({
    version: 1, baseline: '9d56f6c', bun: Bun.version, seed, stride: 1,
    calendar: 'fixture closes, observed steps, UTC day-end for anchor availability',
    adjustment: 'as supplied, no further adjustment', panels,
  }, null, 2));
}

async function run(dir: string, id: string, arm: string) {
  const { series, ticker, width, rows, anchorsAt } = await panelData(id);
  const manifest = await Bun.file(join(dir, 'manifest.json')).json();
  const panel = manifest.panels.find((p: { id: string }) => p.id === id);
  if (!panel || hash(rows) !== panel.digest || hash(series) !== panel.prices) throw new Error('Input snapshot changed');
  const gain = arm === 'pooled' || arm === 'half' || arm === 'share' ? arm : undefined;
  const nonBtcBreak = arm === 'frequency' || arm === 'refit' ? arm : undefined;
  if (arm !== 'reference' && !gain && !nonBtcBreak) throw new Error('Unknown experiment');
  const results = [];
  for (const row of rows) {
    const { t, h, date, spot, snapshot } = row;
    const { forecast, fits, output } = await replayMarkovTool({
      ticker, horizon: h, historicalPrices: series.closes.slice(t + 1 - width, t + 1), currentPrice: spot,
      polymarketMarkets: anchorsAt?.(t).markets ?? [], trajectory: false,
    }, { randomState: seed, referenceTimeMs: Date.parse(date + 'T23:59:59Z'), fitHmm, gain, nonBtcBreak });
    const { diagnostics: meta, actionSignal } = output.canonical;
    const p = interpolateSurvival(forecast.distribution, spot);
    const intervals = [0.1, 0.05, 0.01].flatMap(alpha => {
      const { ciLower, ciUpper } = extractCentralCI(forecast.distribution, spot, alpha);
      return [ciLower, ciUpper];
    });
    if (forecast.currentPrice !== spot || !(p >= 0 && p <= 1) ||
        intervals.some(x => !(x > 0 && Number.isFinite(x)))) throw new Error(`Invalid forecast ${snapshot}`);
    results.push({ t, h, snapshot, p, rec: forecast.actionSignal.recommendation, intervals,
      emitted: actionSignal?.recommendation ?? meta.status, weight: meta.anchorWeight,
      trusted: meta.trustedAnchors, mode: meta.calibrationMode, fits });
  }
  await mkdir(join(dir, arm), { recursive: true });
  await Bun.write(join(dir, arm, id + '.json'), JSON.stringify(results));
  console.log(arm, id, results.length);
}

if (import.meta.main) {
  const [dir, arm, id] = process.argv.slice(2);
  if (arm === 'plan') await plan(dir);
  else await run(dir, id, arm);
}
