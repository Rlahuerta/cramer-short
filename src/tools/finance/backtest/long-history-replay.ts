/** Research-only wrapper for the dated manifests from research.backtest.long_history_inputs. */
import { createHash } from 'node:crypto';
import { rename } from 'node:fs/promises';
import { join } from 'node:path';
import { interpolateSurvival, replayMarkovTool } from '../markov-distribution.js';
import { schedule } from './direction-replay.js';
import { anchorsAtFromHistory, type AnchorHistoryFixture } from './polymarket-anchor-history.js';
import { fitHmm } from './walk-forward.js';

interface Schedule {
  dates: string[];
  closes: number[];
  prefix: string[];
  start: number;
  width: number;
  horizons: number[];
}

interface Panel extends Schedule {
  ticker: string;
  panel: string;
  version: string;
  closeTimes: string[];
  seed: number;
}

export function datedSchedule(data: Schedule, markets?: ReturnType<typeof anchorsAtFromHistory>) {
  if (data.dates.length !== data.prefix.length) throw new Error('Missing prefix');
  return schedule(data, data.horizons, data.width, data.start, markets)
    .map(row => ({ ...row, prefix: data.prefix[row.t] }));
}

async function save(path: string, records: unknown[]) {
  await Bun.write(path + '.partial', Bun.gzipSync(JSON.stringify(records), { level: 1 }));
  await rename(path + '.partial', path);
}

async function replay(root: string, arm: string, name: string) {
  if (arm !== 'reference' && arm !== 'marginal') throw new Error('Unknown replay');
  const manifest = await Bun.file(join(root, 'manifest.json')).json();
  const content = await Bun.file(join(root, 'inputs', name + '.json')).text();
  if (createHash('sha256').update(content).digest('hex') !== manifest.inputs[name] || manifest.bun !== Bun.version) {
    throw new Error('Input snapshot or runtime changed');
  }
  const data: Panel = JSON.parse(content);
  const { ticker, panel, version, dates, closes, width, seed } = data;
  if (name !== [version, panel, ticker].join('.') || seed !== manifest.seed) throw new Error('Incorrect panel');
  let anchors;
  if (panel === 'anchors') {
    const file = ticker === 'BTC-USD' ? 'polymarket-btc-anchor-history' : 'polymarket-eth-ladder-history-2025-2026';
    const fixture: AnchorHistoryFixture = await Bun.file(join(import.meta.dir, '../fixtures', file + '.json')).json();
    anchors = anchorsAtFromHistory(dates, fixture.markets);
  }
  const marginalTransitions = arm === 'marginal' && !anchors;
  const results = [];
  const rowsByHorizon = datedSchedule(data, anchors);
  const dest = join(root, arm, name);
  const chunkSize = 1024;
  for (let i = 0; i < rowsByHorizon.length; i += chunkSize) {
    const rows = rowsByHorizon.slice(i, i + chunkSize);
    const path = dest + '.' + manifest.inputs[name] + '.' + i + '.json.gz';
    const file = Bun.file(path);
    if (await file.exists()) {
      const saved = JSON.parse(new TextDecoder().decode(Bun.gunzipSync(await file.bytes())));
      if (saved.length !== rows.length || rows.some((r,j) => r.snapshot !== saved[j].snapshot || r.prefix !== saved[j].prefix)) {
        throw new Error('Checkpoint mismatch');
      }
      results.push(...saved);
      continue;
    }
    const traces = [];
    for (const { t, h, date, spot, y, settle, snapshot, prefix } of rows) {
      const markets = anchors?.(t);
      const { forecast, fits, output } = await replayMarkovTool({
        ticker, horizon: h, historicalPrices: closes.slice(t + 1 - width, t + 1), currentPrice: spot,
        polymarketMarkets: markets?.markets ?? [], trajectory: false,
      }, { randomState: seed, referenceTimeMs: markets?.referenceTimeMs ?? Date.parse(data.closeTimes[t]), fitHmm,
        marginalTransitions });
      if (marginalTransitions) traces.push(fits.map(f => f.transitions));
      const grid = forecast.distribution;
      const p = interpolateSurvival(grid, spot);
      if (forecast.currentPrice !== spot || !(p >= 0 && p <= 1)) throw new Error('Invalid forecast ' + snapshot);
      const validGrid = grid[0].price < spot && spot < grid.at(-1)!.price && p > 0 && p < 1 &&
        grid.every((v,i) => Number.isFinite(v.price) && v.probability >= 0 && v.probability <= 1 &&
          (!i || (v.price > grid[i-1].price && v.probability <= grid[i-1].probability)));
      const { diagnostics, actionSignal } = output.canonical;
      results.push({ date, h, settle, snapshot, prefix, y, p, rec: forecast.actionSignal.recommendation,
        emitted: actionSignal?.recommendation ?? diagnostics.status, published: output.distribution != null,
        shown: actionSignal != null, rerun: fits.length > 1, break: fits[0].breakDetected,
        floor: fits[0].pUpFloor, validGrid, decision: forecast.decisionSurface,
        ...(marginalTransitions ? {
          affected: fits.some(f => f.transitions![0].changed),
          branch: fits[0].transitions![0].branch,
          splitChanges: fits.reduce((n,f) => n + f.transitions!.slice(1).filter(t => t.changed).length, 0),
        } : {}) });
    }
    if (traces.length) await save(path + '.matrices.gz', traces);
    await save(path, results.slice(i));
  }
  await save(dest + '.json.gz', results);
  console.log(arm, name, results.length);
}

if (import.meta.main) await replay(process.argv[2], process.argv[3], process.argv[4]);
