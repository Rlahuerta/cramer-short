/** Full-window one-step state study, before price overlays and BTC reruns. */
import { join } from 'node:path';
import { REGIME_STATES, STATE_INDEX, type TransitionMatrix } from '../markov-distribution/core.js';
import { computeStartStateMixture, computeTerminalStateWeights } from '../markov-distribution/confidence-intervals.js';
import { detectStructuralBreak } from '../markov-distribution/diagnostics.js';
import { getGoldShortHorizonLivePolicy } from '../markov-distribution/live-policies.js';
import { MetaRegimeDetector } from '../markov-distribution/meta-regime.js';
import { classifyRegimeState, computeAdaptiveThresholds } from '../markov-distribution/regime.js';
import { breakMatrix, estimateConditionalTransitionMatrices, estimateForecastTransitionMatrix } from '../markov-distribution/transition.js';
import { btcLiveCell } from './live-config-benchmark.js';
import { LONG_HISTORY_TICKERS } from './long-history-skill.js';

export function stateForecast(ticker: string, prices: number[], realized: number) {
  const btc = ticker === 'BTC-USD';
  const config = btc ? btcLiveCell(1).config : undefined;
  const threshold = config?.btcBreakDivergenceThreshold ?? getGoldShortHorizonLivePolicy(ticker, 1)?.breakDivergenceThreshold ?? .05;
  const returns = prices.slice(1).map((price, i) => (price - prices[i]) / prices[i]);
  const { returnThreshold } = computeAdaptiveThresholds(returns, config?.btcReturnThresholdMultiplier);
  const classify = (r: number) => classifyRegimeState(r, Math.abs(r), returnThreshold);
  const states = returns.map(classify);
  const { detected } = detectStructuralBreak(states, threshold, .1, config?.transitionDecayOverride);
  const start = btc ? computeStartStateMixture(states.slice(-5)) : undefined;
  const predict = (matrix: TransitionMatrix) => computeTerminalStateWeights(1, matrix, states.at(-1)!, start);
  let matrix = detected ? breakMatrix(states) : estimateForecastTransitionMatrix(states);
  if (!detected && btc) {
    const env = new MetaRegimeDetector().fit(returns);
    if (!env.current_environment) throw new Error('Empty BTC training history');
    matrix = estimateConditionalTransitionMatrices(states, env.environment_sequence, undefined,
      config?.transitionDecayOverride)[env.current_environment];
  }
  const current = predict(matrix);
  const affected = detected && !btc;
  const last = prices.at(-1)!;
  return {
    threshold, break: detected, affected, current,
    observed: STATE_INDEX[classify((realized - last) / last)],
    unconditional: REGIME_STATES.map(state => states.filter(s => s === state).length / states.length),
    frequency: affected ? predict(breakMatrix(states, 'frequency')) : current,
    refit: affected ? predict(breakMatrix(states, 'refit')) : current,
  };
}

if (import.meta.main) {
  const dir = process.argv[2];
  const fixture = await Bun.file(join(import.meta.dir, '../fixtures/backtest-prices-2021-2025.json')).json();
  for (const mode of ['matched', 'fixed']) {
    const rows = [];
    for (const ticker of LONG_HISTORY_TICKERS) {
      const { dates, closes } = fixture.tickers[ticker];
      const width = mode === 'fixed' || ticker === 'BTC-USD' ? 252 : getGoldShortHorizonLivePolicy(ticker, 1) ? 174 : 83;
      for (let t = mode === 'fixed' ? width-1 : width; t+1 < closes.length; t++) {
        rows.push({ ticker, t, date: dates[t], settle: dates[t+1],
          ...stateForecast(ticker, closes.slice(t+1-width, t+1), closes[t+1]) });
      }
    }
    await Bun.write(join(dir, 'states-' + mode + '.json'), JSON.stringify(rows));
  }
}
