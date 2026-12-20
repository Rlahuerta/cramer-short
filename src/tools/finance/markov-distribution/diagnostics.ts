import {
  NUM_STATES,
  REGIME_STATES,
  STATE_INDEX,
  resolveForecastLabMarkovParameterDefaults,
  type RegimeState,
  type TransitionMatrix,
} from './core.js';
import { mulberry32, normalCDF } from './confidence-intervals.js';
import { buildDefaultMatrix, estimateTransitionMatrix } from './transition.js';

/** Result of chi-squared goodness-of-fit test for the transition matrix. */
export interface GoodnessOfFitResult {
  /** Chi-squared statistic */
  chiSquared: number;
  /** Degrees of freedom */
  degreesOfFreedom: number;
  /** Tail probability under the first-order or supplied reference chain */
  pValue: number;
  /** Whether the model passes the test at α=0.05 */
  passes: boolean;
}
// ---------------------------------------------------------------------------
// Goodness-of-fit: Chi-squared test for Markov transition matrix
// ---------------------------------------------------------------------------

// Conditional independence of previous and next state given the current state.
// Refit all row and column margins on each simulated sequence, including sparse cells.
function orderStatistic(sequence: Uint8Array): { chiSquared: number; degreesOfFreedom: number } {
  const triples = new Uint32Array(27);
  const incoming = new Uint32Array(9);
  const outgoing = new Uint32Array(9);
  const totals = new Uint32Array(3);
  for (let t = 1; t < sequence.length - 1; t++) {
    const a = sequence[t - 1], b = sequence[t], c = sequence[t + 1];
    triples[9 * b + 3 * a + c]++;
    incoming[3 * b + a]++;
    outgoing[3 * b + c]++;
    totals[b]++;
  }
  let chiSquared = 0, degreesOfFreedom = 0;
  for (let b = 0; b < NUM_STATES; b++) {
    if (!totals[b]) continue;
    let rows = 0, cols = 0;
    for (let a = 0; a < NUM_STATES; a++) {
      if (incoming[3 * b + a]) rows++;
      if (outgoing[3 * b + a]) cols++;
      for (let c = 0; c < NUM_STATES; c++) {
        const expected = incoming[3 * b + a] * outgoing[3 * b + c] / totals[b];
        if (expected > 0) chiSquared += (triples[9 * b + 3 * a + c] - expected) ** 2 / expected;
      }
    }
    degreesOfFreedom += (rows - 1) * (cols - 1);
  }
  return { chiSquared, degreesOfFreedom };
}

/** Without an external reference, test for second-order dependence under a
 * fitted first-order chain. Only supply P for an independently specified null. */
export function transitionGoodnessOfFit(
  states: RegimeState[],
  P?: TransitionMatrix,
  alpha = 0.1,
): GoodnessOfFitResult | null {
  if (states.length < 50) return null;
  if (!P) {
    const seq = Uint8Array.from(states, state => STATE_INDEX[state]);
    const observed = orderStatistic(seq);
    if (!observed.degreesOfFreedom) return null;
    const fitted = estimateTransitionMatrix(states, alpha, 2, 1);
    const random = mulberry32(202612);
    let extreme = 0;
    const draws = 99;
    for (let k = 0; k < draws; k++) {
      for (let t = 1; t < seq.length; t++) {
        const row = fitted[seq[t - 1]];
        const u = random();
        seq[t] = u < row[0] ? 0 : u < row[0] + row[1] ? 1 : 2;
      }
      if (orderStatistic(seq).chiSquared >= observed.chiSquared) extreme++;
    }
    const pValue = (extreme + 1) / (draws + 1);
    return { ...observed, pValue, passes: pValue >= 0.05 };
  }

  // Build observed count matrix
  const observed: number[][] = Array.from({ length: NUM_STATES }, () =>
    Array(NUM_STATES).fill(0),
  );
  for (let i = 0; i < states.length - 1; i++) {
    observed[STATE_INDEX[states[i]]][STATE_INDEX[states[i + 1]]] += 1;
  }

  // Row totals for expected counts
  const rowTotals = observed.map(row => row.reduce((a, b) => a + b, 0));

  let chiSq = 0;
  let df = 0;

  // Per-row df = (contributing_cells_in_row − 1) for each active row.
  // Each row's transition probabilities are constrained to sum to 1, so a row
  // that contributes k cells to chi-sq has only (k − 1) degrees of freedom
  // (one cell is determined by the others). Total df is the sum across active rows.
  // Previous formulation (df_total = num_terms − activeRows × (NUM_STATES − 1))
  // over-corrects when some cells are skipped due to expected < 1, since it
  // subtracts (NUM_STATES − 1) parameters per row even when fewer cells contributed.
  for (let i = 0; i < NUM_STATES; i++) {
    if (rowTotals[i] < 5) continue; // skip rows with too few observations
    let rowCells = 0;
    for (let j = 0; j < NUM_STATES; j++) {
      const expected = rowTotals[i] * P[i][j];
      if (expected < 1) continue; // skip tiny expected counts (chi-sq unreliable)
      chiSq += (observed[i][j] - expected) ** 2 / expected;
      rowCells += 1;
    }
    if (rowCells >= 2) df += rowCells - 1; // row contributes (k − 1) df
  }
  df = Math.max(1, df);

  // Wilson–Hilferty normal approximation for chi-squared CDF
  const z = Math.cbrt(chiSq / df) - (1 - 2 / (9 * df));
  const zNorm = z / Math.sqrt(2 / (9 * df));
  const pValue = 1 - normalCDF(zNorm);

  return {
    chiSquared: chiSq,
    degreesOfFreedom: df,
    pValue,
    passes: pValue >= 0.05,
  };
}

// ---------------------------------------------------------------------------
// Tier 1a: countStateObservations + sparseStates
// ---------------------------------------------------------------------------

/**
 * Count how many times each regime state appears in the sequence.
 * Used to identify states with too few observations for reliable transition estimation.
 */
export function countStateObservations(states: RegimeState[]): Record<RegimeState, number> {
  const counts = Object.fromEntries(REGIME_STATES.map(s => [s, 0])) as Record<RegimeState, number>;
  for (const s of states) counts[s]++;
  return counts;
}

/**
 * Return states with fewer than `minObs` observations.
 * These states have outgoing transitions dominated by the Dirichlet prior,
 * not by empirical data. Callers should treat their transition rows with lower confidence.
 */
export function findSparseStates(
  observationCounts: Record<RegimeState, number>,
  minObs = 5,
): RegimeState[] {
  return REGIME_STATES.filter(s => observationCounts[s] < minObs);
}

// ---------------------------------------------------------------------------
// Tier 1b: detectStructuralBreak
// ---------------------------------------------------------------------------

/**
 * Detect a structural break in the transition matrix between the first and second
 * halves of the state sequence.
 *
 * A break needs both:
 *   - significance: the Anderson–Goodman chi-square test of homogeneity on the raw
 *     transition counts of the two halves rejects at BREAK_SIGNIFICANCE. Under no
 *     break it fires on ~5% of sequences (simulated, n = 200–500, iid and
 *     persistent chains). A state seen in only one half carries no evidence here.
 *   - size: D = Σᵢⱼ (P_first[i][j] − P_second[i][j])² of the decayed half fits
 *     exceeds divergenceThreshold. D alone fired on ~95% of no-break sequences
 *     (each decayed half has ~11 effective transitions per row; median D ≈ 0.16).
 *
 * When a break is detected the caller widens CI bounds by 50%.
 *
 * This addresses the non-stationarity limitation noted in Mettle et al. (2014)
 * and Welton & Ades (2005): time-homogeneous Markov assumption is violated when
 * the market regime changes mid-window.
 */
export interface StructuralBreakResult {
  detected: boolean;
  /** Sum of squared element-wise differences between first/second half matrices */
  divergence: number;
  firstHalfMatrix: TransitionMatrix;
  secondHalfMatrix: TransitionMatrix;
}

const BREAK_SIGNIFICANCE = 0.05;

// Anderson–Goodman: per from-state, a 2 × k table of next-state counts by half;
// Wilson–Hilferty p-value as in transitionGoodnessOfFit.
function transitionHomogeneityPValue(states: RegimeState[]): number {
  const mid = Math.floor(states.length / 2);
  const counts = [states.slice(0, mid), states.slice(mid)].map(half => {
    const c = Array.from({ length: NUM_STATES }, () => Array(NUM_STATES).fill(0));
    for (let t = 0; t < half.length - 1; t++) c[STATE_INDEX[half[t]]][STATE_INDEX[half[t + 1]]]++;
    return c;
  });
  let chiSq = 0;
  let df = 0;
  for (let i = 0; i < NUM_STATES; i++) {
    const rowTotals = counts.map(c => c[i].reduce((a, b) => a + b, 0));
    const total = rowTotals[0] + rowTotals[1];
    if (rowTotals[0] === 0 || rowTotals[1] === 0) continue;
    let cols = 0;
    for (let j = 0; j < NUM_STATES; j++) {
      const colTotal = counts[0][i][j] + counts[1][i][j];
      if (colTotal === 0) continue;
      cols++;
      for (let h = 0; h < 2; h++) {
        const expected = rowTotals[h] * colTotal / total;
        chiSq += (counts[h][i][j] - expected) ** 2 / expected;
      }
    }
    df += cols - 1;
  }
  if (df === 0) return 1;
  const z = (Math.cbrt(chiSq / df) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df));
  return 1 - normalCDF(z);
}

export function detectStructuralBreak(
  states: RegimeState[],
  divergenceThreshold = 0.05,
  alpha = 0.1,
  decayRate = resolveForecastLabMarkovParameterDefaults().transitionDecay,
  minLength = resolveForecastLabMarkovParameterDefaults().structuralBreakMinLength,
): StructuralBreakResult {
  // Each half must have enough observations for a meaningful chi-square-like
  // comparison. With NUM_STATES² = 9 transition cells and the rule of thumb of
  // ≥5 expected counts per cell, each half needs ≥45 transitions; rounded up to
  // 60 to keep margins comfortable. Below this, the divergence statistic is
  // dominated by Dirichlet smoothing rather than empirical signal — return
  // detected=false rather than risk a false alarm fallback.
  if (states.length < minLength) {
    const fallback = buildDefaultMatrix();
    return {
      detected: false,
      divergence: 0,
      firstHalfMatrix: fallback,
      secondHalfMatrix: fallback,
    };
  }
  const mid = Math.floor(states.length / 2);
  const firstHalf  = states.slice(0, mid);
  const secondHalf = states.slice(mid);

  const firstHalfMatrix  = estimateTransitionMatrix(firstHalf,  alpha, 10, decayRate);
  const secondHalfMatrix = estimateTransitionMatrix(secondHalf, alpha, 10, decayRate);

  let divergence = 0;
  for (let i = 0; i < NUM_STATES; i++) {
    for (let j = 0; j < NUM_STATES; j++) {
      divergence += (firstHalfMatrix[i][j] - secondHalfMatrix[i][j]) ** 2;
    }
  }

  return {
    detected: divergence > divergenceThreshold && transitionHomogeneityPValue(states) < BREAK_SIGNIFICANCE,
    divergence,
    firstHalfMatrix,
    secondHalfMatrix,
  };
}
// ---------------------------------------------------------------------------
// 7. R²_OS out-of-sample validation
// ---------------------------------------------------------------------------

/** With a supplied causal baseline, compare squared errors on the same held-out observations.
 * The two-argument form retains the ordinary sample R² convention for descriptive callers. */
export function computeR2OS(actual: number[], predicted: number[]): number;
export function computeR2OS(actual: number[], predicted: number[], baseline: number[]): number | null;
export function computeR2OS(actual: number[], predicted: number[], baseline?: number[]): number | null {
  if (actual.length < 2) return baseline ? null : 0;
  const mean = actual.reduce((sum, v) => sum + v, 0) / actual.length;
  let error = 0, reference = 0;
  for (let i = 0; i < actual.length; i++) {
    error += (actual[i] - predicted[i]) ** 2;
    reference += (actual[i] - (baseline ? baseline[i] : mean)) ** 2;
  }
  if (reference < 1e-14 || !Number.isFinite(error + reference)) return baseline ? null : 0;
  return 1 - error / reference;
}
