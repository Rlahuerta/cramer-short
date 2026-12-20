/**
 * Mirrors `research/models/hmm.py`.
 *
 * Gaussian Hidden Markov Model (HMM) for financial regime detection.
 *
 * Replaces threshold-based observable Markov chains with probabilistic
 * state inference. States are latent — the model learns emission distributions
 * (what returns look like in each state) and transition probabilities jointly
 * via the Baum-Welch (EM) algorithm.
 *
 * Advantages over observable Markov:
 * - No hard threshold artifacts (+1.01% "bull" vs +0.99% "sideways")
 * - Learns from data instead of fixed rules
 * - Provides probabilistic state beliefs, not hard assignments
 * - Naturally captures volatility clustering
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface HMMParams {
  /** Number of hidden states */
  nStates: number;
  /** Initial state probabilities π[i] = P(state_0 = i) */
  pi: number[];
  /** Transition matrix A[i][j] = P(state_t+1 = j | state_t = i) */
  A: number[][];
  /** Emission means μ[i] for each state (Gaussian) */
  means: number[];
  /** Emission standard deviations σ[i] for each state (Gaussian) */
  stds: number[];
  /** Optional Student-t predictive emissions used only when explicitly enabled */
  studentTEmissions?: StudentTEmission[];
}

export interface StudentTEmission {
  /** Predictive location parameter */
  location: number;
  /** Predictive Student-t scale parameter */
  scale: number;
  /** Predictive Student-t degrees of freedom */
  degreesOfFreedom: number;
  /** Effective weighted sample size for this state's posterior */
  effectiveSampleSize: number;
}

export interface StudentTPriorHyperparameters {
  priorKappa: number;
  priorAlpha: number;
  priorBeta: number;
}

export interface HMMFitResult {
  params: HMMParams;
  logLikelihood: number;
  iterations: number;
  converged: boolean;
}

export interface HMMStateSelectionResult {
  selected_states: number;
  bic_values: number[] | null;
  aic_values: number[] | null;
  hqc_values?: number[] | null;
  criterion_used: string;
  warning?: string;
}

export interface HMMPrediction {
  /** Most likely current state (Viterbi) */
  currentState: number;
  /** Posterior probability of each state at each time step: gamma[t][i] */
  stateProbabilities: number[][];
  /** Posterior probability of each state at the LAST time step */
  currentStateProbabilities: number[];
  /** n-step ahead state probability forecast */
  forecastProbabilities: number[];
  /** Expected return (weighted by state probabilities and emission means) */
  expectedReturn: number;
  /** Expected volatility (weighted by state probabilities and emission stds) */
  expectedVolatility: number;
  /** Mean over days 1..h of the daily expected return. The terminal-day `expectedReturn`
   *  alone drops the early days a persistent current state still covers. */
  pathExpectedReturn: number;
  /** Root-mean-square over days 1..h of the daily volatility (law of total variance per day). */
  pathExpectedVolatility: number;
}

// ---------------------------------------------------------------------------
// Gaussian PDF
// ---------------------------------------------------------------------------

function gaussianPdf(x: number, mean: number, std: number): number {
  if (std < 1e-10) return x === mean ? 1e10 : 1e-300;
  const z = (x - mean) / std;
  return Math.exp(-0.5 * z * z) / (std * Math.sqrt(2 * Math.PI));
}

function logGamma(x: number): number {
  const g = 7;
  const coef = [
    0.99999999999980993,
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  }
  let shifted = x - 1;
  let acc = coef[0];
  for (let i = 1; i < g + 2; i++) {
    acc += coef[i] / (shifted + i);
  }
  const t = shifted + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (shifted + 0.5) * Math.log(t) - t + Math.log(acc);
}

function studentTPdf(
  x: number,
  location: number,
  scale: number,
  degreesOfFreedom: number,
): number {
  if (!Number.isFinite(scale) || scale <= 1e-10) {
    return x === location ? 1e10 : 1e-300;
  }
  const nu = Math.max(degreesOfFreedom, 2.000001);
  const z = (x - location) / scale;
  const logNorm =
    logGamma((nu + 1) / 2)
    - logGamma(nu / 2)
    - 0.5 * Math.log(nu * Math.PI)
    - Math.log(scale);
  return Math.max(
    Math.exp(logNorm - ((nu + 1) / 2) * Math.log1p((z * z) / nu)),
    1e-300,
  );
}

function emissionPdf(params: HMMParams, stateIdx: number, observation: number): number {
  const studentT = params.studentTEmissions?.[stateIdx];
  if (studentT) {
    return studentTPdf(
      observation,
      studentT.location,
      studentT.scale,
      studentT.degreesOfFreedom,
    );
  }
  return gaussianPdf(observation, params.means[stateIdx], params.stds[stateIdx]);
}

function computePosteriorStateProbabilities(
  observations: number[],
  params: HMMParams,
): number[][] {
  const { alpha, scales } = forward(observations, params);
  const beta = backward(observations, params, scales);
  const T = observations.length;
  const gamma: number[][] = Array.from({ length: T }, () => Array(params.nStates).fill(0));
  for (let t = 0; t < T; t++) {
    let sum = 0;
    for (let i = 0; i < params.nStates; i++) {
      gamma[t][i] = alpha[t][i] * beta[t][i];
      sum += gamma[t][i];
    }
    if (sum < 1e-300) sum = 1e-300;
    for (let i = 0; i < params.nStates; i++) gamma[t][i] /= sum;
  }
  return gamma;
}

export function attachStudentTPredictiveEmissions(
  observations: number[],
  params: HMMParams,
): HMMParams {
  if (observations.length === 0) return params;

  const gamma = computePosteriorStateProbabilities(observations, params);
  const studentTEmissions: StudentTEmission[] = [];
  const predictiveMeans: number[] = [];
  const predictiveStds: number[] = [];

  for (let stateIdx = 0; stateIdx < params.nStates; stateIdx++) {
    let nEff = 0;
    let weightedSum = 0;
    for (let t = 0; t < observations.length; t++) {
      const w = gamma[t][stateIdx];
      nEff += w;
      weightedSum += w * observations[t];
    }

    const priorMean = params.means[stateIdx];
    const priorStd = Math.max(params.stds[stateIdx], 1e-6);
    const {
      priorKappa,
      priorAlpha,
      priorBeta,
    } = resolveStudentTPriorHyperparameters(observations, priorStd, nEff);

    let location = priorMean;
    let scale = priorStd * Math.sqrt((priorKappa) / (priorKappa + 1));
    let degreesOfFreedom = 2 * priorAlpha;

    if (nEff > 0) {
      const weightedMean = weightedSum / nEff;
      let weightedSs = 0;
      for (let t = 0; t < observations.length; t++) {
        weightedSs += gamma[t][stateIdx] * (observations[t] - weightedMean) ** 2;
      }

      const kappaN = priorKappa + nEff;
      const alphaN = priorAlpha + nEff / 2;
      const correction = (priorKappa * nEff / kappaN) * (weightedMean - priorMean) ** 2;
      const betaN = priorBeta + 0.5 * weightedSs + 0.5 * correction;

      location = (priorKappa * priorMean + weightedSum) / kappaN;
      scale = Math.sqrt(Math.max(betaN * (kappaN + 1) / (alphaN * kappaN), 1e-12));
      degreesOfFreedom = 2 * alphaN;
    }

    const predictiveStd = degreesOfFreedom > 2
      ? scale * Math.sqrt(degreesOfFreedom / (degreesOfFreedom - 2))
      : priorStd;

    studentTEmissions.push({
      location,
      scale,
      degreesOfFreedom,
      effectiveSampleSize: nEff,
    });
    predictiveMeans.push(location);
    predictiveStds.push(Math.max(predictiveStd, 1e-6));
  }

  return {
    ...params,
    means: predictiveMeans,
    stds: predictiveStds,
    studentTEmissions,
  };
}

export function resolveStudentTPriorHyperparameters(
  observations: number[],
  priorStd: number,
  effectiveSampleSize: number,
): StudentTPriorHyperparameters {
  const clippedStd = Math.max(priorStd, 1e-6);
  const sampleMean = observations.reduce((sum, value) => sum + value, 0) / observations.length;
  const sampleVariance = observations.reduce(
    (sum, value) => sum + (value - sampleMean) ** 2,
    0,
  ) / Math.max(observations.length, 1);
  let excessKurtosis = 0;
  if (observations.length >= 4 && sampleVariance > 1e-12) {
    const fourthMoment = observations.reduce(
      (sum, value) => sum + (value - sampleMean) ** 4,
      0,
    ) / observations.length;
    excessKurtosis = Math.max(0, (fourthMoment / (sampleVariance ** 2)) - 3);
  }

  const sparsePriorBoost = effectiveSampleSize < 5
    ? ((5 - effectiveSampleSize) / 5) * 0.24
    : 0;
  const priorKappa = 0.01 + sparsePriorBoost;
  const priorAlpha = Math.max(2.0, Math.min(4.0, 2 + (4 / (1 + excessKurtosis))));
  const priorBeta = Math.max(
    (clippedStd ** 2) * priorAlpha * priorKappa / (priorKappa + 1),
    1e-8,
  );

  return {
    priorKappa,
    priorAlpha,
    priorBeta,
  };
}

// ---------------------------------------------------------------------------
// Initialize HMM parameters using K-means-style heuristic
// ---------------------------------------------------------------------------

export function initializeHMM(observations: number[], nStates: number): HMMParams {
  const sorted = [...observations].sort((a, b) => a - b);
  const n = sorted.length;

  // Initialize means by quantile splitting
  const means: number[] = [];
  for (let i = 0; i < nStates; i++) {
    const idx = Math.floor((i + 0.5) * n / nStates);
    means.push(sorted[Math.min(idx, n - 1)]);
  }
  // Sort means so state 0 = bearish (lowest returns), state N-1 = bullish
  means.sort((a, b) => a - b);

  // Initialize stds as the std of each quantile segment
  const stds: number[] = [];
  for (let i = 0; i < nStates; i++) {
    const lo = Math.floor(i * n / nStates);
    const hi = Math.floor((i + 1) * n / nStates);
    const segment = sorted.slice(lo, hi);
    const segMean = segment.reduce((s, v) => s + v, 0) / segment.length;
    const segVar = segment.reduce((s, v) => s + (v - segMean) ** 2, 0) / segment.length;
    stds.push(Math.max(Math.sqrt(segVar), 1e-6));
  }

  // Uniform initial probabilities
  const pi = Array(nStates).fill(1 / nStates);

  // Slightly diagonal-dominant transition matrix (regime persistence)
  const A: number[][] = Array.from({ length: nStates }, (_, i) =>
    Array.from({ length: nStates }, (_, j) =>
      i === j ? 0.7 : 0.3 / (nStates - 1),
    ),
  );

  return { nStates, pi, A, means, stds };
}

// ---------------------------------------------------------------------------
// Forward algorithm: compute α[t][i] = P(obs_1..t, state_t = i)
// Uses log-scaling for numerical stability.
// ---------------------------------------------------------------------------

export function forward(obs: number[], params: HMMParams): {
  alpha: number[][];
  scales: number[];
  logLikelihood: number;
} {
  const alpha = obs.map(() => Array<number>(params.nStates));
  const scales = Array<number>(obs.length);
  const logLikelihood = forwardPass(emissionTable(obs, params), params, alpha, scales);
  return { alpha, scales, logLikelihood };
}

function emissionTable(obs: number[], params: HMMParams): number[][] {
  return obs.map(x => params.means.map((_, i) => emissionPdf(params, i, x)));
}

function forwardPass(emissions: number[][], params: HMMParams, alpha: number[][], scales: number[]): number {
  const { nStates, pi, A } = params;
  const T = emissions.length;

  // t = 0
  for (let i = 0; i < nStates; i++) {
    alpha[0][i] = pi[i] * emissions[0][i];
  }
  scales[0] = alpha[0].reduce((s, v) => s + v, 0);
  if (scales[0] < 1e-300) scales[0] = 1e-300;
  for (let i = 0; i < nStates; i++) alpha[0][i] /= scales[0];

  // t = 1..T-1
  for (let t = 1; t < T; t++) {
    for (let j = 0; j < nStates; j++) {
      let sum = 0;
      for (let i = 0; i < nStates; i++) {
        sum += alpha[t - 1][i] * A[i][j];
      }
      alpha[t][j] = sum * emissions[t][j];
    }
    scales[t] = alpha[t].reduce((s, v) => s + v, 0);
    if (scales[t] < 1e-300) scales[t] = 1e-300;
    for (let j = 0; j < nStates; j++) alpha[t][j] /= scales[t];
  }

  return scales.reduce((s, c) => s + Math.log(c), 0);
}

// ---------------------------------------------------------------------------
// Backward algorithm: compute β[t][i] = P(obs_t+1..T | state_t = i)
// ---------------------------------------------------------------------------

export function backward(obs: number[], params: HMMParams, scales: number[]): number[][] {
  const beta = obs.map(() => Array<number>(params.nStates));
  backwardPass(emissionTable(obs, params), params, scales, beta);
  return beta;
}

function backwardPass(emissions: number[][], params: HMMParams, scales: number[], beta: number[][]): void {
  const { nStates, A } = params;
  const T = emissions.length;

  // t = T-1
  for (let i = 0; i < nStates; i++) beta[T - 1][i] = 1;

  // t = T-2..0
  for (let t = T - 2; t >= 0; t--) {
    for (let i = 0; i < nStates; i++) {
      let sum = 0;
      for (let j = 0; j < nStates; j++) {
        sum += A[i][j] * emissions[t + 1][j] * beta[t + 1][j];
      }
      beta[t][i] = sum / scales[t + 1];
    }
  }
}

// ---------------------------------------------------------------------------
// Baum-Welch (EM) algorithm: fit HMM parameters to observations
// ---------------------------------------------------------------------------

export function baumWelch(
  observations: number[],
  nStates = 3,
  maxIterations = 100,
  tolerance = 1e-4,
  minStd = 1e-4,
): HMMFitResult {
  const T = observations.length;
  if (T < 10) {
    // Not enough data — return default params
    const params = initializeHMM(observations, nStates);
    return { params, logLikelihood: -Infinity, iterations: 0, converged: false };
  }

  let params = initializeHMM(observations, nStates);
  // Seed with -Infinity so the first convergence check cannot pass before the
  // first M-step: convergence must compare two fitted log-likelihoods.
  let prevLL = -Infinity;
  let iterations = 0;
  let converged = false;

  // Reuse the workspace across EM iterations. The same emission densities
  // are used by both passes and by the expected transition counts.
  const table = () => observations.map(() => Array<number>(nStates).fill(0));
  const alpha = table(), beta = table(), gamma = table(), emissions = table();
  const scales = Array<number>(T).fill(0);
  const xi = Array.from({ length: nStates }, () => Array<number>(nStates).fill(0));
  let logLikelihood = -Infinity;
  for (let iter = 0; iter < maxIterations; iter++) {
    iterations = iter + 1;
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < nStates; i++) emissions[t][i] = emissionPdf(params, i, observations[t]);
    }
    logLikelihood = forwardPass(emissions, params, alpha, scales);

    // Convergence check
    if (Math.abs(logLikelihood - prevLL) < tolerance) {
      converged = true;
      break;
    }
    prevLL = logLikelihood;

    // Compute gamma[t][i] = P(state_t = i | obs)
    backwardPass(emissions, params, scales, beta);
    for (let t = 0; t < T; t++) {
      let sum = 0;
      for (let i = 0; i < nStates; i++) {
        gamma[t][i] = alpha[t][i] * beta[t][i];
        sum += gamma[t][i];
      }
      if (sum < 1e-300) sum = 1e-300;
      for (let i = 0; i < nStates; i++) gamma[t][i] /= sum;
    }

    // Accumulate normalized transition counts without storing a T × K × K tensor.
    const newA = Array.from({ length: nStates }, () => Array<number>(nStates).fill(0));
    for (let t = 0; t < T - 1; t++) {
      let sum = 0;
      for (let i = 0; i < nStates; i++) {
        for (let j = 0; j < nStates; j++) {
          xi[i][j] =
            alpha[t][i] *
            params.A[i][j] *
            emissions[t + 1][j] *
            beta[t + 1][j];
          sum += xi[i][j];
        }
      }
      if (sum < 1e-300) sum = 1e-300;
      for (let i = 0; i < nStates; i++) {
        for (let j = 0; j < nStates; j++) {
          newA[i][j] += xi[i][j] / sum;
        }
      }
    }

    // M-step: update parameters
    const newPi = gamma[0].slice();
    const newMeans: number[] = Array(nStates).fill(0);
    const newStds: number[] = Array(nStates).fill(0);

    for (let i = 0; i < nStates; i++) {
      // Transition matrix
      let gammaSum = 0;
      for (let t = 0; t < T - 1; t++) gammaSum += gamma[t][i];
      if (gammaSum < 1e-300) gammaSum = 1e-300;

      for (let j = 0; j < nStates; j++) {
        newA[i][j] /= gammaSum;
      }

      // Emission parameters
      let totalGamma = 0;
      for (let t = 0; t < T; t++) totalGamma += gamma[t][i];
      if (totalGamma < 1e-300) totalGamma = 1e-300;

      // Mean
      let weightedSum = 0;
      for (let t = 0; t < T; t++) weightedSum += gamma[t][i] * observations[t];
      newMeans[i] = weightedSum / totalGamma;

      // Std
      let weightedVarSum = 0;
      for (let t = 0; t < T; t++) {
        weightedVarSum += gamma[t][i] * (observations[t] - newMeans[i]) ** 2;
      }
      newStds[i] = Math.max(Math.sqrt(weightedVarSum / totalGamma), minStd);
    }

    // Ensure means are sorted (state 0 = bearish, state N-1 = bullish)
    const stateOrder = newMeans.map((m, i) => ({ m, i })).sort((a, b) => a.m - b.m);
    const sortedMeans = stateOrder.map(s => s.m);
    const sortedStds = stateOrder.map(s => newStds[s.i]);
    const sortedPi = stateOrder.map(s => newPi[s.i]);
    const sortedA: number[][] = Array.from({ length: nStates }, (_, i) =>
      Array.from({ length: nStates }, (_, j) => newA[stateOrder[i].i][stateOrder[j].i]),
    );

    params = {
      nStates,
      pi: sortedPi,
      A: sortedA,
      means: sortedMeans,
      stds: sortedStds,
    };
  }

  if (!converged) logLikelihood = forward(observations, params).logLikelihood;
  return { params, logLikelihood, iterations, converged };
}

export function selectNumStates(
  returns: number[],
  maxStates = 5,
  criterion: 'bic' | 'aic' | 'hqc' | string = 'bic',
  minObservationsPerState = 50,
): HMMStateSelectionResult {
  const n = returns.length;
  if (n < minObservationsPerState * 2) {
    const fallback = Math.max(2, Math.min(3, maxStates));
    return {
      selected_states: fallback,
      bic_values: null,
      aic_values: null,
      criterion_used: criterion,
      warning: `Only ${n} observations, need >= ${minObservationsPerState * 2}`,
    };
  }

  const bicValues: number[] = [];
  const aicValues: number[] = [];
  const hqcValues: number[] = [];
  const validKs: number[] = [];

  for (let k = 2; k <= maxStates; k++) {
    const nParams = k * k + 2 * k - 1;

    try {
      const result = baumWelch(returns, k, 100, 1e-4);
      if (!result.converged) continue;

      const logLik = result.logLikelihood;
      const bic = -2 * logLik + nParams * Math.log(n);
      const aic = -2 * logLik + 2 * nParams;
      const hqc = -2 * logLik + 2 * nParams * Math.log(Math.log(Math.max(n, 3)));

      bicValues.push(bic);
      aicValues.push(aic);
      hqcValues.push(hqc);
      validKs.push(k);
    } catch {
      continue;
    }
  }

  if (validKs.length === 0) {
    const fallback = Math.max(2, Math.min(3, maxStates));
    return {
      selected_states: fallback,
      bic_values: null,
      aic_values: null,
      hqc_values: null,
      criterion_used: criterion,
      warning: 'No models converged',
    };
  }

  const values = criterion === 'aic'
    ? aicValues
    : criterion === 'hqc'
      ? hqcValues
      : bicValues;
  let bestIdx = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] < values[bestIdx]) bestIdx = i;
  }

  return {
    selected_states: validKs[bestIdx],
    bic_values: bicValues,
    aic_values: aicValues,
    hqc_values: hqcValues,
    criterion_used: criterion,
  };
}

// ---------------------------------------------------------------------------
// Viterbi decoding: find most likely state sequence
// ---------------------------------------------------------------------------

export function viterbi(obs: number[], params: HMMParams): number[] {
  const { nStates, pi, A } = params;
  const T = obs.length;

  // Use log probabilities for numerical stability
  const delta: number[][] = Array.from({ length: T }, () => Array(nStates).fill(-Infinity));
  const psi: number[][] = Array.from({ length: T }, () => Array(nStates).fill(0));

  // t = 0
  for (let i = 0; i < nStates; i++) {
    delta[0][i] = Math.log(Math.max(pi[i], 1e-300)) + Math.log(Math.max(emissionPdf(params, i, obs[0]), 1e-300));
  }

  // t = 1..T-1
  for (let t = 1; t < T; t++) {
    for (let j = 0; j < nStates; j++) {
      let bestVal = -Infinity;
      let bestIdx = 0;
      for (let i = 0; i < nStates; i++) {
        const val = delta[t - 1][i] + Math.log(Math.max(A[i][j], 1e-300));
        if (val > bestVal) {
          bestVal = val;
          bestIdx = i;
        }
      }
      delta[t][j] = bestVal + Math.log(Math.max(emissionPdf(params, j, obs[t]), 1e-300));
      psi[t][j] = bestIdx;
    }
  }

  // Backtrace
  const path: number[] = Array(T).fill(0);
  let bestFinal = -Infinity;
  for (let i = 0; i < nStates; i++) {
    if (delta[T - 1][i] > bestFinal) {
      bestFinal = delta[T - 1][i];
      path[T - 1] = i;
    }
  }
  for (let t = T - 2; t >= 0; t--) {
    path[t] = psi[t + 1][path[t + 1]];
  }

  return path;
}

// ---------------------------------------------------------------------------
// Predict: compute posterior state probabilities and n-step forecast
// ---------------------------------------------------------------------------

export function predict(
  observations: number[],
  params: HMMParams,
  forecastHorizon: number,
): HMMPrediction {
  const { nStates, A, means, stds } = params;

  // Forward pass to get current state posteriors
  const T = observations.length;
  const gamma = computePosteriorStateProbabilities(observations, params);

  const currentStateProbabilities = gamma[T - 1];

  // Most likely state via Viterbi
  const path = viterbi(observations, params);
  const currentState = path[T - 1];

  // n-step forecast: multiply current state distribution by A^n
  const An = matPow(A, forecastHorizon);
  const forecastProbabilities: number[] = Array(nStates).fill(0);
  for (let j = 0; j < nStates; j++) {
    for (let i = 0; i < nStates; i++) {
      forecastProbabilities[j] += currentStateProbabilities[i] * An[i][j];
    }
  }

  // Expected return and volatility (forecast-weighted)
  const expectedReturn = forecastProbabilities.reduce(
    (s, p, i) => s + p * means[i], 0,
  );
  const expectedVolatility = Math.sqrt(
    forecastProbabilities.reduce(
      (s, p, i) => s + p * (stds[i] ** 2 + means[i] ** 2), 0,
    ) - expectedReturn ** 2,
  );

  // Path average: push the posterior one day at a time. Multiplying the terminal-day
  // value by the horizon treats day 1 like day h, which a persistent regime makes wrong.
  let dayProbabilities = currentStateProbabilities;
  let sumReturn = 0;
  let sumVariance = 0;
  for (let d = 1; d <= forecastHorizon; d++) {
    dayProbabilities = Array.from({ length: nStates }, (_, j) =>
      dayProbabilities.reduce((s, p, i) => s + p * A[i][j], 0),
    );
    const dayReturn = dayProbabilities.reduce((s, p, i) => s + p * means[i], 0);
    const dayVariance = dayProbabilities.reduce((s, p, i) => s + p * (stds[i] ** 2 + means[i] ** 2), 0)
      - dayReturn ** 2;
    sumReturn += dayReturn;
    sumVariance += Math.max(0, dayVariance);
  }
  const days = Math.max(1, forecastHorizon);

  return {
    currentState,
    stateProbabilities: gamma,
    currentStateProbabilities,
    forecastProbabilities,
    expectedReturn,
    expectedVolatility,
    pathExpectedReturn: sumReturn / days,
    pathExpectedVolatility: Math.sqrt(sumVariance / days),
  };
}

// ---------------------------------------------------------------------------
// Matrix power (reused for n-step transition forecast)
// ---------------------------------------------------------------------------

export function matPow(M: number[][], n: number): number[][] {
  const size = M.length;
  let result: number[][] = Array.from({ length: size }, (_, i) =>
    Array.from({ length: size }, (_, j) => (i === j ? 1 : 0)),
  );
  let base = M.map(row => [...row]);

  let power = n;
  while (power > 0) {
    if (power % 2 === 1) {
      result = matMul(result, base);
    }
    base = matMul(base, base);
    power = Math.floor(power / 2);
  }
  return result;
}

function matMul(A: number[][], B: number[][]): number[][] {
  const n = A.length;
  const m = B[0].length;
  const k = B.length;
  const result: number[][] = Array.from({ length: n }, () => Array(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      for (let l = 0; l < k; l++) {
        result[i][j] += A[i][l] * B[l][j];
      }
    }
  }
  return result;
}
