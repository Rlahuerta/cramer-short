import { describe, it, expect } from 'bun:test';
import { NUM_STATES, STATE_INDEX, type RegimeState } from './core.js';
import { classifyRegimeState } from './regime.js';
import {
  adjustTransitionMatrix,
  buildDefaultMatrix,
  estimateConditionalTransitionMatrices,
  estimateForecastTransitionMatrix,
  estimateTransitionMatrix,
  FORECAST_TRANSITION_PRIOR_STRENGTH,
  isIrreducible,
  matMul,
  matPow,
  normalizeRows,
  secondLargestEigenvalue,
  stationaryDistribution,
} from './transition.js';

function rowSums(m: number[][]): number[] {
  return m.map(row => row.reduce((s, v) => s + v, 0));
}

function allClose(a: number, b: number, tol = 1e-9): boolean {
  return Math.abs(a - b) < tol;
}

/** Build a simple deterministic state sequence: n days of given repeating pattern. */
function repeatStates(pattern: ReturnType<typeof classifyRegimeState>[], n: number) {
  return Array.from({ length: n }, (_, i) => pattern[i % pattern.length]);
}

describe('buildDefaultMatrix', () => {
  it('all rows sum to exactly 1.0 (Fix 1: was 1.2 for 4-state 0.6+3×0.2)', () => {
    const m = buildDefaultMatrix();
    for (const sum of rowSums(m)) {
      expect(allClose(sum, 1.0)).toBe(true);
    }
  });

  it('diagonal entries are 0.6', () => {
    const m = buildDefaultMatrix();
    for (let i = 0; i < NUM_STATES; i++) {
      expect(allClose(m[i][i], 0.6)).toBe(true);
    }
  });

  it('off-diagonal entries are 0.4/(NUM_STATES-1)', () => {
    const m = buildDefaultMatrix();
    const expected = 0.4 / (NUM_STATES - 1);
    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        if (i !== j) expect(allClose(m[i][j], expected)).toBe(true);
      }
    }
  });

  it('has correct dimensions (3×3)', () => {
    const m = buildDefaultMatrix();
    expect(m.length).toBe(NUM_STATES);
    for (const row of m) expect(row.length).toBe(NUM_STATES);
  });
});
describe('estimateTransitionMatrix', () => {
  it('returns default matrix for sequences shorter than minObservations', () => {
    const m = estimateTransitionMatrix(repeatStates(['bull', 'bear'], 10), 0.1, 30);
    const def = buildDefaultMatrix();
    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(allClose(m[i][j], def[i][j])).toBe(true);
      }
    }
  });

  it('all rows sum to 1.0 for sufficient data', () => {
    const states = repeatStates(['bull', 'sideways', 'bear'], 60);
    const m = estimateTransitionMatrix(states);
    for (const sum of rowSums(m)) {
      expect(allClose(sum, 1.0, 1e-10)).toBe(true);
    }
  });

  it('Dirichlet smoothing (Fix 6): no zero transitions even for unseen pairs', () => {
    // Only bull→bear transitions, all other pairs never observed
    const states = repeatStates(['bull', 'bear'], 60);
    const m = estimateTransitionMatrix(states, 0.1);
    // Every cell must be > 0 (Dirichlet prior prevents zeros)
    for (const row of m) {
      for (const v of row) {
        expect(v).toBeGreaterThan(0);
      }
    }
  });

  it('self-persistence: a pure bull sequence has high bull→bull probability', () => {
    const states = repeatStates(['bull'], 60);
    const m = estimateTransitionMatrix(states, 0.1);
    const bullIdx = STATE_INDEX['bull'];
    // bull→bull should be > 0.8 (59 bull→bull transitions out of 59 total + 5×4 prior cells)
    expect(m[bullIdx][bullIdx]).toBeGreaterThan(0.8);
  });

  it('stickiness shrinkage opt-in shrinks sticky rows toward the default matrix', () => {
    const states = repeatStates(['bull'], 60);
    const m = estimateTransitionMatrix(states, 0.1, 0, 1.0, true);
    const def = buildDefaultMatrix();
    const bullIdx = STATE_INDEX['bull'];
    const rawBullCount = states.length - 1;
    const unsmoothedBullDiag = (rawBullCount + 0.1) / (rawBullCount + NUM_STATES * 0.1);
    const stickiness = ((unsmoothedBullDiag - 0.8) / (1.0 - 0.8)) ** 2;
    const priorStrength = 10.0 * (1.0 + 9.0 * stickiness);
    const lambda = rawBullCount / (rawBullCount + priorStrength);
    const expectedBullDiag = lambda * unsmoothedBullDiag + (1.0 - lambda) * def[bullIdx][bullIdx];

    expect(m[bullIdx][bullIdx]).toBeCloseTo(expectedBullDiag, 12);
    expect(m[bullIdx][bullIdx]).toBeLessThan(unsmoothedBullDiag);
    expect(m[STATE_INDEX['bear']][STATE_INDEX['bear']]).toBeCloseTo(
      def[STATE_INDEX['bear']][STATE_INDEX['bear']],
      12,
    );
  });

  it('stickiness shrinkage uses base prior strength below the diagonal threshold', () => {
    const states = repeatStates(['bull', 'bear'], 60);
    const m = estimateTransitionMatrix(states, 0.1, 0, 1.0, true);
    const def = buildDefaultMatrix();
    const bullIdx = STATE_INDEX['bull'];
    const bearIdx = STATE_INDEX['bear'];
    const rawBullCount = 30;
    const unsmoothedBullToBear = (rawBullCount + 0.1) / (rawBullCount + NUM_STATES * 0.1);
    const lambda = rawBullCount / (rawBullCount + 10.0);
    const expectedBullToBear = lambda * unsmoothedBullToBear
      + (1.0 - lambda) * def[bullIdx][bearIdx];

    expect(m[bullIdx][bearIdx]).toBeCloseTo(expectedBullToBear, 12);
  });
});
describe('estimateForecastTransitionMatrix', () => {
  it('is the posterior mean of undecayed counts under a symmetric Dirichlet prior', () => {
    // 40 states cycling bull -> bull -> bear -> sideways: 39 transitions.
    const states = repeatStates(['bull', 'bull', 'bear', 'sideways'], 40);
    const counts = Array.from({ length: NUM_STATES }, () => Array(NUM_STATES).fill(0));
    for (let i = 0; i + 1 < states.length; i++) counts[STATE_INDEX[states[i]]][STATE_INDEX[states[i + 1]]] += 1;
    const k = FORECAST_TRANSITION_PRIOR_STRENGTH;

    const m = estimateForecastTransitionMatrix(states);

    for (let i = 0; i < NUM_STATES; i++) {
      const n = counts[i].reduce((s, v) => s + v, 0);
      for (let j = 0; j < NUM_STATES; j++) {
        expect(m[i][j]).toBeCloseTo((counts[i][j] + k / NUM_STATES) / (n + k), 12);
      }
    }
  });

  it('is the default matrix below the minimum sample', () => {
    expect(estimateForecastTransitionMatrix(repeatStates(['bull', 'bear'], 20))).toEqual(buildDefaultMatrix());
  });
});

describe('estimateConditionalTransitionMatrices', () => {
  it('conditional matrices raise on length mismatch', () => {
    expect(() => estimateConditionalTransitionMatrices(['bull', 'bear'], ['low_volume'], 0.1, 1.0))
      .toThrow(/Length mismatch/);
  });

  it('conditional matrices use pooled matrix for sparse environments', () => {
    const states = repeatStates(['bull', 'bear'], 40);
    const environments = ['thin', ...Array(states.length - 1).fill('pooled')];

    const matrices = estimateConditionalTransitionMatrices(states, environments, 0.1, 1.0);
    const pooled = estimateTransitionMatrix(states, 0.1, undefined, 1.0);

    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(matrices.thin[i][j]).toBeCloseTo(pooled[i][j], 12);
      }
    }
  });

  it('conditional matrices are distinct for environments with enough data', () => {
    const states = [...repeatStates(['bull'], 20), ...repeatStates(['bear'], 20)];
    const environments = [...Array(20).fill('low_uncertainty'), ...Array(20).fill('high_uncertainty')];

    const matrices = estimateConditionalTransitionMatrices(states, environments, 0.1, 1.0);

    expect(Object.keys(matrices).sort()).toEqual(['high_uncertainty', 'low_uncertainty']);
    expect(matrices.low_uncertainty[STATE_INDEX['bull']][STATE_INDEX['bull']]).toBeGreaterThan(0.8);
    expect(matrices.high_uncertainty[STATE_INDEX['bear']][STATE_INDEX['bear']]).toBeGreaterThan(0.8);
    expect(matrices.low_uncertainty[STATE_INDEX['bull']][STATE_INDEX['bull']])
      .not.toBeCloseTo(matrices.high_uncertainty[STATE_INDEX['bull']][STATE_INDEX['bull']], 12);
  });

  /** Alternating transitions: env A owns the even (bull→bear) pairs, env B the odd (bear→bull) ones. */
  function interleavedPairs(pairsPerEnv: number): { states: RegimeState[]; environments: string[] } {
    const states: RegimeState[] = Array.from(
      { length: 2 * pairsPerEnv + 1 },
      (_, i) => (i % 2 === 0 ? 'bull' : 'bear'),
    );
    const environments = Array.from(
      { length: 2 * pairsPerEnv + 1 },
      (_, i) => (i % 2 === 0 ? 'A' : 'B'),
    );
    return { states, environments };
  }

  it('counts only each environment\'s own pairs — no spurious pair-boundary transitions', () => {
    // Flattening each environment's pairs into a state sequence (the previous
    // implementation) manufactured bear→bull edges inside A and bull→bear
    // edges inside B across pair boundaries.
    const pairsPerEnv = 16; // 2 entries per pair keeps this above transitionMinObservations (30)
    const { states, environments } = interleavedPairs(pairsPerEnv);

    const matrices = estimateConditionalTransitionMatrices(states, environments, 0.1, 1.0);

    const bull = STATE_INDEX['bull'];
    const bear = STATE_INDEX['bear'];
    const prior = 1 / NUM_STATES;
    const observed = (pairsPerEnv + 0.1) / (pairsPerEnv + 0.3);

    // Environment A saw only bull→bear transitions.
    expect(matrices.A[bull][bear]).toBeCloseTo(observed, 12);
    expect(matrices.A[bull][bull]).toBeCloseTo(0.1 / (pairsPerEnv + 0.3), 12);
    // No bear→bull / bear→bear evidence in A (spurious under pair flattening).
    expect(matrices.A[bear][bull]).toBeCloseTo(prior, 12);
    expect(matrices.A[bear][bear]).toBeCloseTo(prior, 12);

    // Environment B saw only bear→bull transitions.
    expect(matrices.B[bear][bull]).toBeCloseTo(observed, 12);
    expect(matrices.B[bull][bear]).toBeCloseTo(prior, 12);
    expect(matrices.B[bull][bull]).toBeCloseTo(prior, 12);
  });

  it('weights each counted pair by recency (per-pair decay, same scheme as estimateTransitionMatrix)', () => {
    const pairsPerEnv = 16;
    const { states, environments } = interleavedPairs(pairsPerEnv);

    const decayRate = 0.5;
    const matrices = estimateConditionalTransitionMatrices(states, environments, 0.1, decayRate);

    // Most recent pair weight 1, each step back multiplies by decayRate.
    const weighted = Array.from(
      { length: pairsPerEnv },
      (_, k) => Math.pow(decayRate, pairsPerEnv - 1 - k),
    ).reduce((sum, w) => sum + w, 0);

    const bull = STATE_INDEX['bull'];
    const bear = STATE_INDEX['bear'];
    const observed = (0.1 + weighted) / (0.1 + weighted + 0.2);

    expect(matrices.A[bull][bear]).toBeCloseTo(observed, 12);
    expect(matrices.B[bear][bull]).toBeCloseTo(observed, 12);
    // Unobserved cells stay at the Dirichlet prior.
    expect(matrices.A[bear][bull]).toBeCloseTo(1 / NUM_STATES, 12);
  });
});
describe('adjustTransitionMatrix', () => {
  const baseMatrix = buildDefaultMatrix();
  const bullIdx = STATE_INDEX['bull'];
  const bearIdx = STATE_INDEX['bear'];

  it('bullish sentiment increases bull→bull probability (Fix 2 direction)', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.8, bearish: 0.2 });
    expect(adjusted[bullIdx][bullIdx]).toBeGreaterThan(baseMatrix[bullIdx][bullIdx]);
  });

  it('bullish sentiment decreases bull→bear probability', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.8, bearish: 0.2 });
    expect(adjusted[bullIdx][bearIdx]).toBeLessThan(baseMatrix[bullIdx][bearIdx]);
  });

  it('Fix 2: bullish sentiment DECREASES bear→bear (not increases, sign-flip corrected)', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.8, bearish: 0.2 });
    // Bullish means less bear persistence — the original spec had this backwards
    expect(adjusted[bearIdx][bearIdx]).toBeLessThan(baseMatrix[bearIdx][bearIdx]);
  });

  it('bullish sentiment increases bear→bull probability', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.8, bearish: 0.2 });
    expect(adjusted[bearIdx][bullIdx]).toBeGreaterThan(baseMatrix[bearIdx][bullIdx]);
  });

  it('bearish sentiment has opposite effects to bullish', () => {
    const bullish  = adjustTransitionMatrix(baseMatrix, { bullish: 0.8, bearish: 0.2 });
    const bearish  = adjustTransitionMatrix(baseMatrix, { bullish: 0.2, bearish: 0.8 });
    expect(bullish[bullIdx][bullIdx]).toBeGreaterThan(bearish[bullIdx][bullIdx]);
    expect(bullish[bearIdx][bearIdx]).toBeLessThan(bearish[bearIdx][bearIdx]);
  });

  it('all rows still sum to 1 after adjustment', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.9, bearish: 0.1 });
    for (const sum of rowSums(adjusted)) {
      expect(allClose(sum, 1.0, 1e-10)).toBe(true);
    }
  });

  it('Fix 9: alpha=0.07 applied by default (moderate adjustment)', () => {
    const highSentiment = adjustTransitionMatrix(baseMatrix, { bullish: 1.0, bearish: 0.0 });
    const shift = highSentiment[bullIdx][bullIdx] - baseMatrix[bullIdx][bullIdx];
    // With alpha=0.07 and max shift=1, adjustment ≈ base × 0.07
    expect(Math.abs(shift)).toBeLessThan(0.15); // must be < old alpha 0.15
  });

  it('neutral sentiment (0.5/0.5) leaves matrix unchanged', () => {
    const adjusted = adjustTransitionMatrix(baseMatrix, { bullish: 0.5, bearish: 0.5 });
    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(allClose(adjusted[i][j], baseMatrix[i][j], 1e-10)).toBe(true);
      }
    }
  });
});
describe('secondLargestEigenvalue', () => {
  it('returns value in [0, 1]', () => {
    const rho = secondLargestEigenvalue(buildDefaultMatrix());
    expect(rho).toBeGreaterThanOrEqual(0);
    expect(rho).toBeLessThanOrEqual(1);
  });

  it('identity matrix has second eigenvalue 1 (no mixing)', () => {
    const identity: number[][] = Array.from({ length: NUM_STATES }, (_, i) =>
      Array.from({ length: NUM_STATES }, (_, j) => (i === j ? 1 : 0)),
    );
    const rho = secondLargestEigenvalue(identity);
    // All |λ| = 1; np.linalg.eigvals' second-largest magnitude is 1. The old
    // deflated power iteration returned 0 here, which the previous expectation
    // encoded as "correct behavior for a pathological matrix".
    expect(rho).toBeCloseTo(1, 12);
  });

  it('uniform row matrix has second eigenvalue 0 (instant mixing)', () => {
    const uniform: number[][] = Array.from({ length: NUM_STATES }, () =>
      Array(NUM_STATES).fill(1 / NUM_STATES),
    );
    const rho = secondLargestEigenvalue(uniform);
    expect(rho).toBeCloseTo(0, 12);
  });

  it('default doubly-stochastic matrix has second eigenvalue 0.4 (regression)', () => {
    // P = 0.6·I + 0.2·J → eigenvalues {1, 0.4, 0.4}. The old deflated power
    // iteration started from the uniform vector, which is already the stationary
    // eigenvector of any doubly-stochastic matrix, so deflation collapsed the
    // iterate to 0 → computeMixingWeight = 1 → Markov anchors silently ignored.
    const rho = secondLargestEigenvalue(buildDefaultMatrix());
    expect(Math.abs(rho - 0.4)).toBeLessThan(1e-6);
  });

  it('non-doubly-stochastic 3×3 matches the eigvals oracle', () => {
    // Stationary distribution ≠ uniform, so the old uniform-start deflation also
    // biased this case; expected value from np.linalg.eigvals.
    const P = [
      [0.5, 0.5, 0.0],
      [0.5, 0.3, 0.2],
      [0.0, 0.2, 0.8],
    ];
    expect(secondLargestEigenvalue(P)).toBeCloseTo(0.7358898943540673, 9);
  });

  it('uses eigenvalue magnitude for a cyclic chain (complex pair)', () => {
    // Eigenvalues 0.1 + 0.9·ω (complex pair); |λ| = sqrt(0.73). A deflated power
    // iteration cannot represent the complex pair, so this locks the analytic path.
    const P = [
      [0.1, 0.9, 0.0],
      [0.0, 0.1, 0.9],
      [0.9, 0.0, 0.1],
    ];
    expect(secondLargestEigenvalue(P)).toBeCloseTo(0.854400374531753, 9);
  });
});
describe('stationaryDistribution', () => {
  function vectorMatMul(v: number[], P: number[][]): number[] {
    return P[0].map((_, j) => v.reduce((sum, x, i) => sum + x * P[i][j], 0));
  }

  it('stationary distribution converges for a primitive 3×3 chain', () => {
    const P = [
      [0.7, 0.2, 0.1],
      [0.1, 0.8, 0.1],
      [0.2, 0.3, 0.5],
    ];
    const pi = stationaryDistribution(P);
    const piP = vectorMatMul(pi, P);

    for (let i = 0; i < pi.length; i++) {
      expect(piP[i]).toBeCloseTo(pi[i], 10);
    }
  });

  it('sums stationary distribution probabilities to 1', () => {
    const pi = stationaryDistribution(buildDefaultMatrix());
    expect(pi.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12);
  });

  it('raises for a reducible matrix', () => {
    expect(() => stationaryDistribution([
      [0.9, 0.1, 0],
      [0.1, 0.9, 0],
      [0, 0, 1],
    ])).toThrow(/irreducible/);
  });
});
describe('isIrreducible', () => {
  it('returns true for strongly connected chains', () => {
    expect(isIrreducible([
      [0, 1],
      [1, 0],
    ])).toBe(true);
  });

  it('returns false when one state cannot reach the others', () => {
    expect(isIrreducible([
      [0.9, 0.1, 0],
      [0.1, 0.9, 0],
      [0, 0, 1],
    ])).toBe(false);
  });
});
describe('matPow', () => {
  it('P^1 equals P', () => {
    const P = buildDefaultMatrix();
    const P1 = matPow(P, 1);
    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(allClose(P1[i][j], P[i][j])).toBe(true);
      }
    }
  });

  it('P^0 is identity', () => {
    const I = matPow(buildDefaultMatrix(), 0);
    for (let i = 0; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(allClose(I[i][j], i === j ? 1 : 0)).toBe(true);
      }
    }
  });

  it('rows of P^n still sum to 1', () => {
    const P = buildDefaultMatrix();
    for (const n of [2, 5, 10, 30]) {
      const Pn = matPow(P, n);
      for (const sum of rowSums(Pn)) {
        expect(allClose(sum, 1.0, 1e-8)).toBe(true);
      }
    }
  });

  it('P^n converges to stationary distribution for ergodic chain', () => {
    const P = buildDefaultMatrix();
    const P100 = matPow(P, 100);
    // All rows of P^100 should be approximately equal (uniform stationary dist)
    for (let i = 1; i < NUM_STATES; i++) {
      for (let j = 0; j < NUM_STATES; j++) {
        expect(Math.abs(P100[0][j] - P100[i][j])).toBeLessThan(0.01);
      }
    }
  });
});
describe('matMul', () => {
  it('A × I = A (identity multiplication)', () => {
    const A = [[1, 2], [3, 4]];
    const I = [[1, 0], [0, 1]];
    const result = matMul(A, I);
    expect(result[0][0]).toBeCloseTo(1);
    expect(result[0][1]).toBeCloseTo(2);
    expect(result[1][0]).toBeCloseTo(3);
    expect(result[1][1]).toBeCloseTo(4);
  });

  it('I × A = A (left identity)', () => {
    const A = [[5, 6], [7, 8]];
    const I = [[1, 0], [0, 1]];
    const result = matMul(I, A);
    expect(result[0][0]).toBeCloseTo(5);
    expect(result[1][1]).toBeCloseTo(8);
  });

  it('known 2×2 product', () => {
    // [[1,2],[3,4]] × [[5,6],[7,8]] = [[19,22],[43,50]]
    const A = [[1, 2], [3, 4]];
    const B = [[5, 6], [7, 8]];
    const R = matMul(A, B);
    expect(R[0][0]).toBeCloseTo(19);
    expect(R[0][1]).toBeCloseTo(22);
    expect(R[1][0]).toBeCloseTo(43);
    expect(R[1][1]).toBeCloseTo(50);
  });

  it('preserves row-stochasticity (stochastic × stochastic = stochastic)', () => {
    const P = [[0.7, 0.3], [0.4, 0.6]];
    const R = matMul(P, P);
    for (const row of R) {
      const sum = row.reduce((s, v) => s + v, 0);
      expect(sum).toBeCloseTo(1.0, 6);
    }
  });
});
describe('normalizeRows', () => {
  // normalizeRows returns a NEW matrix (does not mutate)

  it('normalizes rows to sum to 1', () => {
    const result = normalizeRows([[2, 3], [4, 6]]);
    expect(result[0][0]).toBeCloseTo(0.4);
    expect(result[0][1]).toBeCloseTo(0.6);
    expect(result[1][0]).toBeCloseTo(0.4);
    expect(result[1][1]).toBeCloseTo(0.6);
  });

  it('leaves already-normalized rows unchanged', () => {
    const result = normalizeRows([[0.3, 0.7], [0.5, 0.5]]);
    expect(result[0][0]).toBeCloseTo(0.3);
    expect(result[0][1]).toBeCloseTo(0.7);
  });

  it('handles zero-sum row by distributing uniformly', () => {
    const result = normalizeRows([[0, 0], [1, 1]]);
    expect(result[1][0]).toBeCloseTo(0.5);
    expect(result[1][1]).toBeCloseTo(0.5);
    // zero row now becomes uniform [0.5, 0.5] instead of NaN
    expect(result[0][0]).toBeCloseTo(0.5);
    expect(result[0][1]).toBeCloseTo(0.5);
  });
});
describe('analytical 2-state Markov verification', () => {
  // For a 2-state chain P = [[1-a, a], [b, 1-b]],
  // the stationary distribution is π = [b/(a+b), a/(a+b)]
  // and P^n converges to rows = π as n→∞.

  it('P^n converges to the correct stationary distribution', () => {
    const a = 0.3, b = 0.2;
    const P = [[1 - a, a], [b, 1 - b]]; // [[0.7, 0.3], [0.2, 0.8]]
    const piStar = [b / (a + b), a / (a + b)]; // [0.4, 0.6]

    const Pn = matPow(P, 100);
    // Both rows should converge to stationary
    expect(Pn[0][0]).toBeCloseTo(piStar[0], 3);
    expect(Pn[0][1]).toBeCloseTo(piStar[1], 3);
    expect(Pn[1][0]).toBeCloseTo(piStar[0], 3);
    expect(Pn[1][1]).toBeCloseTo(piStar[1], 3);
  });

  it('P^n matches closed-form at small n', () => {
    // P^2 = P×P, compute analytically:
    // P = [[0.7, 0.3], [0.2, 0.8]]
    // P^2 = [[0.7×0.7+0.3×0.2, 0.7×0.3+0.3×0.8], [0.2×0.7+0.8×0.2, 0.2×0.3+0.8×0.8]]
    //     = [[0.55, 0.45], [0.30, 0.70]]
    const P = [[0.7, 0.3], [0.2, 0.8]];
    const P2 = matPow(P, 2);
    expect(P2[0][0]).toBeCloseTo(0.55, 6);
    expect(P2[0][1]).toBeCloseTo(0.45, 6);
    expect(P2[1][0]).toBeCloseTo(0.30, 6);
    expect(P2[1][1]).toBeCloseTo(0.70, 6);
  });

  it('P^n row sums remain 1.0 for all n', () => {
    const P = [[0.7, 0.3], [0.2, 0.8]];
    for (const n of [1, 2, 5, 10, 50]) {
      const Pn = matPow(P, n);
      for (const row of Pn) {
        expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1.0, 6);
      }
    }
  });

  it('second eigenvalue matches analytical value for 2-state chain', () => {
    // For P = [[1-a, a], [b, 1-b]], eigenvalues are 1 and (1-a-b).
    // ρ = |1 - a - b|
    const a = 0.3, b = 0.2;
    const P = [[1 - a, a], [b, 1 - b]];
    const analyticalRho = Math.abs(1 - a - b); // 0.5
    const computed = secondLargestEigenvalue(P);
    expect(computed).toBeCloseTo(analyticalRho, 1);
  });
});

it('uses only supplied state frequencies for the break intervention, preserving sparse defaults', async () => {
  const { breakMatrix } = await import('./transition.js');
  const states: RegimeState[] = Array.from({ length: 60 }, (_, i) => i % 2 ? 'bull' : 'bear');
  expect(breakMatrix(states, 'frequency')).toEqual(Array(3).fill([.5, .5, 0]));
  expect(breakMatrix(states, 'refit')).toEqual(estimateForecastTransitionMatrix(states));
  expect(breakMatrix(states.slice(0,29), 'frequency')).toEqual(buildDefaultMatrix());
  expect(breakMatrix(states)).toEqual(buildDefaultMatrix());
  const rows = breakMatrix(states, 'frequency');
  rows[0][0] = 0;
  expect(rows[1][0]).toBe(.5);
});

describe('marginal transition replay', () => {
  it('preserves the weighted next-state marginal without sharing rows', async () => {
    const { marginalMatrix } = await import('./transition.js');
    const t = [[.7,.1,.2],[.1,.4,.5],[.4,.4,.2]];
    const rows = marginalMatrix(t, [1,.5,0]);
    for (const row of rows) {
      [.5,.2,.3].forEach((v,j) => expect(row[j]).toBeCloseTo(v,12));
      expect(row.reduce((a,b) => a+b, 0)).toBeCloseTo(1,12);
    }
    rows[0][0] = 0;
    expect(rows[1][0]).toBeCloseTo(.5,12);
    expect(t[0][0]).toBe(.7);
    expect(marginalMatrix(t,[0,0,0])).toEqual(t);
  });

  it('counts decayed eligible origins only and falls back on the actual pooled sample', async () => {
    const { transitionSample } = await import('./transition.js');
    const states: RegimeState[] = [...Array(20).fill('bull'), ...Array(20).fill('bear'), 'sideways'];
    expect(transitionSample(states, 1).mass).toEqual([20,20,0]);
    const env: string[] = states.map((_,i) => i % 2 ? 'low' : 'high');
    const conditional = transitionSample(states, .5, env);
    expect(conditional.branch).toBe('conditional');
    expect(conditional.mass[1]).toBeCloseTo(2*(1-.5**10),12);
    expect(conditional.mass[0]).toBeCloseTo(2*(1-.5**10)*.5**10,12);
    env[40] = 'new';
    const pooled = transitionSample(states, .5, env);
    expect(pooled.branch).toBe('pooled');
    expect(pooled.mass).toEqual(transitionSample(states, .5).mass);
  });
});
