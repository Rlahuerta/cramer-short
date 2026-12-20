import { describe, expect, it } from 'bun:test';
import { integrationIt } from '@/utils/test-guards.js';
import { runComparison } from './phase4-trend-penalty-comparison.js';

describe('phase4-trend-penalty-comparison', () => {
  // NOTE: Headline metrics refreshed after commit 0332b33 corrected
  // computeRegimeUpRates to sum log returns instead of simple returns
  // (the prior summation under-counted up moves at multi-day horizons).
  // They were refreshed again after the zero-anchor cryptoModelOnly break fix
  // enabled the conservative PR3F blend during structural breaks.
  // Refreshed 2026-11-22: the break-significance gate (83992ca) cut break steps from 1147 to 12, so the
  // break-context RC point below now rests on 3 steps; this case had not run in any tier until integrationIt
  // cases in ordinary test files joined test:integration.
  // Refreshed 2026-11-23: the 400-iteration return-HMM budget lets the HMM converge, so its +0.10 confidence bonus
  // lifts most steps over the 0.2 threshold (coverage 0.911 -> 0.995, accuracy 0.6505 -> 0.6484); with the HMM on
  // log returns, coverage 0.994 and accuracy 0.6475; with the estimated non-crypto transition matrix
  // (2026-11-23), coverage 0.995 and accuracy 0.6499; with the 0.5 forecast drift shrink, coverage 0.990 and
  // accuracy 0.6472, and the break-context RC point rests on 2 steps (was 3); with the 1.05 forecast volatility scale
  // (2026-11-26), accuracy 0.6460 at the same coverage.
  // Symmetric transition prior and origin-conditioned calibration leave one covered break step.
  integrationIt('reproduces the verified Phase 4 headline metrics on the fixture universe', async () => {
    const artifact = await runComparison();

    expect(artifact.baseline.totalSteps).toBe(1320);
    expect(artifact.baseline.breakSteps).toBe(12);
    expect(artifact.delta.changedStepCount).toBe(0);
    expect(artifact.delta.changedBreakChopCount).toBe(0);
    expect(artifact.delta.changedBreakTrendingCount).toBe(0);

    expect(artifact.baseline.overallRC.find(point => point.threshold === 0.2)?.accuracy).toBeCloseTo(0.6449843260188087, 6);
    expect(artifact.baseline.overallRC.find(point => point.threshold === 0.2)?.coverage).toBeCloseTo(0.9893939393939394, 6);
    expect(artifact.experiment.overallRC.find(point => point.threshold === 0.2)?.accuracy).toBeCloseTo(0.6449843260188087, 6);
    expect(artifact.experiment.overallRC.find(point => point.threshold === 0.2)?.coverage).toBeCloseTo(0.9893939393939394, 6);

    expect(artifact.baseline.breakContextRC.find(point => point.threshold === 0.3)?.accuracy).toBeCloseTo(1, 6);
    expect(artifact.baseline.breakContextRC.find(point => point.threshold === 0.3)?.coverage).toBeCloseTo(1 / 12, 6);
    expect(artifact.experiment.breakContextRC.find(point => point.threshold === 0.3)?.accuracy).toBeCloseTo(1, 6);
    expect(artifact.experiment.breakContextRC.find(point => point.threshold === 0.3)?.coverage).toBeCloseTo(1 / 12, 6);
  }, 480_000);
});
