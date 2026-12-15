import { z } from 'zod';
import type { ForecastLabProfile } from './profiles.js';
import type { ForecastLabDecision } from './types.js';

export interface ForecastLabMetricEvaluation {
  readonly name: string;
  readonly baseline: number;
  readonly candidate: number;
  readonly delta: number;
}

export interface ForecastLabDecisionSummary {
  readonly decision: ForecastLabDecision;
  readonly reason: string;
  readonly metrics: readonly ForecastLabMetricEvaluation[];
}

const rate = z.number().min(0).max(1);
const panelMetrics = z.object({
  seed: z.number().int(),
  fixtureHash: z.string().regex(/^[a-f0-9]{64}$/),
  window: z.enum(['selection', 'validation']),
  panel: z.array(z.tuple([z.number().int(), rate])).min(24),
  accuracy: rate,
  coverage: rate,
});

/** Compare matched origin means, keeping concurrent assets and horizons together. */
export function checkPairedScores(
  decision: ForecastLabDecisionSummary,
  window: 'selection' | 'validation',
  baseline: unknown,
  candidate: unknown,
): ForecastLabDecisionSummary {
  if (decision.decision !== 'keep') return decision;
  const drop = (reason: string): ForecastLabDecisionSummary => ({ ...decision, decision: 'drop', reason });
  const a = panelMetrics.safeParse(baseline);
  const b = panelMetrics.safeParse(candidate);
  if (!a.success || !b.success) return drop('Missing or insufficient paired walk-forward observations.');
  if (a.data.window !== window || b.data.window !== window ||
      a.data.seed !== b.data.seed || a.data.fixtureHash !== b.data.fixtureHash) {
    return drop('Benchmark window, fixture or random seed mismatch.');
  }
  const rows = a.data.panel;
  if (rows.length !== b.data.panel.length || rows.some(([t], i) =>
    t !== b.data.panel[i][0] || (i > 0 && t <= rows[i - 1][0]))) {
    return drop('Walk-forward origins differ.');
  }
  const n = rows.length;
  const deltas = rows.map(([, loss], i) => b.data.panel[i][1] - loss);
  const mean = deltas.reduce((sum, d) => sum + d, 0) / n;
  // Newey-West variance with five lags for 30-day outcomes sampled every five sessions.
  let variance = 0;
  for (let lag = 0; lag < 6; lag++) {
    for (let i = lag; i < n; i++) {
      variance += (lag ? 2 * (1 - lag / 6) : 1) * (deltas[i] - mean) * (deltas[i - lag] - mean);
    }
  }
  const upper = mean + 1.96 * Math.sqrt(Math.max(0, variance)) / n;
  const improved = upper < 0 && b.data.accuracy >= a.data.accuracy && b.data.coverage >= 0.85;
  const loss = rows.reduce((sum, row) => sum + row[1], 0) / n;
  return {
    decision: improved ? 'keep' : 'drop',
    reason: `Paired Brier delta upper 95% bound ${upper.toFixed(6)} across ${n} origins. Require a negative bound, no accuracy loss and coverage >= 85%.`,
    metrics: [...decision.metrics, { name: 'pairedBrier', baseline: loss, candidate: loss + mean, delta: mean }],
  };
}

function getPathNumber(root: unknown, path: string): number | undefined {
  let current: unknown = root;

  for (const segment of path.split('.')) {
    if (!current || typeof current !== 'object' || !(segment in current)) {
      return undefined;
    }

    current = (current as Record<string, unknown>)[segment];
  }

  return typeof current === 'number' && Number.isFinite(current) ? current : undefined;
}

export function evaluateCriterion(
  criterion: ForecastLabProfile['keepDropRule']['keepWhen']['all'][number],
  metrics: readonly ForecastLabMetricEvaluation[],
): boolean {
  const metric = metrics.find((candidateMetric) => candidateMetric.name === criterion.metric);

  if (!metric) {
    return false;
  }

  switch (criterion.operator) {
    case 'candidate-delta-gte':
      return metric.delta >= criterion.value;
    case 'candidate-delta-lte':
      return metric.delta <= criterion.value;
    case 'candidate-value-gte':
      return metric.candidate >= criterion.value;
    case 'candidate-value-lte':
      return metric.candidate <= criterion.value;
  }
}

/**
 * Keep/drop decision for a baseline/candidate pair under a profile's rule. Each side
 * is a `{ exitCode, metrics }` root addressed by the profile's metric paths; a
 * missing or non-finite required metric drops the run.
 */
export function decideRun(
  profile: ForecastLabProfile,
  baseline: unknown,
  candidate: unknown,
): ForecastLabDecisionSummary {
  const metricRoot = { baseline, candidate };
  const metrics: ForecastLabMetricEvaluation[] = [];

  for (const metric of profile.minimumMetrics) {
    const baselineValue = getPathNumber(metricRoot, metric.baselinePath);
    const candidateValue = getPathNumber(metricRoot, metric.candidatePath);

    if (baselineValue === undefined || candidateValue === undefined) {
      return {
        decision: 'drop',
        reason: `missing required metric: ${metric.name}`,
        metrics,
      };
    }

    metrics.push({
      name: metric.name,
      baseline: baselineValue,
      candidate: candidateValue,
      delta: candidateValue - baselineValue,
    });
  }

  const dropCriterion = profile.keepDropRule.dropWhen.any.find((criterion) => evaluateCriterion(criterion, metrics));
  if (dropCriterion) {
    return { decision: 'drop', reason: dropCriterion.reason, metrics };
  }

  const keepCriteria = profile.keepDropRule.keepWhen.all;
  if (keepCriteria.length > 0 && keepCriteria.every((criterion) => evaluateCriterion(criterion, metrics))) {
    return {
      decision: 'keep',
      reason: keepCriteria.map((criterion) => criterion.reason).join('; '),
      metrics,
    };
  }

  return {
    decision: profile.keepDropRule.defaultDecision,
    reason: profile.keepDropRule.defaultDecision === 'drop' ? 'default drop: no keep rule satisfied' : 'default keep',
    metrics,
  };
}
