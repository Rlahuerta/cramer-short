/**
 * Shared test-tier guards for Cramer-Short's three-tier test convention:
 *
 *   *.test.ts             — unit (pure logic, always run)
 *   *.integration.test.ts — real public APIs, no LLM
 *   *.e2e.test.ts         — full agent + Ollama LLM
 *
 * Local usage:
 *   bun test                  — unit tests only (fast)
 *   bun run test:integration  — integration tests (real APIs, no LLM)
 *   bun run test:e2e          — E2E tests isolated (real Ollama, sets RUN_E2E=1)
 *   bun run test:all          — all three in sequence (no contamination)
 *
 * Integration and E2E tests both require explicit opt-in so `bun test`
 * stays unit-only and live suites run only through the isolated scripts.
 *
 * CI opt-in:
 *   RUN_INTEGRATION=1  — enable integration tests in CI
 *   RUN_E2E=1          — enable E2E tests in CI (run via test:e2e for isolation)
 *
 * Local opt-out:
 *   SKIP_INTEGRATION=1 — disable integration tests locally
 */
import { afterAll, it } from 'bun:test';
import { getE2EDynamicSkipReason, getE2EPreflightStatus, markE2ESkippedFromError } from './e2e-helpers.js';
import { getBooleanEnv } from './env.js';

export const RUN_INTEGRATION =
  getBooleanEnv('SKIP_INTEGRATION') ? false : getBooleanEnv('RUN_INTEGRATION');

// E2E tests always require explicit opt-in to prevent worker contamination:
// unit test files mock ../model/llm.js which would make E2E use a fake LLM.
// Use `bun run test:e2e` which sets RUN_E2E=1 and runs only e2e files.
export const RUN_E2E = getBooleanEnv('RUN_E2E');

const initialE2EPreflight = RUN_E2E ? await getE2EPreflightStatus() : null;
if (initialE2EPreflight && !initialE2EPreflight.available) {
  console.warn(
    `Skipping live E2E for ${initialE2EPreflight.model}: ${initialE2EPreflight.reason ?? 'preflight failed'}`,
  );
}

/** Use instead of `it` for tests that hit real external APIs (no LLM). */
export const integrationIt: typeof it = RUN_INTEGRATION ? it : it.skip;

const live = { attempted: 0, completed: 0, skipped: 0, failed: 0 };
if (RUN_E2E) afterAll(() => console.log(JSON.stringify({ e2eCases: live })));

function createGuardedE2EIt(): typeof it {
  // Bun's `it` carries helper properties on its callable value; this wrapper
  // preserves the public test function shape while interposing E2E skip logic.
  return ((label: string, fn: () => void | Promise<unknown>, options?: Parameters<typeof it>[2]) => {
    if (!initialE2EPreflight?.available) {
      live.skipped++;
      it.skip(label, fn, options);
      return;
    }
    it(label, async () => {
      const skipReason = getE2EDynamicSkipReason();
      if (skipReason) {
        live.skipped++;
        console.warn(skipReason);
        return;
      }

      try {
        live.attempted++;
        await fn();
        live.completed++;
      } catch (error) {
        if (markE2ESkippedFromError(error)) {
          live.skipped++;
          return;
        }
        live.failed++;
        throw error;
      }
    }, options);
  }) as typeof it;
}

const guardedE2EIt: typeof it = createGuardedE2EIt();

/** Use instead of `it` for tests that run the full Cramer-Short agent against Ollama. */
export const e2eIt: typeof it =
  RUN_E2E ? guardedE2EIt : it.skip;
