/**
 * TDD tests for AgentToolExecutor in-session request deduplication (Feature 6).
 *
 * Tests verify that:
 * - A cacheable tool called twice with the same args only invokes the real
 *   tool once (second call gets result from cache, duration=0).
 * - Different args produce separate cache entries.
 * - Uncacheable tools (browser, skill, write_file, etc.) are never cached.
 * - Cache key is stable regardless of arg key ordering.
 */
import { FIXED_TEST_DATE, FIXED_TEST_NOW_MS, deterministicRandom, nextTestId } from '@/utils/test-determinism.js';
import { describe, it, expect, mock, spyOn, beforeEach, afterEach, afterAll, setSystemTime } from 'bun:test';
import { rmSync, mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import * as crossSessionCache from '../utils/cross-session-cache.js';

// spyOn (restored afterAll) rather than mock.module, which would leak into later test files.
const crossSessionCacheSpies = [
  spyOn(crossSessionCache, 'loadCacheFromDisk').mockImplementation(async () => new Map<string, string>()),
  spyOn(crossSessionCache, 'saveCacheToDisk').mockImplementation(() => {}),
];
afterAll(() => {
  for (const spy of crossSessionCacheSpies) spy.mockRestore();
});

const { AgentToolExecutor, TOOL_CALL_TIMEOUT_MS } = await import('./tool-executor.js');
const { createRunContext } = await import('./run-context.js');
import type { ApprovalDecision, ToolEndEvent, ToolStartEvent } from './types.js';
import type { RunContext } from './run-context.js';
import { AIMessage } from '@langchain/core/messages';
import { DynamicStructuredTool } from '@langchain/core/tools';
import { z } from 'zod';

beforeEach(() => {
  setSystemTime(FIXED_TEST_DATE);
});

afterEach(() => {
  setSystemTime();
});

// ---------------------------------------------------------------------------
// Isolation: each test gets its own tmp dir so Scratchpad JSONL files don't
// accumulate in the project tree.
// ---------------------------------------------------------------------------
let tmpDir: string;
let originalCwd: string;

beforeEach(() => {
  originalCwd = process.cwd();
  tmpDir = mkdtempSync(join(tmpdir(), 'tool-exec-test-'));
  process.chdir(tmpDir);
});

afterEach(() => {
  process.chdir(originalCwd);
  rmSync(tmpDir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Builds a fake StructuredTool-like object that records how many times it was invoked. */
function makeFakeTool(name: string, result: string) {
  let callCount = 0;
  const tool = {
    name,
    invoke: async (_args: unknown) => {
      callCount++;
      return result;
    },
    get invocationCount() { return callCount; },
    lc_namespace: [],
    schema: {},
  };
  return tool as unknown as import('@langchain/core/tools').StructuredToolInterface & {
    invocationCount: number;
  };
}

/** Drains all events from an AsyncGenerator into an array. */
async function drainEvents<T>(gen: AsyncGenerator<T>): Promise<T[]> {
  const events: T[] = [];
  for await (const e of gen) events.push(e);
  return events;
}

/** Builds a minimal AIMessage with two identical tool calls (same args). */
function aiMsgTwo(toolName: string, args: Record<string, unknown>) {
  return new AIMessage({
    content: '',
    tool_calls: [
      { id: 'c1', name: toolName, args, type: 'tool_call' as const },
      { id: 'c2', name: toolName, args, type: 'tool_call' as const },
    ],
  });
}

/** Builds a minimal AIMessage with two tool calls with different args. */
function aiMsgTwoDiff(toolName: string, args1: Record<string, unknown>, args2: Record<string, unknown>) {
  return new AIMessage({
    content: '',
    tool_calls: [
      { id: 'c1', name: toolName, args: args1, type: 'tool_call' as const },
      { id: 'c2', name: toolName, args: args2, type: 'tool_call' as const },
    ],
  });
}

function makeCtx(): RunContext {
  return createRunContext('test query');
}

// ---------------------------------------------------------------------------
// Cache hit on identical (tool, args) — tests use SEQUENTIAL calls,
// i.e., two separate executeAll invocations (simulating two agent iterations
// both calling the same tool with the same args).
// The cache does NOT deduplicate within a single parallel batch because both
// calls launch before either resolves.
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — request deduplication', () => {
  it('calls the real tool only once across two sequential calls with identical args', async () => {
    const fakeTool = makeFakeTool('financial_search', '{"price": 100}');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();
    const args = { query: 'AAPL stock price' };

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args, type: 'tool_call' as const }],
    });

    // First agent iteration
    const events1 = await drainEvents(executor.executeAll(msg, ctx));
    // Second agent iteration — same tool, same args → should hit cache
    const events2 = await drainEvents(executor.executeAll(msg, ctx));

    expect(fakeTool.invocationCount).toBe(1);

    const end1 = events1.find((e) => e.type === 'tool_end') as ToolEndEvent | undefined;
    const end2 = events2.find((e) => e.type === 'tool_end') as ToolEndEvent | undefined;
    expect(end1?.result).toBe('{"price": 100}');
    expect(end2?.result).toBe('{"price": 100}');
  });

  it('the second sequential call has duration=0 (served from cache)', async () => {
    const fakeTool = makeFakeTool('financial_search', 'cached result');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();
    const args = { query: 'BTC' };

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg, ctx));
    const events = await drainEvents(executor.executeAll(msg, ctx));

    const end = events.find((e) => e.type === 'tool_end') as ToolEndEvent | undefined;
    expect(end?.duration).toBe(0);
  });

  it('uses separate cache entries for different args', async () => {
    const fakeTool = makeFakeTool('financial_search', 'result');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();

    const msg1 = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args: { query: 'AAPL' }, type: 'tool_call' as const }],
    });
    const msg2 = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c2', name: 'financial_search', args: { query: 'MSFT' }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg1, ctx));
    await drainEvents(executor.executeAll(msg2, ctx));

    expect(fakeTool.invocationCount).toBe(2);
  });

  it('cache key is stable regardless of arg property order', async () => {
    const fakeTool = makeFakeTool('financial_search', 'stable');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();

    // Same logical args, different property order
    const msg1 = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args: { b: 2, a: 1 }, type: 'tool_call' as const }],
    });
    const msg2 = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c2', name: 'financial_search', args: { a: 1, b: 2 }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg1, ctx));
    await drainEvents(executor.executeAll(msg2, ctx));

    expect(fakeTool.invocationCount).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// Uncacheable tools are never cached (tested with sequential calls).
// Note: write_file and edit_file require user approval; we exclude those
// from this basic test and cover them separately.
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — uncacheable tools bypass cache', () => {
  const NON_APPROVAL_UNCACHEABLE = [
    'browser', 'sequential_thinking', 'read_file', 'memory_get', 'memory_search',
    'memory_update', 'store_financial_insight', 'recall_financial_context', 'heartbeat',
    'unknown_future_tool',
  ];

  for (const toolName of NON_APPROVAL_UNCACHEABLE) {
    it(`does not cache '${toolName}' calls`, async () => {
      const fakeTool = makeFakeTool(toolName, 'result');
      const executor = new AgentToolExecutor(new Map([[toolName, fakeTool]]));
      const ctx = makeCtx();

      const msg = new AIMessage({
        content: '',
        tool_calls: [{ id: 'c1', name: toolName, args: { query: 'same args' }, type: 'tool_call' as const }],
      });

      await drainEvents(executor.executeAll(msg, ctx));
      await drainEvents(executor.executeAll(msg, ctx));

      expect(fakeTool.invocationCount).toBe(2);
    });
  }

  for (const errorResult of ['Error: upstream 503', '{"error":"rate limited"}']) {
    it(`does not cache error-like results (${errorResult})`, async () => {
      const fakeTool = makeFakeTool('web_search', errorResult);
      const executor = new AgentToolExecutor(new Map([['web_search', fakeTool]]));
      const ctx = makeCtx();
      const msg = new AIMessage({
        content: '',
        tool_calls: [{ id: 'c1', name: 'web_search', args: { query: 'q' }, type: 'tool_call' as const }],
      });

      await drainEvents(executor.executeAll(msg, ctx));
      await drainEvents(executor.executeAll(msg, ctx));

      expect(fakeTool.invocationCount).toBe(2);
    });
  }

  it('skill is deduplicated at scratchpad level (not re-run in same session)', async () => {
    const fakeTool = makeFakeTool('skill', 'skill result');
    const executor = new AgentToolExecutor(new Map([['skill', fakeTool]]));
    const ctx = makeCtx();

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'skill', args: { skill: 'dcf-valuation', ticker: 'AAPL' }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg, ctx));
    // Second call — scratchpad says skill already ran → filtered before invoke
    await drainEvents(executor.executeAll(msg, ctx));

    // Second invocation is suppressed by scratchpad-level dedup (not cache)
    expect(fakeTool.invocationCount).toBe(1);
  });

  it('does not cache write_file even when session-approved', async () => {
    const fakeTool = makeFakeTool('write_file', 'ok');
    // Pre-approve the tool so approval doesn't block invocation
    const approved = new Set(['write_file']);
    const executor = new AgentToolExecutor(
      new Map([['write_file', fakeTool]]),
      undefined,
      async () => 'allow-once' as const,
      approved,
    );
    const ctx = makeCtx();

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'write_file', args: { path: 'test.txt', content: 'hello' }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg, ctx));
    await drainEvents(executor.executeAll(msg, ctx));

    expect(fakeTool.invocationCount).toBe(2);
  });
});

describe('AgentToolExecutor — forecast-lab edit guard', () => {
  it('blocks direct edit_file calls before forecast-lab skill runs for routed improvement queries', async () => {
    const fakeTool = makeFakeTool('edit_file', 'edited');
    const executor = new AgentToolExecutor(
      new Map([['edit_file', fakeTool]]),
      undefined,
      async () => 'allow-once' as const,
      new Set(['edit_file']),
    );
    const ctx = makeCtx();
    ctx.forecastLabGuard = { recommendedProfileId: 'btc-markov-ultra-short-horizon' };

    const msg = new AIMessage({
      content: '',
      tool_calls: [{
        id: 'c1',
        name: 'edit_file',
        args: { path: 'src/tools/finance/conformal.ts', old_string: 'before', new_string: 'after' },
        type: 'tool_call' as const,
      }],
    });

    const events = await drainEvents(executor.executeAll(msg, ctx));

    expect(fakeTool.invocationCount).toBe(0);
    expect(events.some((e) => e.type === 'tool_start')).toBe(false);
    const error = events.find((e) => e.type === 'tool_error');
    expect(error).toBeDefined();
    expect((error as { error: string }).error).toContain('.cramer-short/experiments');
  });

  it('still blocks direct source edits even after forecast-lab skill already ran', async () => {
    const fakeTool = makeFakeTool('edit_file', 'edited');
    const executor = new AgentToolExecutor(
      new Map([['edit_file', fakeTool]]),
      undefined,
      async () => 'allow-once' as const,
      new Set(['edit_file']),
    );
    const ctx = makeCtx();
    ctx.forecastLabGuard = { recommendedProfileId: 'btc-markov-ultra-short-horizon' };
    ctx.scratchpad.addToolResult('skill', { skill: 'forecast-lab' }, 'ok');

    const msg = new AIMessage({
      content: '',
      tool_calls: [{
        id: 'c1',
        name: 'edit_file',
        args: { path: 'src/tools/finance/conformal.ts', old_string: 'before', new_string: 'after' },
        type: 'tool_call' as const,
      }],
    });

    const events = await drainEvents(executor.executeAll(msg, ctx));

    expect(fakeTool.invocationCount).toBe(0);
    expect(events.some((e) => e.type === 'tool_start')).toBe(false);
    const error = events.find((e) => e.type === 'tool_error');
    expect(error).toBeDefined();
    expect((error as { error: string }).error).toContain('.cramer-short/experiments');
  });

  it('allows writes inside .cramer-short/experiments for routed improvement queries', async () => {
    const fakeTool = makeFakeTool('write_file', 'written');
    const executor = new AgentToolExecutor(
      new Map([['write_file', fakeTool]]),
      undefined,
      async () => 'allow-once' as const,
      new Set(['write_file']),
    );
    const ctx = makeCtx();
    ctx.forecastLabGuard = { recommendedProfileId: 'btc-markov-ultra-short-horizon' };

    const msg = new AIMessage({
      content: '',
      tool_calls: [{
        id: 'c1',
        name: 'write_file',
        args: {
          path: '.cramer-short/experiments/runs/test-run/notes.txt',
          content: 'artifact',
        },
        type: 'tool_call' as const,
      }],
    });

    const events = await drainEvents(executor.executeAll(msg, ctx));

    expect(fakeTool.invocationCount).toBe(1);
    expect(events.some((e) => e.type === 'tool_start')).toBe(true);
    expect(events.some((e) => e.type === 'tool_end')).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// tool_start still fires on cache hit
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — tool_start on cache hit', () => {
  it('emits tool_start even when result is served from cache', async () => {
    const fakeTool = makeFakeTool('web_search', 'result');
    const executor = new AgentToolExecutor(new Map([['web_search', fakeTool]]));
    const ctx = makeCtx();

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'web_search', args: { query: 'gold price' }, type: 'tool_call' as const }],
    });

    // Warm the cache
    await drainEvents(executor.executeAll(msg, ctx));
    // Second call — cache hit should still emit tool_start
    const events = await drainEvents(executor.executeAll(msg, ctx));
    const starts = events.filter((e) => e.type === 'tool_start') as ToolStartEvent[];
    expect(starts.length).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// Parallel request deduplication (pre-dispatch / pendingRequests)
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — parallel request deduplication (pendingRequests)', () => {
  it('two identical parallel calls share one API invocation', async () => {
    const fakeTool = makeFakeTool('financial_search', '{"price":150}');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();
    const args = { ticker: 'AAPL' };

    // Single executeAll with two identical tool calls → both dispatched before either resolves
    const events = await drainEvents(executor.executeAll(aiMsgTwo('financial_search', args), ctx));

    expect(fakeTool.invocationCount).toBe(1);

    const ends = events.filter((e) => e.type === 'tool_end') as ToolEndEvent[];
    expect(ends).toHaveLength(2);
    expect(ends[0].result).toBe('{"price":150}');
    expect(ends[1].result).toBe('{"price":150}');
  });

  it('does not evict active pending requests when the pending registry is full', async () => {
    let invocationCount = 0;
    const resolvers: Array<() => void> = [];
    const slowTool = {
      name: 'financial_search',
      invoke: async (args: { query?: string }) => {
        invocationCount++;
        await new Promise<void>((resolve) => resolvers.push(resolve));
        return `result-${args.query}`;
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;

    const executor = new AgentToolExecutor(
      new Map([['financial_search', slowTool]]),
      undefined,
      undefined,
      undefined,
      { pendingRequestsMaxSize: 1 },
    );
    const ctx = makeCtx();
    const msg = new AIMessage({
      content: '',
      tool_calls: [
        { id: 'c1', name: 'financial_search', args: { query: 'q0' }, type: 'tool_call' as const },
        { id: 'c2', name: 'financial_search', args: { query: 'q1' }, type: 'tool_call' as const },
        { id: 'c3', name: 'financial_search', args: { query: 'q0' }, type: 'tool_call' as const },
      ],
    });

    const eventsPromise = drainEvents(executor.executeAll(msg, ctx));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(invocationCount).toBe(2);

    for (const resolve of resolvers) resolve();
    const events = await eventsPromise;
    const ends = events.filter((e) => e.type === 'tool_end') as ToolEndEvent[];
    expect(ends).toHaveLength(3);
  });

  it('intentionally leaves new unique requests untracked when the pending registry is full', async () => {
    const invokedQueries: string[] = [];
    const resolvers: Array<() => void> = [];
    const slowTool = {
      name: 'financial_search',
      invoke: async (args: { query?: string }) => {
        invokedQueries.push(args.query ?? '');
        await new Promise<void>((resolve) => resolvers.push(resolve));
        return `result-${args.query}`;
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;

    const executor = new AgentToolExecutor(
      new Map([['financial_search', slowTool]]),
      undefined,
      undefined,
      undefined,
      { pendingRequestsMaxSize: 1 },
    );
    const ctx = makeCtx();
    const msg = new AIMessage({
      content: '',
      tool_calls: [
        { id: 'c1', name: 'financial_search', args: { query: 'tracked-q0' }, type: 'tool_call' as const },
        { id: 'c2', name: 'financial_search', args: { query: 'untracked-q1' }, type: 'tool_call' as const },
        { id: 'c3', name: 'financial_search', args: { query: 'untracked-q1' }, type: 'tool_call' as const },
      ],
    });

    const eventsPromise = drainEvents(executor.executeAll(msg, ctx));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(invokedQueries).toEqual(['tracked-q0', 'untracked-q1', 'untracked-q1']);

    for (const resolve of resolvers) resolve();
    const events = await eventsPromise;
    const ends = events.filter((e) => e.type === 'tool_end') as ToolEndEvent[];
    expect(ends).toHaveLength(3);
  });

  it('two parallel calls with different args each fire the tool', async () => {
    const fakeTool = makeFakeTool('financial_search', 'data');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();

    const events = await drainEvents(
      executor.executeAll(
        aiMsgTwoDiff('financial_search', { ticker: 'AAPL' }, { ticker: 'NVDA' }),
        ctx,
      ),
    );

    expect(fakeTool.invocationCount).toBe(2);
    const ends = events.filter((e) => e.type === 'tool_end') as ToolEndEvent[];
    expect(ends).toHaveLength(2);
  });

  it('after first call completes, a second sequential call uses requestCache (not pendingRequests)', async () => {
    const fakeTool = makeFakeTool('financial_search', 'cached');
    const executor = new AgentToolExecutor(new Map([['financial_search', fakeTool]]));
    const ctx = makeCtx();
    const args = { ticker: 'AAPL' };

    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args, type: 'tool_call' as const }],
    });

    // First call completes and populates requestCache
    await drainEvents(executor.executeAll(msg, ctx));
    expect(fakeTool.invocationCount).toBe(1);

    // Second call (new executeAll) hits requestCache, tool never invoked again
    const events = await drainEvents(executor.executeAll(msg, ctx));
    expect(fakeTool.invocationCount).toBe(1);

    const end = events.find((e) => e.type === 'tool_end') as ToolEndEvent | undefined;
    expect(end?.result).toBe('cached');
    expect(end?.duration).toBe(0);
  });

  it('uncacheable tools (browser) are NOT deduplicated in parallel', async () => {
    const fakeTool = makeFakeTool('browser', 'page content');
    const executor = new AgentToolExecutor(new Map([['browser', fakeTool]]));
    const ctx = makeCtx();
    const args = { url: 'https://example.com' };

    const events = await drainEvents(executor.executeAll(aiMsgTwo('browser', args), ctx));

    // Both calls must fire independently
    expect(fakeTool.invocationCount).toBe(2);
    const ends = events.filter((e) => e.type === 'tool_end') as ToolEndEvent[];
    expect(ends).toHaveLength(2);
  });

  it('cleans up pendingRequests on error so a subsequent call can retry', async () => {
    let callCount = 0;
    const flakyTool = {
      name: 'financial_search',
      invoke: async (_args: unknown) => {
        callCount++;
        if (callCount === 1) throw new Error('transient API failure');
        return 'retry succeeded';
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;

    const executor = new AgentToolExecutor(new Map([['financial_search', flakyTool]]));
    const ctx = makeCtx();
    const args = { ticker: 'AAPL' };

    const singleMsg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'financial_search', args, type: 'tool_call' as const }],
    });

    // First call errors → pendingRequests entry must be removed
    const errEvents = await drainEvents(executor.executeAll(singleMsg, ctx));
    expect(errEvents.some((e) => e.type === 'tool_error')).toBe(true);
    expect(callCount).toBe(1);

    // Second sequential call — pendingRequests is clean, retries and succeeds
    const retryMsg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c2', name: 'financial_search', args, type: 'tool_call' as const }],
    });
    const retryEvents = await drainEvents(executor.executeAll(retryMsg, ctx));
    expect(callCount).toBe(2);
    const end = retryEvents.find((e) => e.type === 'tool_end') as ToolEndEvent | undefined;
    expect(end?.result).toBe('retry succeeded');
  });

  it('records schema validation errors in scratchpad for retry repair', async () => {
    const schemaTool = new DynamicStructuredTool({
      name: 'markov_distribution',
      description: 'schema validation test tool',
      schema: z.object({
        ticker: z.string(),
        horizon: z.number().int().min(1).max(90),
      }),
      func: async (_input) => JSON.stringify({ ok: true }),
    });

    const executor = new AgentToolExecutor(new Map([['markov_distribution', schemaTool]]));
    const ctx = makeCtx();
    const msg = new AIMessage({
      content: '',
      tool_calls: [{
        id: 'c1',
        name: 'markov_distribution',
        args: { ticker: 'AAPL', horizon: 999 },
        type: 'tool_call' as const,
      }],
    });

    const events = await drainEvents(executor.executeAll(msg, ctx));
    const err = events.find((e) => e.type === 'tool_error');
    expect(err).toBeDefined();

    const records = ctx.scratchpad.getToolCallRecords();
    expect(records).toHaveLength(1);
    expect(records[0]?.tool).toBe('markov_distribution');
    expect(records[0]?.result).toContain('Received tool input did not match expected schema');
  });
});

// ---------------------------------------------------------------------------
// requestCache bounded eviction
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — requestCache bounded eviction', () => {
  it('keeps requestCache bounded and evicts the least recently used entry', async () => {
    const tools = new Map<string, import('@langchain/core/tools').StructuredToolInterface>();
    let invokeCount = 0;
    const fakeTool = {
      name: 'financial_search',
      invoke: async (args: { query?: string }) => {
        invokeCount++;
        return `res-${args.query}-${invokeCount}`;
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;
    tools.set('financial_search', fakeTool);

    const requestCacheMaxSize = 3;
    const executor = new AgentToolExecutor(tools, undefined, undefined, undefined, { requestCacheMaxSize });
    const ctx = makeCtx();

    const run = async (i: number) => {
      const msg = new AIMessage({
        content: '',
        tool_calls: [{ id: `c${i}`, name: 'financial_search', args: { query: `q${i}` }, type: 'tool_call' as const }],
      });
      return drainEvents(executor.executeAll(msg, ctx));
    };

    for (let i = 0; i < requestCacheMaxSize; i++) {
      await run(i);
    }
    expect(invokeCount).toBe(requestCacheMaxSize);

    await run(0); // cache hit; refreshes q0 so q1 becomes least-recently-used
    expect(invokeCount).toBe(requestCacheMaxSize);

    await run(requestCacheMaxSize); // over capacity; evicts q1
    expect(invokeCount).toBe(requestCacheMaxSize + 1);

    await run(0); // still cached due recency refresh
    expect(invokeCount).toBe(requestCacheMaxSize + 1);

    await run(1); // q1 was evicted, so the tool runs again
    expect(invokeCount).toBe(requestCacheMaxSize + 2);
  });
});

// ---------------------------------------------------------------------------
// Forecast ticker auto-correction at the tool-executor choke point. Every call
// path — model calls (executeAll) and forced/pre-executed calls (executeTool) —
// flows through executeSingle, so a stray ticker (e.g. "PLAN") is rewritten to
// the query's resolved asset before the tool runs, and can never exhaust the
// iteration budget.
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — forecast ticker auto-correction (choke point)', () => {
  function runWith(
    query: string,
    toolName: string,
    args: Record<string, unknown>,
    opts?: { forced?: boolean; followUp?: boolean },
  ) {
    const received: unknown[] = [];
    const fakeTool = {
      name: toolName,
      invoke: async (input: { ticker?: unknown }) => {
        received.push(input?.ticker);
        return '{"data":{"_tool":"markov_distribution","status":"ok"}}';
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;
    const executor = new AgentToolExecutor(new Map([[toolName, fakeTool]]));
    const ctx = createRunContext(query, opts?.followUp);
    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: toolName, args, type: 'tool_call' as const }],
    });
    const events = opts?.forced
      ? drainEvents(executor.executeTool(toolName, args, ctx))
      : drainEvents(executor.executeAll(msg, ctx));
    return { received, ctx, events };
  }

  const PLAN_TRAP_QUERY =
    'BTC / BTC-USD only. No GOLD, ETH, SOL.\n10. Final BTC Trade Plan\n Only provide a plan if the verdict is TRADE.';

  it('auto-corrects a stray PLAN ticker to BTC-USD (model path via executeAll)', async () => {
    const { received, events } = runWith(
      PLAN_TRAP_QUERY,
      'markov_distribution',
      { ticker: 'PLAN', horizon: 1, trajectory: true, trajectoryDays: 1 },
    );
    await events;
    expect(received).toEqual(['BTC-USD']);
  });

  it('auto-corrects a stray PLAN ticker on the forced path (executeTool)', async () => {
    const { received, events } = runWith(
      PLAN_TRAP_QUERY,
      'markov_distribution',
      { ticker: 'PLAN', horizon: 1 },
      { forced: true },
    );
    await events;
    expect(received).toEqual(['BTC-USD']);
  });

  it('auto-corrects a commodity ticker to the proxy (GOLD -> GLD)', async () => {
    const { received, events } = runWith(
      'GOLD only. 5 trading day distribution.',
      'markov_distribution',
      { ticker: 'GOLD', horizon: 5 },
    );
    await events;
    expect(received).toEqual(['GLD']);
  });

  it('leaves an already-correct ticker untouched', async () => {
    const { received, events } = runWith(
      'BTC 24h briefing. BTC-USD only.',
      'markov_distribution',
      { ticker: 'BTC-USD', horizon: 1 },
    );
    await events;
    expect(received).toEqual(['BTC-USD']);
  });

  it('does not rewrite tickers for ambiguous multi-asset queries', async () => {
    const { received, events } = runWith(
      'Compare BTC and ETH over the next 7 days.',
      'markov_distribution',
      { ticker: 'ETH-USD', horizon: 7 },
    );
    await events;
    expect(received).toEqual(['ETH-USD']);
  });

  it('does not rewrite the earlier asset on a follow-up turn', async () => {
    const { received, events } = runWith(
      'Compare that with gold',
      'markov_distribution',
      { ticker: 'BTC-USD', horizon: 7 },
      { followUp: true },
    );
    await events;
    expect(received).toEqual(['BTC-USD']);
  });
});

describe('AgentToolExecutor — action-level approval gating', () => {
  const GATED = [
    ['heartbeat', 'update'],
    ['forecast_lab_run', 'promote-approved'],
    ['forecast_lab_run', 'reset-live'],
  ] as const;

  for (const [toolName, action] of GATED) {
    it(`requires approval for ${toolName} action=${action} and skips the tool on deny`, async () => {
      const fakeTool = makeFakeTool(toolName, 'ok');
      const approval = mock(async () => 'deny' as const);
      const executor = new AgentToolExecutor(new Map([[toolName, fakeTool]]), undefined, approval);
      const msg = new AIMessage({
        content: '',
        tool_calls: [{ id: 'c1', name: toolName, args: { action }, type: 'tool_call' as const }],
      });

      const events = await drainEvents(executor.executeAll(msg, makeCtx()));

      expect(approval).toHaveBeenCalledTimes(1);
      expect(events.some((e) => e.type === 'tool_denied')).toBe(true);
      expect(fakeTool.invocationCount).toBe(0);
    });
  }

  it('does not gate read-only actions (heartbeat view)', async () => {
    const fakeTool = makeFakeTool('heartbeat', 'checklist');
    const approval = mock(async () => 'deny' as const);
    const executor = new AgentToolExecutor(new Map([['heartbeat', fakeTool]]), undefined, approval);
    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'heartbeat', args: { action: 'view' }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg, makeCtx()));

    expect(approval).not.toHaveBeenCalled();
    expect(fakeTool.invocationCount).toBe(1);
  });

  it('allow-session for heartbeat does not pre-approve write_file', async () => {
    const approved = new Set<string>();
    const executor = new AgentToolExecutor(
      new Map([['heartbeat', makeFakeTool('heartbeat', 'ok')]]),
      undefined,
      async () => 'allow-session' as const,
      approved,
    );
    const msg = new AIMessage({
      content: '',
      tool_calls: [{ id: 'c1', name: 'heartbeat', args: { action: 'update', content: 'x' }, type: 'tool_call' as const }],
    });

    await drainEvents(executor.executeAll(msg, makeCtx()));

    expect([...approved]).toEqual(['heartbeat']);
  });
});

// ---------------------------------------------------------------------------
// Parallel approval-gated calls. The CLI controller holds one pending approval
// at a time, so concurrent requests would overwrite each other and hang.
// ---------------------------------------------------------------------------
describe('AgentToolExecutor — approval-gated calls in one batch', () => {
  function singleSlotApprover(answer: (n: number) => ApprovalDecision) {
    let resolveCurrent: ((decision: ApprovalDecision) => void) | null = null;
    let asked = 0;
    const approver = (_request: { tool: string; args: Record<string, unknown> }) =>
      new Promise<ApprovalDecision>((resolve) => {
        asked++;
        resolveCurrent = resolve; // a second concurrent request overwrites the first
        queueMicrotask(() => {
          const respond = resolveCurrent;
          resolveCurrent = null;
          respond?.(answer(asked));
        });
      });
    return { approver, asked: () => asked };
  }

  function twoWrites() {
    return aiMsgTwoDiff('write_file', { path: 'a.txt', content: 'a' }, { path: 'b.txt', content: 'b' });
  }

  it('asks one approval at a time so every gated call completes', async () => {
    const fakeTool = makeFakeTool('write_file', 'written');
    const { approver, asked } = singleSlotApprover(() => 'allow-once');
    const executor = new AgentToolExecutor(new Map([['write_file', fakeTool]]), undefined, approver);

    const run = drainEvents(executor.executeAll(twoWrites(), makeCtx()));
    const events = await Promise.race([run, Bun.sleep(1_000).then(() => 'hung' as const)]);

    expect(events).not.toBe('hung');
    expect(asked()).toBe(2);
    expect(fakeTool.invocationCount).toBe(2);
  });

  it('lets an allow-session answer cover the calls queued behind it', async () => {
    const fakeTool = makeFakeTool('write_file', 'written');
    const { approver, asked } = singleSlotApprover(() => 'allow-session');
    const executor = new AgentToolExecutor(new Map([['write_file', fakeTool]]), undefined, approver);

    await drainEvents(executor.executeAll(twoWrites(), makeCtx()));

    expect(asked()).toBe(1);
    expect(fakeTool.invocationCount).toBe(2);
  });

  it('runs nothing in the batch when an approval is denied', async () => {
    const writeTool = makeFakeTool('write_file', 'written');
    const searchTool = makeFakeTool('financial_search', 'results');
    const { approver } = singleSlotApprover(() => 'deny');
    const executor = new AgentToolExecutor(
      new Map([['write_file', writeTool], ['financial_search', searchTool]]),
      undefined,
      approver,
    );
    const batch = new AIMessage({
      content: '',
      tool_calls: [
        { id: 'c1', name: 'financial_search', args: { query: 'AAPL revenue' }, type: 'tool_call' as const },
        { id: 'c2', name: 'write_file', args: { path: 'a.txt', content: 'a' }, type: 'tool_call' as const },
      ],
    });

    const events = await drainEvents(executor.executeAll(batch, makeCtx()));

    expect(searchTool.invocationCount).toBe(0);
    expect(writeTool.invocationCount).toBe(0);
    expect(events.some((event) => event.type === 'tool_start')).toBe(false);
    expect(events.filter((event) => event.type === 'tool_denied')).toHaveLength(1);
  });

  it('does not ask approval for a batched write the forecast-lab guard will block', async () => {
    const writeTool = makeFakeTool('write_file', 'written');
    const { approver, asked } = singleSlotApprover(() => 'allow-once');
    const executor = new AgentToolExecutor(new Map([['write_file', writeTool]]), undefined, approver);
    const ctx = makeCtx();
    ctx.forecastLabGuard = { recommendedProfileId: 'btc-markov-ultra-short-horizon' };

    const events = await drainEvents(executor.executeAll(
      aiMsgTwoDiff('write_file', { path: 'src/a.ts', content: 'a' }, { path: 'src/b.ts', content: 'b' }),
      ctx,
    ));

    expect(asked()).toBe(0);
    expect(writeTool.invocationCount).toBe(0);
    expect(events.filter((event) => event.type === 'tool_error')).toHaveLength(2);
  });

  it('stops asking after a denial', async () => {
    const fakeTool = makeFakeTool('write_file', 'written');
    const { approver, asked } = singleSlotApprover(() => 'deny');
    const executor = new AgentToolExecutor(new Map([['write_file', fakeTool]]), undefined, approver);

    const events = await drainEvents(executor.executeAll(twoWrites(), makeCtx()));

    expect(asked()).toBe(1);
    expect(fakeTool.invocationCount).toBe(0);
    expect(events.filter((event) => event.type === 'tool_denied')).toHaveLength(1);
  });
});

describe('AgentToolExecutor — parallelToolLimit', () => {
  function concurrencyProbe() {
    let active = 0;
    let peak = 0;
    const tool = {
      name: 'browser',
      invoke: async () => {
        peak = Math.max(peak, ++active);
        await Bun.sleep(5);
        active--;
        return 'ok';
      },
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;
    return { tool, peak: () => peak };
  }

  function fourCalls() {
    return new AIMessage({
      content: '',
      tool_calls: [1, 2, 3, 4].map((n) => ({ id: `c${n}`, name: 'browser', args: { url: `u${n}` }, type: 'tool_call' as const })),
    });
  }

  it('caps how many calls in a batch run at once', async () => {
    const { tool, peak } = concurrencyProbe();
    const executor = new AgentToolExecutor(new Map([['browser', tool]]), undefined, undefined, undefined, { parallelToolLimit: 2 });

    const events = await drainEvents(executor.executeAll(fourCalls(), makeCtx()));

    expect(peak()).toBe(2);
    expect(events.filter((event) => event.type === 'tool_end')).toHaveLength(4);
  });

  it('runs the whole batch at once when the limit is 0', async () => {
    const { tool, peak } = concurrencyProbe();
    const executor = new AgentToolExecutor(new Map([['browser', tool]]), undefined, undefined, undefined, { parallelToolLimit: 0 });

    await drainEvents(executor.executeAll(fourCalls(), makeCtx()));

    expect(peak()).toBe(4);
  });
});

describe('AgentToolExecutor — a lane that throws in a parallel batch', () => {
  it('surfaces the throw as a tool_error and still finishes the other calls', async () => {
    const searchTool = makeFakeTool('financial_search', 'results');
    const browserTool = makeFakeTool('browser', 'page');
    const executor = new AgentToolExecutor(new Map([['financial_search', searchTool], ['browser', browserTool]]));
    const ctx = makeCtx();
    const canCallTool = ctx.scratchpad.canCallTool.bind(ctx.scratchpad);
    ctx.scratchpad.canCallTool = (name, query) => {
      if (name === 'browser') throw new Error('scratchpad exploded');
      return canCallTool(name, query);
    };
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on('unhandledRejection', onUnhandled);
    const batch = new AIMessage({
      content: '',
      tool_calls: [
        { id: 'c1', name: 'financial_search', args: { query: 'AAPL revenue' }, type: 'tool_call' as const },
        { id: 'c2', name: 'browser', args: { url: 'https://example.com' }, type: 'tool_call' as const },
      ],
    });

    try {
      const events = await drainEvents(executor.executeAll(batch, ctx));
      await Bun.sleep(0);

      expect(unhandled).toEqual([]);
      expect(events).toContainEqual({ type: 'tool_error', tool: 'browser', error: 'scratchpad exploded' });
      expect(events.some((event) => event.type === 'tool_end' && event.tool === 'financial_search')).toBe(true);
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });
});

describe('AgentToolExecutor — per-tool timeout', () => {
  it('ends a stalled tool with a tool_error instead of hanging the run', async () => {
    const stalled = {
      name: 'stalled_tool',
      invoke: () => new Promise<string>(() => {}),
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;
    const executor = new AgentToolExecutor(new Map([['stalled_tool', stalled]]), undefined, undefined, undefined, {
      toolTimeoutMs: 100,
    });
    const ctx = makeCtx();

    const guard = new Promise<'pending'>((resolve) => setTimeout(() => resolve('pending'), 3_000));
    const events = await Promise.race([drainEvents(executor.executeTool('stalled_tool', {}, ctx)), guard]);

    expect(events).not.toBe('pending');
    const error = (events as Array<{ type: string; error?: string }>).find((e) => e.type === 'tool_error');
    expect(error?.error).toMatch(/stalled_tool.*timed out/);
    expect(ctx.scratchpad.getToolCallRecords()[0]?.result).toMatch(/^Error: .*timed out/);
  });

  it('defaults to 300 s, above a slow model-routed tool and well under the capture service limit', () => {
    expect(TOOL_CALL_TIMEOUT_MS).toBe(300_000);
  });

  it('leaves forecast_lab_run alone: its experiment commands carry their own, longer timeouts', async () => {
    const slow = {
      name: 'forecast_lab_run',
      invoke: () => new Promise<string>((resolve) => setTimeout(() => resolve('{"ok":true}'), 300)),
      lc_namespace: [],
      schema: {},
    } as unknown as import('@langchain/core/tools').StructuredToolInterface;
    const executor = new AgentToolExecutor(new Map([['forecast_lab_run', slow]]), undefined, undefined, undefined, {
      toolTimeoutMs: 100,
    });

    const events = await drainEvents(executor.executeTool('forecast_lab_run', { action: 'list-mutators' }, makeCtx()));

    expect(events.some((e) => e.type === 'tool_end')).toBe(true);
  });
});

it('refuses web dispatch on offline runs even with a custom tool', async () => {
  const calls = mock(async () => 'web result');
  const tool = new DynamicStructuredTool({
    name: 'web_search', description: 'web fixture', schema: z.object({ query: z.string() }), func: calls,
  });
  const executor = new AgentToolExecutor(new Map([['web_search', tool]]));
  const events = await drainEvents(executor.executeTool('web_search', { query: 'ABC' }, createRunContext('offline only')));
  expect(calls).not.toHaveBeenCalled();
  expect(events.some(event => event.type === 'tool_error')).toBe(true);
});

it('requires a new approval for every deletion and binds the approved file version', async () => {
  const { MemoryManager } = await import('../memory/index.js');
  const { memoryUpdateTool } = await import('../tools/memory/memory-update.js');
  const remove = mock(async (..._args: unknown[]) => true);
  const spy = spyOn(MemoryManager, 'get').mockResolvedValue({
    previewFile: async () => ({ path: 'MEMORY.md', version: 'v1' }), deleteMemory: remove,
  } as never);
  try {
    let count = 0;
    const executor = new AgentToolExecutor(new Map([['memory_update', memoryUpdateTool]]), undefined,
      async ({ args }) => {
        expect(args.path).toBe('delete MEMORY.md');
        return ++count === 1 ? 'allow-session' : 'deny';
      });
    const ctx = makeCtx();
    for (const old_text of ['first', 'second']) {
      await drainEvents(executor.executeTool('memory_update', { action: 'delete', old_text }, ctx));
    }
    expect(count).toBe(2);
    expect(remove).toHaveBeenCalledTimes(1);
    expect(remove.mock.calls[0]).toEqual(['MEMORY.md', 'first', 'v1']);
  } finally {
    spy.mockRestore();
  }
});
