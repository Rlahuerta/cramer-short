import { withSearchPolicy } from '../tools/search/policy.js';
import { AIMessage } from '@langchain/core/messages';
import { StructuredToolInterface } from '@langchain/core/tools';
import { resolve, sep } from 'node:path';
import { createProgressChannel } from '../utils/progress-channel.js';
import { loadCacheFromDisk, saveCacheToDisk } from '../utils/cross-session-cache.js';
import { getExperimentsDir } from '../utils/paths.js';
import { getSetting } from '../utils/config.js';
import { assertAssetConsistency, resolveAssetIntent } from '../tools/finance/asset-resolver.js';
import { resolveForecastToolTicker } from './query-router/forecast-ticker.js';
import type {
  ApprovalDecision,
  ToolApprovalEvent,
  ToolDeniedEvent,
  ToolEndEvent,
  ToolErrorEvent,
  ToolLimitEvent,
  ToolProgressEvent,
  ToolStartEvent,
} from './types.js';
import type { RunContext } from './run-context.js';
import { hasErrorLikeToolResult } from './query-router/types.js';

type ToolExecutionEvent =
  | ToolStartEvent
  | ToolProgressEvent
  | ToolEndEvent
  | ToolErrorEvent
  | ToolApprovalEvent
  | ToolDeniedEvent
  | ToolLimitEvent;

const TOOLS_REQUIRING_APPROVAL = ['write_file', 'edit_file'] as const;
/** Tools whose listed `action` values mutate persistent state and need approval. */
const ACTIONS_REQUIRING_APPROVAL: Record<string, readonly string[]> = {
  heartbeat: ['update'],
  memory_update: ['delete', 'edit', 'forget_insights'],
  forecast_lab_run: ['promote-approved', 'reset-live'],
};
/**
 * Pure data-fetch/compute tools whose results may be cached in-session and on
 * disk. Allowlist (not denylist) so new stateful or side-effecting tools
 * (memory, filesystem, heartbeat, forecast-lab, browser) are never cached.
 */
const CACHEABLE_TOOLS = new Set([
  'financial_search', 'get_financials', 'get_market_data', 'get_robinhood_quote',
  'get_robinhood_fundamentals', 'read_filings', 'stock_screener', 'portfolio_risk',
  'wacc_inputs', 'polymarket_search', 'polymarket_forecast', 'forecast_arbitrator',
  'price_distribution_chart', 'markov_distribution', 'bitmex_market', 'social_sentiment',
  'trump_pressure_index', 'geopolitics_search', 'get_fixed_income', 'get_options_chain',
  'get_earnings_transcript', 'get_onchain_crypto', 'web_fetch', 'web_search', 'x_search',
  'dcf_valuation', 'reverse_dcf', 'rim_valuation',
]);
const FORECAST_LAB_GUARDED_TOOLS = new Set(['write_file', 'edit_file', 'create_file']);
// Forecast tools whose ticker must stay consistent with the query's resolved
// asset intent (defense-in-depth behind the pre-execution ticker normalizer).
const ASSET_CONSISTENCY_GUARDED_TOOLS = new Set([
  'markov_distribution', 'polymarket_forecast', 'forecast_arbitrator',
]);

/** Max entries in the in-session request result cache. LRU eviction on overflow. */
export const REQUEST_CACHE_MAX_SIZE = 256;
/** Max tracked entries in the in-flight request registry. */
export const PENDING_REQUESTS_MAX_SIZE = 64;
/**
 * Backstop for a tool call that never settles, so one stalled tool can't hang a run. Model-routed tools
 * (get_financials, get_market_data, read_filings) make model calls with "max" thinking, so 120 s could cut a slow
 * but healthy call; 300 s still ends a true stall well inside the capture service's 30-minute limit.
 */
export const TOOL_CALL_TIMEOUT_MS = 300_000;
/** Forecast-lab runs experiment commands with their own per-command timeouts of up to 8 minutes. */
const UNTIMED_TOOLS = new Set(['forecast_lab_run']);

export interface AgentToolExecutorLimits {
  requestCacheMaxSize?: number;
  pendingRequestsMaxSize?: number;
  /** Max tool calls from one batch running at once; 0 or unset = unlimited. */
  parallelToolLimit?: number;
  /** Per-call timeout; defaults to TOOL_CALL_TIMEOUT_MS. */
  toolTimeoutMs?: number;
}

/** Rejects when `promise` has not settled within `ms`. The tool itself keeps running; this only stops the wait. */
function withToolTimeout<T>(promise: Promise<T>, ms: number, toolName: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Tool '${toolName}' timed out after ${ms / 1000}s`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function setBoundedLru<K, V>(map: Map<K, V>, key: K, value: V, maxSize: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxSize) {
    const oldest = map.keys().next();
    if (!oldest.done) map.delete(oldest.value);
  }
  map.set(key, value);
}

function getAndRefreshLru<K, V>(map: Map<K, V>, key: K): V | undefined {
  const value = map.get(key);
  if (value !== undefined) {
    map.delete(key);
    map.set(key, value);
  }
  return value;
}

function tryAdmitPendingRequest<K, V>(map: Map<K, V>, key: K, value: V, maxSize: number): boolean {
  if (map.has(key)) return false;
  if (map.size >= maxSize) return false;
  map.set(key, value);
  return true;
}

function isInsideForecastLabExperiments(path: string): boolean {
  const experimentsRoot = resolve(getExperimentsDir());
  const resolved = resolve(path);
  return resolved === experimentsRoot || resolved.startsWith(experimentsRoot + sep);
}

/**
 * Executes tool calls and emits streaming tool lifecycle events.
 */
export class AgentToolExecutor {
  private readonly memoryApprovals = new WeakMap<object, object>();
  private readonly sessionApprovedTools: Set<string>;
  private readonly requestCacheMaxSize: number;
  private readonly pendingRequestsMaxSize: number;
  private readonly parallelToolLimit: number;
  private readonly toolTimeoutMs: number;

  /**
   * In-session request cache keyed on `toolName:stableJsonArgs`.
   * Eliminates redundant API calls when the same ticker/query appears multiple
   * times in a complex compound query (e.g. "compare NVDA vs AMD" may trigger
   * two independent financial_search calls for the same ticker).
   *
   * Bounded to REQUEST_CACHE_MAX_SIZE entries; least-recently-used entry is
   * evicted on overflow.
   * Only tools in CACHEABLE_TOOLS are cached; error-like results never are.
   */
  private readonly requestCache = new Map<string, string>();

  /**
   * In-flight request registry keyed on `toolName:stableJsonArgs`.
   * When identical cacheable tool calls are dispatched in parallel (before any
   * one of them resolves), subsequent callers attach to the existing Promise
   * instead of firing a redundant API request.
   *
   * Each entry is removed once the originating call settles (success or error)
   * and the result is promoted to `requestCache` on success.
   * Tracks at most PENDING_REQUESTS_MAX_SIZE entries using admission control,
   * not LRU eviction. Once full, new unique in-flight requests still run but
   * are intentionally untracked (degraded dedupe for those new keys); active
   * promises are never evicted or reordered, so already-tracked duplicates
   * remain deduplicated until the originating call settles.
   */
  private readonly pendingRequests = new Map<string, Promise<string>>();

  constructor(
    private readonly toolMap: Map<string, StructuredToolInterface>,
    private readonly signal?: AbortSignal,
    private readonly requestToolApproval?: (request: {
      tool: string;
      args: Record<string, unknown>;
    }) => Promise<ApprovalDecision>,
    sessionApprovedTools?: Set<string>,
    limits: AgentToolExecutorLimits = {},
  ) {
    this.sessionApprovedTools = sessionApprovedTools ?? new Set();
    this.requestCacheMaxSize = limits.requestCacheMaxSize ?? REQUEST_CACHE_MAX_SIZE;
    this.pendingRequestsMaxSize = limits.pendingRequestsMaxSize ?? PENDING_REQUESTS_MAX_SIZE;
    this.parallelToolLimit = limits.parallelToolLimit ?? 0;
    this.toolTimeoutMs = limits.toolTimeoutMs ?? TOOL_CALL_TIMEOUT_MS;

    // Pre-populate in-session cache from disk (fire-and-forget)
    loadCacheFromDisk().then((diskCache) => {
      for (const [k, v] of diskCache) {
        const cacheable = CACHEABLE_TOOLS.has(k.slice(0, k.indexOf(':'))) && !hasErrorLikeToolResult(v);
        if (cacheable && !this.requestCache.has(k)) setBoundedLru(this.requestCache, k, v, this.requestCacheMaxSize);
      }
    }).catch((err) => {
      // Auto-store failures are logged but don't block agent execution
      console.warn('[tool-executor] auto-store failed:', err);
    });
  }

  async *executeAll(
    response: AIMessage,
    ctx: RunContext
  ): AsyncGenerator<ToolExecutionEvent, void> {
    // Pre-filter: deduplicate skill calls before deciding on parallel vs sequential
    const toolCalls = (response.tool_calls ?? []).filter((tc) => {
      if (tc.name === 'skill') {
        const skillName = tc.args.skill as string;
        if (ctx.scratchpad.hasExecutedSkill(skillName, tc.args)) return false;
      }
      return true;
    });

    if (toolCalls.length === 0) return;

    // Single tool: simple sequential path, no overhead
    if (toolCalls.length === 1) {
      yield* this.executeSingle(toolCalls[0].name, toolCalls[0].args as Record<string, unknown>, ctx);
      return;
    }

    // Multiple tools: run all concurrently and merge their event streams.
    // JavaScript is single-threaded so there are no data races on the scratchpad,
    // but the HTTP calls overlap — a batch of 3 web searches takes ~1× latency
    // instead of ~3×.
    //
    // Events are forwarded as they arrive; tool_start fires immediately for each
    // tool so the TUI shows all tools activating at once, then each tool_end/error
    // arrives as its HTTP response lands.
    type QueueItem =
      | { done: true }
      | { done: false; event: ToolExecutionEvent };

    // Ask every approval before any call starts: approvers handle one request
    // at a time, an allow-session answer covers later calls in the batch, and a
    // denial runs nothing (the agent ends the run on it).
    for (const tc of toolCalls) {
      const args = tc.args as Record<string, unknown>;
      if (this.isForecastLabBlocked(ctx, tc.name, args)) continue; // rejected in executeSingle without asking
      if (!(yield* this.approve(tc.name, args))) return;
    }
    const lanes = toolCalls.map((tc) => this.executeSingle(tc.name, tc.args as Record<string, unknown>, ctx, true));

    const queue: QueueItem[] = [];
    // Each worker drains lanes one after another, so at most `workers` run at once.
    const workers = this.parallelToolLimit > 0 ? Math.min(this.parallelToolLimit, lanes.length) : lanes.length;
    let pending = workers;
    let nextLane = 0;

    const notifyWaiter = { fn: null as (() => void) | null };

    const push = (item: QueueItem) => {
      queue.push(item);
      notifyWaiter.fn?.();
      notifyWaiter.fn = null;
    };

    for (let w = 0; w < workers; w++) {
      (async () => {
        try {
          while (nextLane < lanes.length) {
            const lane = nextLane++;
            try {
              for await (const event of lanes[lane]) {
                push({ done: false, event });
              }
            } catch (error) {
              // A throw outside executeSingle's own try would otherwise be an unhandled rejection.
              const message = error instanceof Error ? error.message : String(error);
              push({ done: false, event: { type: 'tool_error', tool: toolCalls[lane].name, error: message } });
            }
          }
        } finally {
          if (--pending === 0) push({ done: true });
        }
      })();
    }

    // Drain the merged event queue until all tools finish
    while (true) {
      while (queue.length > 0) {
        const item = queue.shift()!;
        if (item.done) return;
        yield item.event;
      }
      // Queue is empty and some tools are still running — wait for the next push
      await new Promise<void>((resolve) => {
        notifyWaiter.fn = resolve;
        // Re-check: items may have been pushed between the while-check and here
        if (queue.length > 0) {
          notifyWaiter.fn = null;
          resolve();
        }
      });
    }
  }

  async *executeTool(
    toolName: string,
    toolArgs: Record<string, unknown>,
    ctx: RunContext,
  ): AsyncGenerator<ToolExecutionEvent, void> {
    yield* this.executeSingle(toolName, toolArgs, ctx);
  }

  private async *executeSingle(
    toolName: string,
    toolArgs: Record<string, unknown>,
    ctx: RunContext,
    preApproved = false,
  ): AsyncGenerator<ToolExecutionEvent, void> {
    // Auto-correct a forecast tool's ticker to the query's resolved asset BEFORE
    // anything else runs. executeSingle is the single choke point every call path
    // flows through — model calls (executeAll) and forced/pre-executed calls
    // (executeTool) — so a stray ticker (e.g. "PLAN") can never reach the tool
    // and exhaust the iteration budget, regardless of which path emitted it.
    if (ASSET_CONSISTENCY_GUARDED_TOOLS.has(toolName) && ctx.query && typeof toolArgs.ticker === 'string') {
      const canonical = resolveForecastToolTicker(ctx.query, toolName, ctx.followUp);
      if (canonical && toolArgs.ticker.toUpperCase() !== canonical.toUpperCase()) {
        toolArgs = { ...toolArgs, ticker: canonical };
      }
    }

    const toolQuery = this.extractQueryFromArgs(toolArgs);

    if (ctx.forecastLabGuard && this.isForecastLabBlocked(ctx, toolName, toolArgs)) {
      const profileLabel = ctx.forecastLabGuard.recommendedProfileId
        ? ` for profile "${ctx.forecastLabGuard.recommendedProfileId}"`
        : '';
      const error =
        `Forecast-lab routed improvement queries${profileLabel} cannot write tracked source files directly. ` +
        `Write artifacts only under .cramer-short/experiments/ or use the bounded forecast-lab runner instead.`;
      yield { type: 'tool_error', tool: toolName, error };
      ctx.scratchpad.recordToolCall(toolName, toolQuery);
      ctx.scratchpad.addToolResult(toolName, toolArgs, error);
      return;
    }

    if (
      ASSET_CONSISTENCY_GUARDED_TOOLS.has(toolName)
      && typeof toolArgs.ticker === 'string'
      && ctx.query
    ) {
      try {
        assertAssetConsistency(resolveAssetIntent(ctx.query), toolName, toolArgs.ticker);
      } catch (err) {
        const error = err instanceof Error ? err.message : String(err);
        yield { type: 'tool_error', tool: toolName, error };
        ctx.scratchpad.recordToolCall(toolName, toolQuery);
        ctx.scratchpad.addToolResult(toolName, toolArgs, error);
        return;
      }
    }

    if (!preApproved && !(yield* this.approve(toolName, toolArgs))) return;

    const limitCheck = ctx.scratchpad.canCallTool(toolName, toolQuery);

    if (limitCheck.warning) {
      yield {
        type: 'tool_limit',
        tool: toolName,
        warning: limitCheck.warning,
        blocked: false,
      };
    }

    yield { type: 'tool_start', tool: toolName, args: toolArgs };

    const toolStartTime = Date.now();

    // Declared before try so the catch block can clean up a pending entry on error.
    let cacheKey: string | null = null;
    let trackedPendingPromise: Promise<string> | null = null;

    try {
      if (ctx.searchPolicy?.offline && ['web_search', 'web_fetch', 'browser', 'x_search'].includes(toolName)) {
        throw new Error('Web access disabled for this request');
      }
      const tool = this.toolMap.get(toolName);
      if (!tool) {
        throw new Error(`Tool '${toolName}' not found`);
      }

      // --- In-session request cache (allowlisted pure data-fetch tools only) ---
      cacheKey = CACHEABLE_TOOLS.has(toolName)
        ? `${toolName}:${JSON.stringify(Object.fromEntries(Object.entries(toolArgs).sort()))}`
        : null;

      const cached = cacheKey ? getAndRefreshLru(this.requestCache, cacheKey) : undefined;
      if (cacheKey && cached !== undefined) {
        yield { type: 'tool_end', tool: toolName, args: toolArgs, result: cached, duration: 0 };
        ctx.scratchpad.recordToolCall(toolName, toolQuery);
        ctx.scratchpad.addToolResult(toolName, toolArgs, cached);
        return;
      }

      // --- Pre-dispatch deduplication ---
      // If an identical cacheable request is already in-flight (dispatched in
      // the same parallel batch), attach to its Promise instead of firing a
      // second API call. The originating call owns the channel and channel
      // draining; we just wait for the shared result.
      const pending = cacheKey ? this.pendingRequests.get(cacheKey) : undefined;
      if (cacheKey && pending) {
        const result = await pending;
        yield { type: 'tool_end', tool: toolName, args: toolArgs, result, duration: 0 };
        ctx.scratchpad.recordToolCall(toolName, toolQuery);
        ctx.scratchpad.addToolResult(toolName, toolArgs, result);
        return;
      }

      // Create a progress channel so subagent tools can stream status updates
      const channel = createProgressChannel();
      const memoryPreview = this.memoryApprovals.get(toolArgs);
      this.memoryApprovals.delete(toolArgs);
      const config = {
        metadata: { onProgress: channel.emit, memoryPreview },
        ...(this.signal ? { signal: this.signal } : {}),
      };

      // Launch tool invocation -- closes the channel when it settles and
      // converts the raw result to string immediately so the shared Promise
      // stored in pendingRequests is always Promise<string>.
      const invocation = ctx.searchPolicy
        ? withSearchPolicy(ctx.searchPolicy, () => tool.invoke(toolArgs, config))
        : tool.invoke(toolArgs, config);
      const resultPromise: Promise<string> = (
        UNTIMED_TOOLS.has(toolName) ? invocation : withToolTimeout(invocation, this.toolTimeoutMs, toolName)
      ).then(
        (raw) => {
          channel.close();
          return typeof raw === 'string' ? raw : JSON.stringify(raw);
        },
        (err) => {
          channel.close();
          throw err;
        }
      );

      // Register before awaiting so any parallel call with the same key can
      // attach to this Promise rather than firing a duplicate API request.
      if (cacheKey) {
        trackedPendingPromise = tryAdmitPendingRequest(
          this.pendingRequests,
          cacheKey,
          resultPromise,
          this.pendingRequestsMaxSize,
        )
          ? resultPromise
          : null;
      }

      // Drain progress events in real-time as the tool executes
      for await (const message of channel) {
        yield { type: 'tool_progress', tool: toolName, message } as ToolProgressEvent;
      }

      // Tool has finished -- collect the result
      const result = await resultPromise;
      const duration = Date.now() - toolStartTime;

      // Promote from in-flight registry to completed cache
      if (cacheKey) {
        if (trackedPendingPromise && this.pendingRequests.get(cacheKey) === trackedPendingPromise) {
          this.pendingRequests.delete(cacheKey);
        }
        if (!hasErrorLikeToolResult(result)) {
          setBoundedLru(this.requestCache, cacheKey, result, this.requestCacheMaxSize);
          const ttlMs = getSetting('cacheTtlMs', 900000);
          saveCacheToDisk(cacheKey, result, toolName, ttlMs);
        }
      }

      yield { type: 'tool_end', tool: toolName, args: toolArgs, result, duration };

      // Record the tool call for limit tracking
      ctx.scratchpad.recordToolCall(toolName, toolQuery);

      // Add full tool result to scratchpad (Anthropic-style: no inline summarization)
      ctx.scratchpad.addToolResult(toolName, toolArgs, result);
    } catch (error) {
      // Remove from in-flight registry so subsequent calls can retry rather
      // than attaching to a permanently-failed Promise.
      if (cacheKey && trackedPendingPromise && this.pendingRequests.get(cacheKey) === trackedPendingPromise) {
        this.pendingRequests.delete(cacheKey);
      }

      const errorMessage = error instanceof Error ? error.message : String(error);
      yield { type: 'tool_error', tool: toolName, error: errorMessage };

      // Still record the call even on error (counts toward limit)
      ctx.scratchpad.recordToolCall(toolName, toolQuery);

      // Add error to scratchpad
      ctx.scratchpad.addToolResult(toolName, toolArgs, `Error: ${errorMessage}`);
    }
  }

  private extractQueryFromArgs(args: Record<string, unknown>): string | undefined {
    const queryKeys = ['query', 'search', 'question', 'q', 'text', 'input'];

    for (const key of queryKeys) {
      if (typeof args[key] === 'string') {
        return args[key] as string;
      }
    }

    return undefined;
  }

  /** Asks for approval when the call needs it; false (after a tool_denied event) when denied. */
  private async *approve(
    toolName: string,
    toolArgs: Record<string, unknown>,
  ): AsyncGenerator<ToolExecutionEvent, boolean> {
    if (!this.requiresApproval(toolName, toolArgs) || (toolName !== 'memory_update' && this.sessionApprovedTools.has(toolName))) return true;
    let preview;
    if (toolName === 'memory_update') {
      if (!this.toolMap.has(toolName)) return false;
      try {
        const { previewMemoryChange } = await import('../tools/memory/memory-update.js');
        preview = await previewMemoryChange(toolArgs);
      } catch (error) {
        yield { type: 'tool_error', tool: toolName, error: String(error) };
        return false;
      }
    }
    const decision = (await this.requestToolApproval?.({ tool: toolName, args: preview ?? toolArgs })) ?? 'deny';
    yield { type: 'tool_approval', tool: toolName, args: toolArgs, approved: decision };
    if (decision === 'deny') {
      yield { type: 'tool_denied', tool: toolName, args: toolArgs };
      return false;
    }
    if (preview) this.memoryApprovals.set(toolArgs, preview);
    if (decision === 'allow-session' && toolName !== 'memory_update') {
      const isFileTool = (TOOLS_REQUIRING_APPROVAL as readonly string[]).includes(toolName);
      for (const name of isFileTool ? TOOLS_REQUIRING_APPROVAL : [toolName]) {
        this.sessionApprovedTools.add(name);
      }
    }
    return true;
  }

  /** Forecast-lab routed runs may only write under .cramer-short/experiments/. */
  private isForecastLabBlocked(ctx: RunContext, toolName: string, toolArgs: Record<string, unknown>): boolean {
    if (!ctx.forecastLabGuard || !FORECAST_LAB_GUARDED_TOOLS.has(toolName)) return false;
    const toolPath = typeof toolArgs.path === 'string' ? toolArgs.path : null;
    return !toolPath || !isInsideForecastLabExperiments(toolPath);
  }

  private requiresApproval(toolName: string, args: Record<string, unknown>): boolean {
    if ((TOOLS_REQUIRING_APPROVAL as readonly string[]).includes(toolName)) return true;
    const action = typeof args.action === 'string' ? args.action : '';
    return ACTIONS_REQUIRING_APPROVAL[toolName]?.includes(action) ?? false;
  }
}
