import { AgentRunnerController } from '../controllers/agent-runner.js';
import { InMemoryChatHistory } from '../utils/in-memory-chat-history.js';
import { isJustOkToken } from './heartbeat/suppression.js';
import type { AgentEvent, ApprovalDecision } from '../agent/types.js';
import type { GroupContext } from '../agent/prompts.js';

type EventForwarder = {
  forward(event: AgentEvent): Promise<void>;
  setHandler(handler: ((event: AgentEvent) => void | Promise<void>) | undefined): Promise<void>;
  clearHandler(): void;
};

type SessionState = {
  controller: AgentRunnerController;
  inMemoryChatHistory: InMemoryChatHistory;
  tail: Promise<void>;
  pending: number;
  eventForwarder: EventForwarder;
};

type SessionEntry =
  | { kind: 'active'; session: SessionState }
  | { kind: 'test-placeholder' };

/**
 * Gateway (WhatsApp) messages come from remote senders, so tools that touch the
 * local filesystem, drive a browser, or rewrite the heartbeat checklist are not
 * exposed. Approval prompts have no interactive user here, so they auto-deny
 * instead of hanging the run.
 */
export const GATEWAY_EXCLUDED_TOOLS = ['read_file', 'write_file', 'edit_file', 'browser', 'heartbeat'] as const;
export const denyToolApproval = async (): Promise<ApprovalDecision> => 'deny';

/** Maximum number of concurrent sessions to keep in memory. LRU eviction on overflow. */
const MAX_SESSIONS = 50;

const sessions = new Map<string, SessionEntry>();

function setBoundedSessionEntry(sessionKey: string, entry: SessionEntry): void {
  if (sessions.has(sessionKey)) {
    sessions.delete(sessionKey);
  }
  sessions.set(sessionKey, entry);
  trimSessions(sessionKey);
}

function trimSessions(protectedKey?: string): void {
  if (sessions.size <= MAX_SESSIONS) return;
  for (const [key, entry] of sessions) {
    if (key === protectedKey || (entry.kind === 'active' && entry.session.pending)) continue;
    sessions.delete(key);
    if (sessions.size <= MAX_SESSIONS) break;
  }
}

function setBoundedSession(sessionKey: string, session: SessionState): void {
  setBoundedSessionEntry(sessionKey, { kind: 'active', session });
}

/** Exposed for observability and testing only. */
export function getSessionCount(): number {
  return sessions.size;
}

/** @internal Test-only: inject a fake session entry to drive eviction tests. */
export function _addSessionForTest(key: string): void {
  setBoundedSessionEntry(key, { kind: 'test-placeholder' });
}

/** @internal Test-only: inspect session-key membership without exposing the Map. */
export function _hasSessionForTest(key: string): boolean {
  return sessions.has(key);
}

/** @internal Test-only: clear all sessions for test isolation. */
export function _clearSessionsForTest(): void {
  sessions.clear();
}

/** @internal Test-only: expose MAX_SESSIONS for assertions. */
export { MAX_SESSIONS };

export class BufferedEventForwarder implements EventForwarder {
  private handler: ((event: AgentEvent) => void | Promise<void>) | undefined;
  private bufferedEvents: AgentEvent[] = [];
  private hasAttachedHandler = false;

  async forward(event: AgentEvent): Promise<void> {
    if (this.handler) {
      await this.handler(event);
      return;
    }

    if (!this.hasAttachedHandler) {
      this.bufferedEvents.push(event);
    }
  }

  async setHandler(handler: ((event: AgentEvent) => void | Promise<void>) | undefined): Promise<void> {
    this.hasAttachedHandler = true;
    this.handler = handler;

    if (!handler) {
      this.bufferedEvents = [];
      return;
    }

    const bufferedEvents = this.bufferedEvents;
    this.bufferedEvents = [];
    for (const event of bufferedEvents) {
      await handler(event);
    }
  }

  clearHandler(): void {
    this.handler = undefined;
    this.bufferedEvents = [];
  }
}

function getSession(sessionKey: string, model: string, modelProvider: string): SessionState {
  const existing = sessions.get(sessionKey);
  if (existing?.kind === 'active') {
    sessions.delete(sessionKey);
    sessions.set(sessionKey, existing);
    return existing.session;
  }

  const inMemoryChatHistory = new InMemoryChatHistory(model);
  const eventForwarder = new BufferedEventForwarder();
  const controller = new AgentRunnerController(
    // Persistent memory belongs to the local operator. Remote peers keep only per-session context.
    { model, modelProvider, memoryEnabled: false, excludeTools: GATEWAY_EXCLUDED_TOOLS },
    inMemoryChatHistory,
    undefined,
    { onEvent: (event) => eventForwarder.forward(event), requestToolApproval: denyToolApproval },
  );

  const created: SessionState = {
    controller,
    inMemoryChatHistory,
    pending: 0,
    tail: Promise.resolve(),
    eventForwarder,
  };
  setBoundedSession(sessionKey, created);
  return created;
}

export type AgentRunRequest = {
  sessionKey: string;
  query: string;
  model: string;
  modelProvider: string;
  maxIterations?: number;
  signal?: AbortSignal;
  onEvent?: (event: AgentEvent) => void | Promise<void>;
  isHeartbeat?: boolean;
  channel?: string;
  groupContext?: GroupContext;
};

export async function runAgentForMessage(req: AgentRunRequest): Promise<string> {
  const session = getSession(req.sessionKey, req.model, req.modelProvider);
  let finalAnswer = '';

  const run = async () => {
    session.controller.setModel(req.model, req.modelProvider);
    session.controller.setRunOptions({
      maxIterations: req.maxIterations,
      channel: req.channel,
      groupContext: req.groupContext,
    });

    const abort = () => session.controller.cancelExecution();
    if (req.signal?.aborted) {
      session.eventForwarder.clearHandler();
      return;
    }
    req.signal?.addEventListener('abort', abort, { once: true });

    try {
      await session.eventForwarder.setHandler(req.onEvent);
      const result = await session.controller.runQuery(req.query);
      if (result?.answer) {
        finalAnswer = result.answer;
      }

      // Prune HEARTBEAT_OK turns to avoid context pollution.
      if (req.isHeartbeat && isJustOkToken(finalAnswer)) {
        session.inMemoryChatHistory.pruneLastTurn();
      }
    } finally {
      session.controller.loadHistory([]);
      session.inMemoryChatHistory.trimToRecentTurns();
      session.eventForwarder.clearHandler();
      req.signal?.removeEventListener('abort', abort);
    }
  };

  // Serialize per-session turns while allowing cross-session concurrency.
  session.pending++;
  session.tail = session.tail.then(run, run).finally(() => {
    session.pending--;
    trimSessions();
  });
  await session.tail;
  return finalAnswer;
}
