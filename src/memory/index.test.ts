/**
 * Tests for financial context auto-load at startup.
 *
 * Covers:
 *  - MemoryStore.loadSessionContext includes FINANCE.md as a candidate
 *  - MemoryManager.loadSessionContext appends Recent Financial Context section
 *    from SQL insights and respects the token budget
 */

import { FIXED_TEST_DATE, FIXED_TEST_NOW_MS, deterministicRandom, nextTestId } from '@/utils/test-determinism.js';
import { describe, it, expect, beforeEach, afterEach, setSystemTime } from 'bun:test';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { MemoryStore } from './store.js';
import { MemoryDatabase } from './database.js';
import { MemoryManager } from './index.js';
import { MS_PER_DAY } from '../utils/time.js';

function resetMemoryManagerSingleton(): void {
  const statics = MemoryManager as unknown as { instance: unknown; init: unknown };
  statics.instance = null;
  statics.init = null;
}

beforeEach(() => {
  setSystemTime(FIXED_TEST_DATE);
});

afterEach(() => {
  setSystemTime();
});

// ---------------------------------------------------------------------------
// MemoryStore — FINANCE.md auto-load
// ---------------------------------------------------------------------------

describe('MemoryStore.loadSessionContext — FINANCE.md', () => {
  let baseDir: string;
  let memDir: string;
  let store: MemoryStore;

  beforeEach(async () => {
    baseDir = await mkdtemp(join(tmpdir(), 'dexter-store-test-'));
    memDir = join(baseDir, 'memory');
    await mkdir(memDir, { recursive: true });
    store = new MemoryStore(baseDir);
  });

  afterEach(async () => {
    await rm(baseDir, { recursive: true, force: true });
  });

  it('loads FINANCE.md when present', async () => {
    await writeFile(join(memDir, 'FINANCE.md'), '## Ticker Routing\n- VWS.CO: FMP premium-only, use web_search');
    const ctx = await store.loadSessionContext(10_000);
    expect(ctx.filesLoaded).toContain('FINANCE.md');
    expect(ctx.text).toContain('VWS.CO');
  });

  it('loads FINANCE.md alongside MEMORY.md when both exist', async () => {
    await writeFile(join(memDir, 'MEMORY.md'), 'User prefers low-risk investments.');
    await writeFile(join(memDir, 'FINANCE.md'), '## Routing\n- AAPL: FMP ok');
    const ctx = await store.loadSessionContext(10_000);
    expect(ctx.filesLoaded).toContain('MEMORY.md');
    expect(ctx.filesLoaded).toContain('FINANCE.md');
    expect(ctx.text).toContain('low-risk');
    expect(ctx.text).toContain('AAPL');
  });

  it('does not throw when FINANCE.md is absent', async () => {
    // No FINANCE.md written — just ensure no error and file not in list
    const ctx = await store.loadSessionContext(10_000);
    expect(ctx.filesLoaded).not.toContain('FINANCE.md');
  });

  it('skips FINANCE.md when budget is too tight for any file', async () => {
    // Both files are larger than the minimal budget
    const bigContent = 'x'.repeat(3000); // ~750 tokens
    await writeFile(join(memDir, 'MEMORY.md'), bigContent);
    await writeFile(join(memDir, 'FINANCE.md'), bigContent);
    // Budget too small for either file
    const ctx = await store.loadSessionContext(10);
    expect(ctx.filesLoaded).not.toContain('MEMORY.md');
    expect(ctx.filesLoaded).not.toContain('FINANCE.md');
    expect(ctx.tokenEstimate).toBe(0);
  });

  it('includes a truncated head of an oversized MEMORY.md within the budget', async () => {
    await writeFile(join(memDir, 'MEMORY.md'), 'A'.repeat(4000));
    const ctx = await store.loadSessionContext(300);
    expect(ctx.filesLoaded).toContain('MEMORY.md');
    expect(ctx.text).toContain('### MEMORY.md');
    expect(ctx.text).toContain('[truncated]');
    expect(ctx.tokenEstimate).toBeLessThanOrEqual(300);
  });
});

// ---------------------------------------------------------------------------
// MemoryDatabase.loadRecentInsights — used by MemoryManager for auto-load
// ---------------------------------------------------------------------------

describe('MemoryDatabase.loadRecentInsights', () => {
  let dbPath: string;
  let db: MemoryDatabase;

  beforeEach(async () => {
    dbPath = join(await mkdtemp(join(tmpdir(), 'dexter-db-test-')), 'memory.sqlite');
    db = await MemoryDatabase.create(dbPath);
  });

  afterEach(async () => {
    db?.close();
    await rm(dirname(dbPath), { recursive: true, force: true });
  });

  it('returns an empty array when no insights exist', () => {
    const rows = db.loadRecentInsights(10);
    expect(rows).toEqual([]);
  });

  it('returns inserted insights ordered by updated_at desc', () => {
    db.upsertInsight({ ticker: 'AAPL', tags: '[]', content: 'Apple insight', contentHash: 'h1' });
    setSystemTime(new Date(FIXED_TEST_NOW_MS + 1));
    db.upsertInsight({ ticker: 'MSFT', tags: '[]', content: 'Microsoft insight', contentHash: 'h2' });
    const rows = db.loadRecentInsights(10);
    expect(rows.length).toBe(2);
    // Newest upsert (MSFT) should come first
    expect(rows[0].ticker).toBe('MSFT');
    expect(rows[1].ticker).toBe('AAPL');
  });

  it('respects the limit parameter', () => {
    for (let i = 0; i < 15; i++) {
      db.upsertInsight({ ticker: `T${i}`, tags: '[]', content: `insight ${i}`, contentHash: `h${i}` });
    }
    const rows = db.loadRecentInsights(5);
    expect(rows.length).toBe(5);
  });

  it('exposes ticker and content fields', () => {
    db.upsertInsight({ ticker: 'VWS.CO', tags: '["routing:fmp-premium"]', content: 'Vestas premium-only', contentHash: 'vh1', routing: 'fmp-premium' });
    const rows = db.loadRecentInsights(1);
    expect(rows[0].ticker).toBe('VWS.CO');
    expect(rows[0].content).toBe('Vestas premium-only');
    expect(rows[0].routing).toBe('fmp-premium');
  });
});

// ---------------------------------------------------------------------------
// MemoryManager.get — async singleton race
// ---------------------------------------------------------------------------

describe('MemoryManager.get — singleton concurrency', () => {
  let baseDir: string;
  let originalCwd: string;

  beforeEach(async () => {
    originalCwd = process.cwd();
    baseDir = await mkdtemp(join(tmpdir(), 'dexter-mm-'));
    process.chdir(baseDir);
    resetMemoryManagerSingleton();
  });

  afterEach(async () => {
    resetMemoryManagerSingleton();
    process.chdir(originalCwd);
    await rm(baseDir, { recursive: true, force: true });
  });

  it('returns a single shared instance for concurrent first calls', async () => {
    const managers = await Promise.all(Array.from({ length: 10 }, () => MemoryManager.get()));

    for (const manager of managers) {
      expect(manager).toBe(managers[0]!);
    }
  });
});

// ---------------------------------------------------------------------------
// MemoryManager.loadSessionContext — insight TTL
// ---------------------------------------------------------------------------

describe('MemoryManager.loadSessionContext — insight TTL', () => {
  let baseDir: string;
  let originalCwd: string;

  beforeEach(async () => {
    originalCwd = process.cwd();
    baseDir = await mkdtemp(join(tmpdir(), 'dexter-mm-ttl-'));
    process.chdir(baseDir);
    resetMemoryManagerSingleton();
  });

  afterEach(async () => {
    resetMemoryManagerSingleton();
    process.chdir(originalCwd);
    await rm(baseDir, { recursive: true, force: true });
  });

  it('reads session results by reference and rejects a replaced transcript', async () => {
    const history = join('.cramer-short', 'messages', 'chat_history.json');
    await mkdir(dirname(history), { recursive: true });
    await writeFile(history, JSON.stringify({ messages: [
      { id: 'm1', timestamp: '2026-01-01', userMessage: 'AAPL', agentResponse: 'Appleseed' },
    ] }));
    const manager = Reflect.construct(MemoryManager, [{
      enabled: true, indexSessions: true, embeddingProvider: 'none', chunkTokens: 400, chunkOverlapTokens: 80,
      watchDebounceMs: 1000, maxResults: 6, minScore: 0, textWeight: 1, vectorWeight: 0,
    }]) as MemoryManager;
    const [hit] = await manager.search('Appleseed', { minScore: 0 });
    expect(hit?.path).toStartWith('session:');
    expect(hit?.observedAt).toBe('2026-01-01');
    await expect(manager.get({ path: hit!.path + ':1' })).rejects.toThrow();
    expect((await manager.get({ path: hit!.path })).text).toContain('Appleseed');
    await writeFile(history, JSON.stringify({ messages: [] }));
    await expect(manager.get({ path: hit!.path })).rejects.toThrow(/stale/i);
    manager['indexer']?.stopWatching();
    manager['db']?.close();
  });

  it('keeps forgotten financial excerpts out of rebuilt session indexes', async () => {
    const history = join('.cramer-short', 'messages', 'chat_history.json');
    await mkdir(dirname(history), { recursive: true });
    const text = 'Appleseed private valuation';
    await writeFile(history, JSON.stringify({ messages: [
      { id: 'm1', timestamp: '2026-01-01', userMessage: 'AAPL', agentResponse: text },
      { id: 'm2', timestamp: '2026-01-02', userMessage: 'ABC', agentResponse: 'Keepword' },
    ] }));
    const manager = Reflect.construct(MemoryManager, [{
      enabled: true, indexSessions: true, embeddingProvider: 'none', chunkTokens: 400, chunkOverlapTokens: 80,
      watchDebounceMs: 1000, maxResults: 6, minScore: 0, textWeight: 1, vectorWeight: 0,
    }]) as MemoryManager;
    try {
      await manager.initialize();
      const store = manager.getFinancialStore()!;
      const id = await store.storeInsight({ ticker: 'AAPL', content: text, tags: [] });
      expect(await manager.search('Appleseed')).toHaveLength(1);
      const preview = store.previewDeletion('AAPL', undefined, id);
      store.forget('AAPL', undefined, id, preview.version);
      await manager.sync({ force: true });
      expect(await manager.search('Appleseed')).toHaveLength(0);
      expect(await manager.search('Keepword')).toHaveLength(1);
      expect(await Bun.file(history).text()).toContain(text);
    } finally {
      manager['indexer']?.stopWatching();
      manager['db']?.close();
    }
  });

  it('excludes expired insights and keeps fresh ones', async () => {
    const manager = await MemoryManager.get();
    const financialStore = manager.getFinancialStore();
    expect(financialStore).not.toBeNull();

    setSystemTime(new Date(FIXED_TEST_NOW_MS));
    await financialStore!.storeInsight({ ticker: 'AAPL', tags: [], content: 'Expired analyst note' });

    setSystemTime(new Date(FIXED_TEST_NOW_MS + 61 * MS_PER_DAY));
    await financialStore!.storeInsight({ ticker: 'MSFT', tags: [], content: 'Fresh valuation note' });

    const ctx = await manager.loadSessionContext();

    expect(ctx.text).toContain('Fresh valuation note');
    expect(ctx.text).not.toContain('Expired analyst note');
  });
});

it('disabled manager exposes no files or session context and rejects writes', async () => {
  const manager = Reflect.construct(MemoryManager, [{ enabled: false }]) as MemoryManager;
  const store = manager['store'];
  store.listMemoryFiles = async () => ['private.md'];
  store.loadSessionContext = async () => ({ text: 'private', filesLoaded: [], tokenEstimate: 1 });
  store.appendMemoryFile = async () => {};
  expect(await manager.listFiles()).toEqual([]);
  expect((await manager.loadSessionContext()).text).toBe('');
  await expect(manager.appendLongTermMemory('private')).rejects.toThrow(/disabled/);
});
