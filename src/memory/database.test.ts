import { afterEach, beforeEach, describe, expect, it, setSystemTime } from 'bun:test';
import { mkdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryDatabase } from './database.js';
import type { MemoryChunk } from './types.js';

const TEST_DIR = join(tmpdir(), `cramer-short-memory-database-test-${process.pid}`);
const DB_PATH = join(TEST_DIR, 'index.sqlite');

let db: MemoryDatabase;

function chunk(overrides: Partial<MemoryChunk> = {}): MemoryChunk {
  return {
    filePath: overrides.filePath ?? 'notes/aapl.md',
    startLine: overrides.startLine ?? 1,
    endLine: overrides.endLine ?? 3,
    content: overrides.content ?? 'AAPL operating leverage improved as services margin expanded.',
    contentHash: overrides.contentHash ?? 'chunk-aapl-operating-leverage',
    source: overrides.source ?? 'memory',
  };
}

beforeEach(async () => {
  await rm(TEST_DIR, { recursive: true, force: true });
  await mkdir(TEST_DIR, { recursive: true });
  db = await MemoryDatabase.create(DB_PATH);
});

afterEach(async () => {
  db.close();
  await rm(TEST_DIR, { recursive: true, force: true });
});

describe('MemoryDatabase chunk indexing', () => {
  it('round-trips chunks through keyword search, ordered id loading, and metadata helpers', () => {
    const first = db.upsertChunk({
      chunk: chunk(),
      embedding: null,
      provider: 'local',
      model: 'none',
    });
    const second = db.upsertChunk({
      chunk: chunk({
        filePath: 'notes/nvda.md',
        content: 'NVDA datacenter demand remained strong.',
        contentHash: 'chunk-nvda-demand',
        source: 'sessions',
      }),
      embedding: null,
    });

    const keyword = db.searchKeyword('operating leverage', 5);
    expect(keyword.map((candidate) => candidate.chunkId)).toContain(first.id);

    const loaded = db.loadResultsByIds([second.id, first.id]);
    expect(loaded.map((result) => result.path)).toEqual(['notes/nvda.md', 'notes/aapl.md']);
    expect(loaded[0]?.contentSource).toBe('sessions');
    expect(loaded[1]?.tickers).toContain('AAPL');

    expect(db.listIndexedFiles().sort()).toEqual(['notes/aapl.md', 'notes/nvda.md']);
    expect(db.getChunkTickers([first.id, second.id]).get(second.id)).toContain('NVDA');
  });

  it('skips rewriting an unchanged chunk, so updatedAt is preserved', () => {
    const sessionChunk = chunk({ contentHash: 'chunk-session', source: 'sessions' });
    setSystemTime(new Date('2026-01-01T00:00:00Z'));
    try {
      const first = db.upsertChunk({ chunk: sessionChunk, embedding: null, source: 'sessions' });
      const firstUpdatedAt = db.loadResultsByIds([first.id])[0]!.updatedAt!;

      setSystemTime(new Date('2026-02-01T00:00:00Z'));
      const second = db.upsertChunk({ chunk: sessionChunk, embedding: null, source: 'sessions' });

      expect(second).toEqual({ id: first.id, inserted: false });
      expect(db.loadResultsByIds([first.id])[0]!.updatedAt).toBe(firstUpdatedAt);

      // A second source owns its own occurrence, even for identical text.
      setSystemTime(new Date('2026-03-01T00:00:00Z'));
      const note = db.upsertChunk({ chunk: sessionChunk, embedding: null, source: 'memory' });
      expect(note.id).not.toBe(first.id);
      expect(db.loadResultsByIds([first.id])[0]?.contentSource).toBe('sessions');
      const [row] = db.loadResultsByIds([note.id]);
      expect(row!.contentSource).toBe('memory');
      expect(row!.updatedAt).toBeGreaterThan(firstUpdatedAt);
    } finally {
      setSystemTime();
    }
  });

  it('uses deterministic local vector ranking whether sqlite-vec is loaded or JS fallback is used', () => {
    db.upsertChunk({
      chunk: chunk({ content: 'AAPL earnings quality', contentHash: 'vec-aapl' }),
      embedding: [1, 0, 0],
    });
    db.upsertChunk({
      chunk: chunk({ content: 'TSLA deliveries', contentHash: 'vec-tsla' }),
      embedding: [0, 1, 0],
    });
    db.upsertChunk({
      chunk: chunk({ content: 'NVDA chips', contentHash: 'vec-nvda' }),
      embedding: [0, 0, 1],
    });

    const results = db.searchVector([0.95, 0.05, 0], 2);
    expect(results).toHaveLength(2);
    expect(results[0]!.score).toBeGreaterThanOrEqual(results[1]!.score);

    const [top] = db.loadResultsByIds([results[0]!.chunkId]);
    expect(top?.snippet).toContain('AAPL');
    expect(typeof db.isVecEnabled).toBe('boolean');
  });

  it('stores embedding cache and provider fingerprint without external services', () => {
    expect(db.getCachedEmbedding('hash-one')).toBeNull();

    db.setCachedEmbedding({
      contentHash: 'hash-one',
      embedding: [0.25, 0.5, 0.75],
      provider: 'local-test',
      model: 'unit-vector',
    });
    expect(db.getCachedEmbedding('hash-one')).toEqual([0.25, 0.5, 0.75]);

    expect(db.getProviderFingerprint()).toBeNull();
    db.setProviderFingerprint('local-test:unit-vector');
    expect(db.getProviderFingerprint()).toBe('local-test:unit-vector');
  });
});

describe('MemoryDatabase vector table lifecycle', () => {
  it('clearEmbeddings removes stale vec_chunks rows (same-dim provider switch)', () => {
    db.upsertChunk({
      chunk: chunk({ content: 'old-model AAPL vector', contentHash: 'stale-a' }),
      embedding: [1, 0, 0, 0],
      provider: 'old',
      model: 'old',
    });
    db.upsertChunk({
      chunk: chunk({ content: 'old-model TSLA vector', contentHash: 'stale-t' }),
      embedding: [0, 1, 0, 0],
      provider: 'old',
      model: 'old',
    });
    // Sanity: the old-model vectors are searchable before the switch.
    expect(db.searchVector([1, 0, 0, 0], 5).length).toBeGreaterThan(0);

    db.clearEmbeddings();

    // A provider switch must not resurrect old-model vectors from the vec table.
    expect(db.searchVector([1, 0, 0, 0], 5)).toEqual([]);
  });

  it('recreates vec_chunks when the embedding dimension changes', () => {
    db.upsertChunk({
      chunk: chunk({ content: 'dim4 old vector', contentHash: 'dim4' }),
      embedding: [1, 0, 0, 0],
    });
    db.clearEmbeddings();

    const eight = [1, 0, 0, 0, 0, 0, 0, 0];
    const inserted = db.upsertChunk({
      chunk: chunk({ content: 'dim8 new vector', contentHash: 'dim8' }),
      embedding: eight,
    });

    const raw = (db as unknown as { db: { query: <T>(sql: string) => { get(): T | null } } }).db;
    const tableSql =
      raw.query<{ sql: string }>("SELECT sql FROM sqlite_master WHERE name = 'vec_chunks'").get()?.sql ?? '';
    expect(tableSql).toContain('float[8]');

    const results = db.searchVector(eight, 5);
    expect(results.map((result) => result.chunkId)).toEqual([inserted.id]);
  });
});

describe('MemoryDatabase.loadResultsByIds id alignment', () => {
  it('returns entries carrying their own id when some ids are missing', () => {
    const first = db.upsertChunk({
      chunk: chunk({ content: 'AAPL note', contentHash: 'keep-first' }),
      embedding: null,
    });
    const second = db.upsertChunk({
      chunk: chunk({ filePath: 'notes/nvda.md', content: 'NVDA demand', contentHash: 'keep-second' }),
      embedding: null,
    });

    const results = db.loadResultsByIds([first.id, 999_999, second.id]);

    expect(results.map((entry) => entry.id)).toEqual([first.id, second.id]);
    expect(results[1]?.snippet).toContain('NVDA');
  });
});

describe('MemoryDatabase.searchInsightsFts rank order', () => {
  it('keeps FTS rank order in the returned rows', () => {
    const weak = db.upsertInsight({
      ticker: 'AAPL',
      tags: '[]',
      content: 'alpha mention once',
      contentHash: 'rank-weak',
    });
    const strong = db.upsertInsight({
      ticker: 'MSFT',
      tags: '[]',
      content: 'alpha alpha alpha alpha alpha',
      contentHash: 'rank-strong',
    });

    const ranked = db.searchInsightsFts('alpha', 2);

    expect(ranked.map((row) => row.id)).toEqual([strong, weak]);
  });
});

describe('MemoryDatabase financial insights', () => {
  it('upserts insights, refreshes FTS rows, and searches tickers case-insensitively', () => {
    const id = db.upsertInsight({
      ticker: 'AAPL',
      tags: '["margin"]',
      content: 'oldphrase iPhone margin note',
      contentHash: 'insight-aapl-margin',
      namespace: 'test',
    });

    const updatedId = db.upsertInsight({
      ticker: 'aapl',
      exchange: 'NASDAQ',
      sector: 'Technology',
      tags: '["services"]',
      content: 'Services margin expansion supports cash generation.',
      contentHash: 'insight-aapl-margin',
      routing: 'unit',
      source: 'test-suite',
      namespace: 'updated',
    });

    expect(updatedId).toBe(id);
    expect(db.searchInsightsFts('oldphrase', 5)).toEqual([]);

    const [ftsMatch] = db.searchInsightsFts('services margin', 5);
    expect(ftsMatch?.id).toBe(id);
    expect(ftsMatch?.namespace).toBe('updated');

    const [tickerMatch] = db.searchInsightsByTicker('AAPL');
    expect(tickerMatch?.ticker).toBe('aapl');
    expect(tickerMatch?.exchange).toBe('NASDAQ');
  });

  it('stores knowledge graph edges between insight records', () => {
    const sourceId = db.upsertInsight({
      ticker: 'AAPL',
      tags: '[]',
      content: 'AAPL source insight',
      contentHash: 'edge-source',
    });
    const targetId = db.upsertInsight({
      ticker: 'MSFT',
      tags: '[]',
      content: 'MSFT target insight',
      contentHash: 'edge-target',
    });

    db.addEdge(sourceId, targetId, 'peer-readthrough', 0.8);
    const edges = db.getEdgesForInsight(sourceId);

    expect(edges).toHaveLength(1);
    expect(edges[0]).toMatchObject({
      source_id: sourceId,
      target_id: targetId,
      relation: 'peer-readthrough',
      confidence: 0.8,
    });
  });
});

describe('MemoryDatabase.repair', () => {
  it('rebuilds a damaged chunk-hash index in place and keeps every row', async () => {
    for (const hash of ['hash-aaa', 'hash-bbb', 'hash-ccc']) {
      db.upsertChunk({ chunk: chunk({ filePath: `notes/${hash}.md`, contentHash: hash }), embedding: null, provider: 'local', model: 'none' });
    }
    db.close();

    // Damage one key inside idx_chunks_hash only: the row keeps 'hash-bbb', its index entry now says 'hash-bbX'.
    const { Database } = await import('bun:sqlite');
    const raw = new Database(DB_PATH);
    const { rootpage } = raw.query<{ rootpage: number }, []>("SELECT rootpage FROM sqlite_master WHERE name = 'idx_chunks_hash'").get()!;
    const { page_size } = raw.query<{ page_size: number }, []>('PRAGMA page_size').get()!;
    raw.close();
    const { readFileSync, writeFileSync } = await import('node:fs');
    const file = readFileSync(DB_PATH);
    const page = file.subarray((rootpage - 1) * page_size, rootpage * page_size);
    page.write('hash-bbX', page.indexOf(Buffer.from('hash-bbb')));
    writeFileSync(DB_PATH, file);

    db = await MemoryDatabase.create(DB_PATH);
    expect(() => db.deleteChunksForFile('notes/hash-bbb.md')).toThrow('malformed');
    db.close();

    await MemoryDatabase.repair(DB_PATH);

    db = await MemoryDatabase.create(DB_PATH);
    expect(db.listAllChunks()).toHaveLength(3);
    expect(db.deleteChunksForFile('notes/hash-bbb.md')).toBe(1);
    expect(db.listAllChunks().map((c) => c.content_hash).sort()).toEqual(['hash-aaa', 'hash-ccc']);
  });
});

describe('MemoryDatabase open', () => {
  it('copies embeddings into vec_chunks again only when some are missing', async () => {
    const { spyOn } = await import('bun:test');
    db.upsertChunk({ chunk: chunk({ contentHash: 'v1' }), embedding: [1, 0, 0, 0], provider: 'p', model: 'm' });
    db.upsertChunk({ chunk: chunk({ contentHash: 'v2', filePath: 'notes/b.md' }), embedding: [0, 1, 0, 0], provider: 'p', model: 'm' });
    db.close();

    const backfill = spyOn(MemoryDatabase.prototype as unknown as { backfillVecTable: () => void }, 'backfillVecTable');
    db = await MemoryDatabase.create(DB_PATH);
    expect(backfill).not.toHaveBeenCalled();
    expect(db.searchVector([1, 0, 0, 0], 5).length).toBe(2);
    db.close();

    // A vector row lost (e.g. an interrupted write): the next open restores it.
    const { Database } = await import('bun:sqlite');
    const { getLoadablePath } = await import('sqlite-vec');
    const raw = new Database(DB_PATH);
    raw.loadExtension(getLoadablePath());
    raw.exec('DELETE FROM vec_chunks WHERE rowid = (SELECT min(rowid) FROM vec_chunks)');
    raw.close();
    db = await MemoryDatabase.create(DB_PATH);
    expect(backfill).toHaveBeenCalledTimes(1);
    expect(db.searchVector([1, 0, 0, 0], 5).length).toBe(2);
    backfill.mockRestore();
  });
});
