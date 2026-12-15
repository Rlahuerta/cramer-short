import { watch, type FSWatcher } from 'node:fs';
import { dirname } from 'node:path';
import type { MemoryDatabase, StoredChunk } from './database.js';
import { chunkMemoryText } from './chunker.js';
import { hashContent, parseSessionTranscripts } from './session-files.js';
import type { MemoryEmbeddingClient, MemorySyncStats } from './types.js';
import { eligibleNote, MemoryStore } from './store.js';

const SESSION_FILE_PATH = 'sessions/chat_history.json';

/** What is already in the database, read once per sync pass. */
type KnownChunks = { cached: Set<string>; stored: Map<string, StoredChunk> };

export class MemoryIndexer {
  private sessionRefs = new Map<string, { start: number; end: number; version: string; observedAt: string }>();
  private sessionPaths = new Map<string, string>();

  sessionReference(start: number, end: number) {
    const path = this.sessionPaths.get(start + ':' + end);
    return path && { path, observedAt: this.sessionRefs.get(path)?.observedAt };
  }

  resolveReference(path: string) {
    return this.sessionRefs.get(path);
  }

  private watcher: FSWatcher | null = null;
  private sessionWatcher: FSWatcher | null = null;
  private watchTimer: NodeJS.Timeout | null = null;
  private syncing: Promise<MemorySyncStats> | null = null;
  private dirty = true;
  private dirtyGeneration = 0;

  constructor(
    private readonly store: MemoryStore,
    private readonly db: MemoryDatabase,
    private readonly options: {
      chunkTokens: number;
      overlapTokens: number;
      watchDebounceMs: number;
      embeddingClient: MemoryEmbeddingClient | null;
      indexSessions: boolean;
    },
  ) {}

  markDirty(): void {
    this.dirty = true;
    this.dirtyGeneration += 1;
  }

  isDirty(): boolean {
    return this.dirty;
  }

  startWatching(): void {
    if (this.watcher) {
      return;
    }

    // Watch memory directory for changes to MEMORY.md and daily files.
    // IMPORTANT: filter out SQLite files — the indexer writes index.sqlite itself,
    // which would create an infinite feedback loop (sync → write → watch event → sync).
    this.watcher = watch(this.store.getMemoryDir(), { recursive: false }, (_eventType, filename) => {
      const name = filename != null ? String(filename) : '';
      if (name.endsWith('.sqlite') || name.endsWith('.sqlite-journal') || name.endsWith('.sqlite-wal')) {
        return;
      }
      this.scheduleDebouncedSync();
    });

    // Watch chat history for session transcript changes.
    if (this.options.indexSessions) {
      try {
        const chatHistoryDir = dirname(this.store.getChatHistoryPath());
        this.sessionWatcher = watch(chatHistoryDir, { recursive: false }, (_eventType, filename) => {
          const name = filename != null ? String(filename) : '';
          if (name !== 'chat_history.json') return;
          this.scheduleDebouncedSync();
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn(`[memory-indexer] session watcher disabled: ${msg}`);
      }
    }
  }

  private scheduleDebouncedSync(): void {
    this.markDirty();
    if (this.watchTimer) {
      clearTimeout(this.watchTimer);
    }
    this.watchTimer = setTimeout(() => {
      void this.sync().catch((err) => {
        // Debounced sync errors are logged but non-fatal
        console.warn('[memory-indexer] debounced sync failed:', err);
      });
    }, this.options.watchDebounceMs);
  }

  stopWatching(): void {
    if (this.watchTimer) {
      clearTimeout(this.watchTimer);
      this.watchTimer = null;
    }
    this.watcher?.close();
    this.watcher = null;
    this.sessionWatcher?.close();
    this.sessionWatcher = null;
  }

  async sync(options?: { force?: boolean }): Promise<MemorySyncStats> {
    if (!options?.force && !this.dirty) {
      return {
        indexedFiles: 0,
        indexedChunks: 0,
        updatedChunks: 0,
        removedChunks: 0,
      };
    }
    if (this.syncing) {
      return this.syncing;
    }
    this.syncing = this.runSyncPasses(options).finally(() => {
      this.syncing = null;
    });
    return this.syncing;
  }

  private async runSyncPasses(options?: { force?: boolean }): Promise<MemorySyncStats> {
    let stats = await this.performSync(options);
    if (this.dirty) {
      // Changes arrived while the first pass was running; run exactly one more pass.
      const second = await this.performSync(options);
      stats = {
        indexedFiles: stats.indexedFiles + second.indexedFiles,
        indexedChunks: stats.indexedChunks + second.indexedChunks,
        updatedChunks: stats.updatedChunks + second.updatedChunks,
        removedChunks: stats.removedChunks + second.removedChunks,
      };
    }
    return stats;
  }

  private async performSync(options?: { force?: boolean }): Promise<MemorySyncStats> {
    const generationAtStart = this.dirtyGeneration;
    await this.store.ensureDirectoryExists();

    const files = await this.store.listMemoryFiles();
    const indexedFilesBefore = new Set(this.db.listIndexedFiles());
    let removedChunks = 0;
    for (const knownFile of indexedFilesBefore) {
      // Don't remove session file entries during memory file cleanup.
      if (knownFile === SESSION_FILE_PATH) {
        if (!this.options.indexSessions) removedChunks += this.db.purgeSessions();
        continue;
      }
      if (!files.includes(knownFile)) {
        removedChunks += this.db.deleteChunksForFile(knownFile);
      }
    }

    let indexedChunks = 0;
    let updatedChunks = 0;
    // Read what is already stored once: per-chunk lookups cost ~1.5 ms each on the NAS-hosted database, ~15 s a start.
    // A forced sync deletes chunks as it goes, so it compares against nothing.
    const known: KnownChunks = {
      cached: this.db.listCachedEmbeddingHashes(),
      stored: options?.force ? new Map() : this.db.listStoredChunks(),
    };

    for (const file of files) {
      const text = eligibleNote(file, await this.store.readMemoryFile(file));
      const chunks = chunkMemoryText({
        filePath: file,
        text,
        chunkTokens: this.options.chunkTokens,
        overlapTokens: this.options.overlapTokens,
      });

      if (options?.force) {
        removedChunks += this.db.deleteChunksForFile(file);
      }

      const result = await this.embedAndUpsertChunks(chunks, 'memory', known);
      indexedChunks += result.indexed;
      updatedChunks += result.updated;

      // Drop chunks whose content is no longer in the file (edits, deletions, truncation to empty).
      removedChunks += this.db.deleteChunksForFile(file, new Set(chunks.map((chunk) => `${chunk.startLine}:${chunk.endLine}:${chunk.contentHash}`)));
    }

    // Sync session transcripts if enabled.
    if (this.options.indexSessions) {
      const sessionResult = await this.syncSessionTranscripts(options?.force ?? false, known);
      indexedChunks += sessionResult.indexed;
      updatedChunks += sessionResult.updated;
      removedChunks += sessionResult.removed;
    }

    if (this.dirtyGeneration === generationAtStart) {
      this.dirty = false;
    }
    return {
      indexedFiles: files.length + (this.options.indexSessions ? 1 : 0),
      indexedChunks,
      updatedChunks,
      removedChunks,
    };
  }

  private async syncSessionTranscripts(
    force: boolean,
    known: KnownChunks,
  ): Promise<{ indexed: number; updated: number; removed: number }> {
    const chatHistoryPath = this.store.getChatHistoryPath();
    const entries = this.db.eligibleSessions(await parseSessionTranscripts(chatHistoryPath));

    const version = hashContent(JSON.stringify(entries));
    this.sessionRefs.clear();
    this.sessionPaths.clear();
    if (entries.length === 0) {
      const removed = this.db.purgeSessions();
      return { indexed: 0, updated: 0, removed };
    }

    // Keep each occurrence tied to one conversation turn and its original date.
    let offset = 0;
    const chunks = entries.flatMap(entry => {
      const turn = chunkMemoryText({
        filePath: SESSION_FILE_PATH,
        text: entry.content,
        chunkTokens: this.options.chunkTokens,
        overlapTokens: this.options.overlapTokens,
      });
      for (const chunk of turn) {
        chunk.startLine += offset;
        chunk.endLine += offset;
        const { startLine: start, endLine: end } = chunk;
        const range = start + ':' + end;
        const ref = 'session:' + hashContent(version + ':' + entry.id + ':' + range);
        this.sessionRefs.set(ref, { start, end, version, observedAt: entry.timestamp });
        this.sessionPaths.set(range, ref);
      }
      offset += entry.content.split('\n').length + 1;
      return turn;
    });

    // Yield after the CPU-bound chunking operation so TUI keystrokes can render
    // before we proceed to SQLite writes.
    await new Promise<void>((resolve) => setImmediate(resolve));

    // Mark chunks with session source.
    for (const chunk of chunks) {
      chunk.source = 'sessions';
    }

    let removed = 0;
    if (force) {
      removed = this.db.deleteChunksForFile(SESSION_FILE_PATH);
    }

    const result = await this.embedAndUpsertChunks(chunks, 'sessions', known);

    // Drop chunks of turns that are no longer in the chat history.
    removed += this.db.deleteChunksForFile(SESSION_FILE_PATH, new Set(chunks.map((chunk) => `${chunk.startLine}:${chunk.endLine}:${chunk.contentHash}`)));

    return { indexed: result.indexed, updated: result.updated, removed };
  }

  private async embedAndUpsertChunks(
    chunks: { filePath: string; startLine: number; endLine: number; content: string; contentHash: string }[],
    source: 'memory' | 'sessions',
    known: KnownChunks,
  ): Promise<{ indexed: number; updated: number }> {
    const uncached = chunks.filter((chunk) => !known.cached.has(chunk.contentHash));
    let uncachedVectors: number[][] = [];
    if (uncached.length > 0 && this.options.embeddingClient) {
      try {
        uncachedVectors = await this.options.embeddingClient.embed(uncached.map((chunk) => chunk.content));
      } catch {
        // Embedding failed (e.g. context-length overflow). Store chunks without vectors;
        // keyword search will still work and embeddings will be retried on next sync.
        uncachedVectors = [];
      }
    }

    const uncachedMap = new Map<string, number[]>();
    for (let i = 0; i < uncached.length; i += 1) {
      const chunk = uncached[i];
      const vector = uncachedVectors[i];
      if (!chunk || !vector) {
        continue;
      }
      uncachedMap.set(chunk.contentHash, vector);
      this.db.setCachedEmbedding({
        contentHash: chunk.contentHash,
        embedding: vector,
        provider: this.options.embeddingClient?.provider ?? 'none',
        model: this.options.embeddingClient?.model ?? 'none',
      });
    }

    let indexed = 0;
    let updated = 0;

    for (let i = 0; i < chunks.length; i++) {
      // Yield to the event loop every 50 chunks so TUI keystrokes can render
      // between SQLite writes without a perceptible freeze.
      if (i > 0 && i % 50 === 0) {
        await new Promise<void>((resolve) => setImmediate(resolve));
      }
      const chunk = chunks[i]!;
      const hasEmbedding = known.cached.has(chunk.contentHash) || uncachedMap.has(chunk.contentHash);
      const stored = known.stored.get(chunk.contentHash);
      // The same no-op test upsertChunk applies (tickers derive from content), without its per-chunk queries.
      if (
        stored
        && stored.filePath === chunk.filePath && stored.startLine === chunk.startLine && stored.endLine === chunk.endLine
        && stored.content === chunk.content && stored.source === source && stored.hasEmbedding === hasEmbedding
      ) {
        indexed += 1;
        updated += 1;
        continue;
      }
      const embedding = (known.cached.has(chunk.contentHash) ? this.db.getCachedEmbedding(chunk.contentHash) : null)
        ?? uncachedMap.get(chunk.contentHash) ?? null;
      const result = this.db.upsertChunk({
        chunk,
        embedding,
        provider: this.options.embeddingClient?.provider,
        model: this.options.embeddingClient?.model,
        source,
      });
      indexed += 1;
      if (!result.inserted) {
        updated += 1;
      }
    }

    return { indexed, updated };
  }
}
