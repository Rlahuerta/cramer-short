import { memoryAllowed } from '../utils/memory-policy.js';
import { MemoryDatabase } from './database.js';
import { createEmbeddingClient } from './embeddings.js';
import { hashContent, parseSessionTranscripts } from './session-files.js';
import { MemoryIndexer } from './indexer.js';
import { hybridSearch } from './search.js';
import { MemoryStore } from './store.js';
import { FinancialMemoryStore, isInsightRowExpired } from './financial-store.js';
import { estimateTokens } from '../utils/tokens.js';
import type {
  MemoryReadOptions,
  MemoryReadResult,
  MemoryRuntimeConfig,
  MemorySearchOptions,
  MemorySearchResult,
  MemorySessionContext,
  TemporalDecayConfig,
  MMRConfig,
} from './types.js';
import { getSetting } from '../utils/config.js';

export { MemoryStore } from './store.js';
export { runDream, incrementDreamSessionCount, shouldRunDream } from './dream.js';
export { seedWatchlistEntries } from './auto-store.js';

const DEFAULT_CONFIG: MemoryRuntimeConfig = {
  enabled: true,
  embeddingProvider: 'auto',
  embeddingModel: undefined,
  maxSessionContextTokens: 2000,
  chunkTokens: 400,
  chunkOverlapTokens: 80,
  maxResults: 6,
  minScore: 0.1,
  vectorWeight: 0.7,
  textWeight: 0.3,
  watchDebounceMs: 1500,
  temporalDecay: { enabled: true, halfLifeDays: 30 },
  mmr: { enabled: true, lambda: 0.7 },
  indexSessions: true,
};

type MemorySettings = {
  enabled?: boolean;
  embeddingProvider?: MemoryRuntimeConfig['embeddingProvider'];
  embeddingModel?: string;
  maxSessionContextTokens?: number;
  temporalDecay?: Partial<TemporalDecayConfig>;
  mmr?: Partial<MMRConfig>;
  indexSessions?: boolean;
};

function resolveConfig(): MemoryRuntimeConfig {
  const settings = getSetting<MemorySettings | undefined>('memory', undefined);
  return {
    ...DEFAULT_CONFIG,
    ...(settings ?? {}),
    temporalDecay: { ...DEFAULT_CONFIG.temporalDecay, ...(settings?.temporalDecay ?? {}) },
    mmr: { ...DEFAULT_CONFIG.mmr, ...(settings?.mmr ?? {}) },
  };
}

export class MemoryManager {
  private static instance: MemoryManager | null = null;
  private static init: Promise<MemoryManager> | null = null;

  static get(): Promise<MemoryManager> {
    if (MemoryManager.instance) {
      const current = resolveConfig();
      const old = MemoryManager.instance;
      if (current.enabled !== old.config.enabled || current.indexSessions !== old.config.indexSessions ||
          current.embeddingProvider !== old.config.embeddingProvider || current.embeddingModel !== old.config.embeddingModel) {
        old.indexer?.stopWatching();
        old.config.enabled = false;
        old.db?.close();
        old.db = null;
        old.financialStore = null;
        MemoryManager.instance = null;
        return MemoryManager.get();
      }
      return Promise.resolve(MemoryManager.instance);
    }
    if (!MemoryManager.init) {
      MemoryManager.init = (async () => {
        const instance = new MemoryManager(resolveConfig());
        await instance.initialize();
        MemoryManager.instance = instance;
        return instance;
      })().finally(() => {
        MemoryManager.init = null;
      });
    }
    return MemoryManager.init;
  }

  private readonly store = new MemoryStore();
  private db: MemoryDatabase | null = null;
  private indexer: MemoryIndexer | null = null;
  private initError: string | null = null;
  private financialStore: FinancialMemoryStore | null = null;

  private constructor(private readonly config: MemoryRuntimeConfig) {}

  async initialize(): Promise<void> {
    if (!memoryAllowed(this.config.enabled)) {
      return;
    }
    if (this.db) {
      return;
    }

    await this.store.ensureDirectoryExists();
    // Recover an interrupted multi-file publication before indexing either file.
    await this.store.recoverPendingDream();
    const client = createEmbeddingClient({
      provider: this.config.embeddingProvider,
      model: this.config.embeddingModel,
    });

    const dbPath = `${this.store.getMemoryDir()}/index.sqlite`;
    const open = async (): Promise<void> => {
      this.db = await MemoryDatabase.create(dbPath);
      const fingerprint = client ? `${client.provider}:${client.model}` : 'none:none';
      if (this.db.getProviderFingerprint() !== fingerprint) {
        this.db.clearEmbeddings();
        this.db.setProviderFingerprint(fingerprint);
      }

      this.indexer = new MemoryIndexer(this.store, this.db, {
        chunkTokens: this.config.chunkTokens,
        overlapTokens: this.config.chunkOverlapTokens,
        watchDebounceMs: this.config.watchDebounceMs,
        embeddingClient: client,
        indexSessions: this.config.indexSessions,
      });
      this.indexer.startWatching();
      await this.indexer.sync({ force: false });
      this.financialStore = new FinancialMemoryStore(this.db);
    };
    const close = (): void => {
      this.indexer?.stopWatching();
      this.db?.close();
      this.db = null;
      this.indexer = null;
    };

    try {
      try {
        await open();
      } catch (error) {
        // A damaged index ("database disk image is malformed") left memory off for good; rebuild the indexes and retry once.
        if (!/malformed|SQLITE_CORRUPT/i.test(error instanceof Error ? `${error.message} ${(error as { code?: string }).code ?? ''}` : String(error))) throw error;
        close();
        await MemoryDatabase.repair(dbPath);
        await open();
      }
    } catch (error) {
      this.initError = error instanceof Error ? error.message : String(error);
      close();
    }
  }

  isAvailable(): boolean {
    return this.config.enabled && Boolean(this.db);
  }

  getUnavailableReason(): string | null {
    if (!memoryAllowed(this.config.enabled)) {
      return 'Memory is disabled in settings.';
    }
    return this.initError;
  }

  async sync(options?: { force?: boolean }): Promise<void> {
    if (!memoryAllowed(this.config.enabled)) return;
    await this.initialize();
    if (!this.indexer) {
      return;
    }
    await this.indexer.sync(options);
  }

  async search(query: string, options?: MemorySearchOptions): Promise<MemorySearchResult[]> {
    if (!memoryAllowed(this.config.enabled)) return [];
    await this.initialize();
    if (!this.db || !this.indexer) {
      return [];
    }
    if (this.indexer.isDirty()) {
      await this.indexer.sync();
    }

    const client = createEmbeddingClient({
      provider: this.config.embeddingProvider,
      model: this.config.embeddingModel,
    });
    const results = await hybridSearch({
      db: this.db,
      embeddingClient: client,
      query,
      options,
      defaults: {
        maxResults: this.config.maxResults,
        minScore: this.config.minScore,
        vectorWeight: this.config.vectorWeight,
        textWeight: this.config.textWeight,
      },
      temporalDecay: this.config.temporalDecay,
      mmr: this.config.mmr,
    });
    if (!memoryAllowed(this.config.enabled)) return [];
    return results.flatMap(result => {
      if (result.contentSource !== 'sessions') return [result];
      const ref = this.indexer?.sessionReference(result.startLine, result.endLine);
      return ref && this.sessionsAllowed() ? [{ ...result, ...ref }] : [];
    });
  }

  private sessionsAllowed(): boolean {
    return this.config.indexSessions && getSetting<MemorySettings>('memory', {})?.indexSessions !== false;
  }

  async get(options: MemoryReadOptions): Promise<MemoryReadResult> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    if (!options.path.startsWith('session:')) return this.store.readLines(options);
    if (!this.sessionsAllowed()) throw new Error('Session indexing is disabled');
    const ref = this.indexer?.resolveReference(options.path);
    if (!ref) throw new Error('Stale session reference. Search again.');
    const entries = this.db!.eligibleSessions(await parseSessionTranscripts(this.store.getChatHistoryPath()));
    if (hashContent(JSON.stringify(entries)) !== ref.version) throw new Error('Stale session reference. Search again.');
    const { start, end } = ref;
    const text = entries.map(e => e.content).join('\n\n').split('\n');
    if (start < 1 || end < start || end > text.length) throw new Error('Invalid session range');
    const from = Math.max(start, options.from ?? start);
    return { path: options.path, text: text.slice(from - 1, Math.min(end, from - 1 + (options.lines ?? end))).join('\n') };
  }

  async appendLongTermMemory(text: string): Promise<void> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    await this.store.appendMemoryFile('MEMORY.md', text);
    this.indexer?.markDirty();
  }

  async appendDailyMemory(text: string): Promise<void> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    await this.store.appendMemoryFile(this.getTodayFileName(), text);
    this.indexer?.markDirty();
  }

  async previewFile(file: string) {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    const path = this.resolveFileAlias(file);
    return { path, version: await this.store.version(path) };
  }

  async editMemory(file: string, oldText: string, newText: string, version?: string): Promise<boolean> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    const resolved = this.resolveFileAlias(file);
    const result = await this.store.editInMemoryFile(resolved, oldText, newText, version);
    if (result) {
      this.indexer?.markDirty();
      await this.indexer?.sync();
    }
    return result;
  }

  async deleteMemory(file: string, textToDelete: string, version?: string): Promise<boolean> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    const resolved = this.resolveFileAlias(file);
    const result = await this.store.deleteFromMemoryFile(resolved, textToDelete, version);
    if (result) {
      this.db?.excludeSessionCopy(textToDelete);
      this.db?.purgeSessions();
      this.indexer?.markDirty();
      await this.indexer?.sync();
    }
    return result;
  }

  async appendMemory(file: string, content: string): Promise<void> {
    if (!memoryAllowed(this.config.enabled)) throw new Error('Memory is disabled.');
    await this.initialize();
    const resolved = this.resolveFileAlias(file);
    await this.store.appendMemoryFile(resolved, content);
    this.indexer?.markDirty();
  }

  async listFiles(): Promise<string[]> {
    if (!memoryAllowed(this.config.enabled)) return [];
    await this.initialize();
    return this.store.listMemoryFiles();
  }

  async loadSessionContext(): Promise<MemorySessionContext> {
    if (!memoryAllowed(this.config.enabled)) return { filesLoaded: [], text: '', tokenEstimate: 0 };
    await this.initialize();
    const base = await this.store.loadSessionContext(this.config.maxSessionContextTokens);

    if (!this.db) return base;

    const recentInsights = this.db.loadRecentInsights(-1, true).filter((row) => !isInsightRowExpired(row)).slice(0, 10);
    if (recentInsights.length === 0) return base;

    const lines = recentInsights.map((r) => {
      const routing = r.routing ? ` [${r.routing}]` : '';
      const excerpt = r.content.length > 120 ? `${r.content.slice(0, 120)}…` : r.content;
      return `- **${r.ticker}**${routing}: ${excerpt}`;
    });
    const section = `### Recent Financial Context\n\n${lines.join('\n')}`;
    const sectionTokens = estimateTokens(section);

    const remaining = this.config.maxSessionContextTokens - base.tokenEstimate;
    if (remaining < 50) return base;

    const truncatedLines = lines.slice(0, Math.max(1, Math.floor(lines.length * (remaining / sectionTokens))));
    const finalSection = `### Recent Financial Context\n\n${truncatedLines.join('\n')}`;

    return {
      filesLoaded: base.filesLoaded,
      tokenEstimate: base.tokenEstimate + estimateTokens(finalSection),
      text: base.text ? `${base.text}\n\n${finalSection}` : finalSection,
    };
  }

  private resolveFileAlias(file: string): string {
    if (file === 'long_term') return 'MEMORY.md';
    if (file === 'daily') return this.getTodayFileName();
    return file;
  }

  private getTodayFileName(): string {
    const now = new Date();
    const year = now.getFullYear();
    const month = String(now.getMonth() + 1).padStart(2, '0');
    const day = String(now.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}.md`;
  }

  /** Returns the financial memory store, or null if the database is not available. */
  getFinancialStore(): FinancialMemoryStore | null {
    return memoryAllowed(this.config.enabled) ? this.financialStore : null;
  }
}
