import { hashContent } from './session-files.js';
import { MS_PER_DAY } from '../utils/time.js';
import { MemoryDatabase } from './database.js';
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rename, unlink } from 'node:fs/promises';
import { join, normalize, relative } from 'node:path';
import type { DreamMeta, MemoryReadOptions, MemoryReadResult, MemorySessionContext } from './types.js';
import { estimateTokens } from '../utils/tokens.js';
import { getCramerShortDir } from '../utils/paths.js';
import { atomicWriteFile } from '../utils/atomic-write.js';

const MEMORY_DIRNAME = 'memory';
const LONG_TERM_FILE = 'MEMORY.md';
const FINANCE_FILE = 'FINANCE.md';
const DAILY_FILE_RE = /^\d{4}-\d{2}-\d{2}\.md$/;
const DREAM_META_FILE = '.dream-meta.json';
const ARCHIVE_DIRNAME = 'archive';

function pad2(value: number): string {
  return String(value).padStart(2, '0');
}

const MIN_TRUNCATED_SECTION_TOKENS = 50;

function truncateSection(header: string, content: string, note: string, budget: number): string | null {
  const maxChars = Math.floor(budget * 3.5) - header.length - note.length;
  if (maxChars <= 0) return null;
  return `${header}${content.slice(0, Math.min(content.length, maxChars))}${note}`;
}

export function formatDailyFileName(date: Date = new Date()): string {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}.md`;
}

// Keep line numbers stable for citations. Never modify the original user file here.
export function eligibleNote(file: string, text: string): string {
  return file === FINANCE_FILE
    ? text.replace(/^- [A-Z0-9.-]+(?: \([^\n)]*\))?: routing=(?:fmp-ok|fmp-premium|yahoo-ok|web-fallback) — .*$/gm, '')
    : text;
}

export class MemoryStore {
  constructor(private readonly baseDir: string = getCramerShortDir()) {}

  getMemoryDir(): string {
    return join(this.baseDir, MEMORY_DIRNAME);
  }

  getChatHistoryPath(): string {
    return join(this.baseDir, 'messages', 'chat_history.json');
  }

  getLongTermMemoryPath(): string {
    return join(this.getMemoryDir(), LONG_TERM_FILE);
  }

  getDailyMemoryPath(date: Date = new Date()): string {
    return join(this.getMemoryDir(), formatDailyFileName(date));
  }

  async ensureDirectoryExists(): Promise<void> {
    await mkdir(this.getMemoryDir(), { recursive: true });
  }

  async readMemoryFile(path: string): Promise<string> {
    const resolved = this.resolveMemoryPath(path);
    try {
      return await readFile(resolved, 'utf-8');
    } catch {
      return '';
    }
  }

  /** Like readMemoryFile, but only a missing file reads as empty; any other read error is thrown. */
  async readMemoryFileStrict(path: string): Promise<string> {
    return readFile(this.resolveMemoryPath(path), 'utf-8').catch((err: NodeJS.ErrnoException) => {
      if (err.code === 'ENOENT') return '';
      throw err;
    });
  }

  async recoverPendingDream(): Promise<void> {
    if (existsSync(join(this.getMemoryDir(), '.dream-pending.json'))) {
      await this.withWriter(async () => {});
    }
  }

  /** SQLite releases its writer lock even if a process crashes mid-publication. */
  async withWriter<T>(fn: () => Promise<T>): Promise<T> {
    await this.ensureDirectoryExists();
    const db = await MemoryDatabase.openSqlite(join(this.getMemoryDir(), '.writer.sqlite'));
    try {
      db.exec('PRAGMA busy_timeout=0');
      for (let attempt = 0; ; attempt++) {
        try {
          db.exec('BEGIN IMMEDIATE');
          break;
        } catch (error) {
          if (attempt >= 500 || !/busy|locked/i.test(String(error))) throw error;
          await new Promise(resolve => setTimeout(resolve, 10));
        }
      }
      const journal = join(this.getMemoryDir(), '.dream-pending.json');
      if (existsSync(journal)) {
        const pending = JSON.parse(await readFile(journal, 'utf8'));
        for (const name of [LONG_TERM_FILE, FINANCE_FILE]) {
          const { before, after } = pending[name];
          if (await this.readMemoryFileStrict(name) === after && typeof before === 'string') {
            await atomicWriteFile(this.resolveMemoryPath(name), before);
          }
        }
        await unlink(journal);
      }
      return await fn();
    } finally {
      db.close();
    }
  }

  async writeMemoryFile(path: string, content: string): Promise<void> {
    await this.withWriter(() => atomicWriteFile(this.resolveMemoryPath(path), content));
  }

  async appendMemoryFile(path: string, content: string): Promise<void> {
    return this.withWriter(async () => {
      // Only a missing file starts empty; any other read error must not be replaced by the new text.
      const previous = await this.readMemoryFileStrict(path);
      const separator = previous.endsWith('\n') || previous.length === 0 ? '' : '\n';
      await atomicWriteFile(this.resolveMemoryPath(path), `${previous}${separator}${content}`);
    });
  }

  async version(path: string): Promise<string> {
    return hashContent(await this.readMemoryFileStrict(path));
  }

  async editInMemoryFile(path: string, oldText: string, newText: string, version?: string): Promise<boolean> {
    return this.withWriter(async () => {
      const content = await this.readMemoryFileStrict(path);
      if (version && hashContent(content) !== version) throw new Error('Memory changed after preview');
      if (!content.includes(oldText)) {
        return false;
      }
      const updated = content.replace(oldText, () => newText);
      await atomicWriteFile(this.resolveMemoryPath(path), updated);
      return true;
    });
  }

  async deleteFromMemoryFile(path: string, textToDelete: string, version?: string): Promise<boolean> {
    return this.withWriter(async () => {
      const content = await this.readMemoryFileStrict(path);
      if (version && hashContent(content) !== version) throw new Error('Memory changed after preview');
      if (!content.includes(textToDelete)) {
        return false;
      }
      const updated = content.replace(textToDelete, '').replace(/\n{3,}/g, '\n\n');
      await atomicWriteFile(this.resolveMemoryPath(path), updated);
      return true;
    });
  }

  async listMemoryFiles(): Promise<string[]> {
    await this.ensureDirectoryExists();
    const entries = await readdir(this.getMemoryDir(), { withFileTypes: true });
    return entries
      .filter((entry) => entry.isFile())
      .map((entry) => entry.name)
      .filter((name) => name === LONG_TERM_FILE || name === FINANCE_FILE || DAILY_FILE_RE.test(name))
      .sort();
  }

  async readLines(options: MemoryReadOptions): Promise<MemoryReadResult> {
    const path = options.path.trim();
    const text = await this.readMemoryFile(path);
    if (!text) {
      return { path, text: '' };
    }

    const lines = text.split('\n');
    const start = options.from ? Math.max(1, options.from) : 1;
    const startIndex = start - 1;
    const endIndex =
      options.lines && options.lines > 0 ? Math.min(startIndex + options.lines, lines.length) : lines.length;
    const sliced = lines.slice(startIndex, endIndex).join('\n');
    return { path, text: sliced };
  }

  async loadSessionContext(maxTokens: number): Promise<MemorySessionContext> {
    const filesLoaded: string[] = [];
    const sections: string[] = [];
    const candidates = [
      LONG_TERM_FILE,
      FINANCE_FILE,
      formatDailyFileName(),
      formatDailyFileName(new Date(Date.now() - MS_PER_DAY)),
    ];

    let tokenEstimate = 0;
    for (const file of candidates) {
      const content = eligibleNote(file, await this.readMemoryFile(file)).trim();
      if (!content) {
        continue;
      }

      const header = `### ${file}\n`;
      const note = '\n… [truncated]';
      const nextSection = `${header}${content}`;
      const nextTokens = estimateTokens(nextSection);
      const remaining = maxTokens - tokenEstimate;
      if (nextTokens <= remaining) {
        tokenEstimate += nextTokens;
        filesLoaded.push(file);
        sections.push(nextSection);
        continue;
      }

      if (remaining < MIN_TRUNCATED_SECTION_TOKENS) {
        continue;
      }
      const truncated = truncateSection(header, content, note, remaining);
      if (!truncated) {
        continue;
      }
      tokenEstimate += estimateTokens(truncated);
      filesLoaded.push(file);
      sections.push(truncated);
    }

    return {
      filesLoaded,
      tokenEstimate,
      text: sections.join('\n\n'),
    };
  }

  // ---------------------------------------------------------------------------
  // Dream meta — persists consolidation run state
  // ---------------------------------------------------------------------------

  async readDreamMeta(): Promise<DreamMeta | null> {
    const filePath = join(this.getMemoryDir(), DREAM_META_FILE);
    try {
      const raw = await readFile(filePath, 'utf-8');
      return JSON.parse(raw) as DreamMeta;
    } catch {
      return null;
    }
  }

  async writeDreamMeta(meta: DreamMeta): Promise<void> {
    await this.ensureDirectoryExists();
    const filePath = join(this.getMemoryDir(), DREAM_META_FILE);
    await atomicWriteFile(filePath, JSON.stringify(meta, null, 2));
  }

  /** Returns sorted list of YYYY-MM-DD.md filenames (excludes MEMORY.md, FINANCE.md, etc.). */
  async listDailyFiles(): Promise<string[]> {
    await this.ensureDirectoryExists();
    const entries = await readdir(this.getMemoryDir(), { withFileTypes: true });
    return entries
      .filter((e) => e.isFile() && DAILY_FILE_RE.test(e.name))
      .map((e) => e.name)
      .sort();
  }

  /** Moves a daily file into the archive/ subdirectory of the memory directory. */
  async archiveDailyFile(filename: string): Promise<void> {
    const memoryDir = this.getMemoryDir();
    const archiveDir = join(memoryDir, ARCHIVE_DIRNAME);
    await mkdir(archiveDir, { recursive: true });
    const target = join(archiveDir, filename);
    await rename(join(memoryDir, filename), existsSync(target) ? target + '.' + crypto.randomUUID() : target);
  }

  resolveMemoryPath(path: string): string {
    const memoryDir = this.getMemoryDir();
    const normalized = normalize(path);
    const candidate = normalized.startsWith('/') ? normalized : join(memoryDir, normalized);
    const rel = relative(memoryDir, candidate);
    if (rel.startsWith('..') || rel.includes('/../') || rel === '..') {
      throw new Error(`Path is outside memory directory: ${path}`);
    }
    if (rel !== LONG_TERM_FILE && rel !== FINANCE_FILE && !DAILY_FILE_RE.test(rel)) {
      throw new Error(`Not a memory file (expected MEMORY.md, FINANCE.md or YYYY-MM-DD.md): ${path}`);
    }
    return candidate;
  }
}
