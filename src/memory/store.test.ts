import { afterEach, beforeEach, describe, expect, it } from 'bun:test';
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { MemoryStore } from './store.js';

let baseDir: string;
let store: MemoryStore;

beforeEach(async () => {
  baseDir = mkdtempSync(join(tmpdir(), 'cramer-store-'));
  store = new MemoryStore(baseDir);
  await store.ensureDirectoryExists();
});

afterEach(() => rmSync(baseDir, { recursive: true, force: true }));

describe('MemoryStore writes', () => {
  it('parallel appends to the same file keep every write', async () => {
    const lines = Array.from({ length: 25 }, (_, i) => `- note ${i}\n`);
    await Promise.all(lines.map((line) => store.appendMemoryFile('MEMORY.md', line)));
    const content = await store.readMemoryFile('MEMORY.md');
    for (const line of lines) expect(content).toContain(line);
  });

  it('parallel append + edit on the same file keep both changes', async () => {
    await store.writeMemoryFile('MEMORY.md', '- old\n');
    await Promise.all([
      store.editInMemoryFile('MEMORY.md', '- old', '- new'),
      store.appendMemoryFile('MEMORY.md', '- appended\n'),
    ]);
    expect(await store.readMemoryFile('MEMORY.md')).toBe('- new\n- appended\n');
  });

  it('edit treats $ patterns in the new text literally', async () => {
    await store.writeMemoryFile('MEMORY.md', 'price: X\n');
    await store.editInMemoryFile('MEMORY.md', 'X', '$$100 $& $1');
    expect(await store.readMemoryFile('MEMORY.md')).toBe('price: $$100 $& $1\n');
  });
});

describe('MemoryStore append on read failure', () => {
  it('creates the file when it does not exist yet', async () => {
    await store.appendMemoryFile('MEMORY.md', '- first\n');
    expect(await store.readMemoryFile('MEMORY.md')).toBe('- first\n');
  });

  it.skipIf(process.getuid?.() === 0)('rejects and keeps an unreadable file instead of overwriting it', async () => {
    const file = store.getLongTermMemoryPath();
    writeFileSync(file, '- durable fact\n');
    chmodSync(file, 0o000);
    try {
      await expect(store.appendMemoryFile('MEMORY.md', '- new fact')).rejects.toThrow();
    } finally {
      chmodSync(file, 0o644);
    }
    expect(readFileSync(file, 'utf-8')).toBe('- durable fact\n');
  });
});

describe('MemoryStore.resolveMemoryPath', () => {
  it('accepts MEMORY.md, FINANCE.md and daily files', () => {
    for (const name of ['MEMORY.md', 'FINANCE.md', '2026-10-23.md']) {
      expect(store.resolveMemoryPath(name)).toBe(join(store.getMemoryDir(), name));
    }
    expect(store.resolveMemoryPath(join(store.getMemoryDir(), 'MEMORY.md'))).toBe(
      join(store.getMemoryDir(), 'MEMORY.md'),
    );
  });

  it('rejects anything else inside the memory dir', () => {
    for (const name of ['.dream-meta.json', 'index.sqlite', 'notes.txt', 'archive/2026-01-01.md', 'MEMORY.md.bak']) {
      expect(() => store.resolveMemoryPath(name)).toThrow();
    }
  });

  it('rejects paths outside the memory dir', () => {
    expect(() => store.resolveMemoryPath('../settings.json')).toThrow();
  });
});

describe('MemoryStore.listMemoryFiles', () => {
  it('includes FINANCE.md', async () => {
    for (const name of ['MEMORY.md', 'FINANCE.md', '2026-10-23.md', 'notes.txt']) {
      writeFileSync(join(store.getMemoryDir(), name), 'x');
    }
    expect(await store.listMemoryFiles()).toEqual(['2026-10-23.md', 'FINANCE.md', 'MEMORY.md']);
  });
});

it('rejects generic filesystem access to managed memory and transcripts', async () => {
  const { assertSandboxPath } = await import('../tools/filesystem/sandbox.js');
  for (const filePath of ['.cramer-short/memory/MEMORY.md', '.cramer-short/messages/chat_history.json']) {
    await expect(assertSandboxPath({ filePath, cwd: process.cwd() })).rejects.toThrow(/managed memory/);
  }
});

it('rejects a stale deletion after another writer changes the note', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'memory-preview-'));
  try {
    const store = new MemoryStore(dir);
    await store.writeMemoryFile('MEMORY.md', 'original');
    const version = await store.version('MEMORY.md');
    await store.appendMemoryFile('MEMORY.md', 'later edit');
    await expect(store.deleteFromMemoryFile('MEMORY.md', 'original', version)).rejects.toThrow(/changed/);
    expect(await store.readMemoryFile('MEMORY.md')).toContain('original');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

it('excludes old auto-generated financial excerpts from startup without altering user notes', async () => {
  const text = 'My research\n- ABC: routing=fmp-ok — outdated consensus';
  await store.writeMemoryFile('FINANCE.md', text);
  const context = await store.loadSessionContext(1000);
  expect(context.text).toContain('My research');
  expect(context.text).not.toContain('outdated consensus');
  expect(await store.readMemoryFile('FINANCE.md')).toEqual(text);
});

it('rolls back interrupted publication and preserves later edits', async () => {
  await store.writeMemoryFile('MEMORY.md', 'partial');
  await store.writeMemoryFile('FINANCE.md', 'edited');
  writeFileSync(join(store.getMemoryDir(), '.dream-pending.json'), JSON.stringify({
    'MEMORY.md': { before: 'original', after: 'partial' },
    'FINANCE.md': { before: 'old', after: 'never published' },
  }));
  await store.appendMemoryFile('MEMORY.md', 'new');
  expect(await store.readMemoryFile('MEMORY.md')).toEqual('original\nnew');
  expect(await store.readMemoryFile('FINANCE.md')).toEqual('edited');
});

it('serializes competing writes from independent Bun processes', async () => {
  const modulePath = new URL('./store.ts', import.meta.url).href;
  const writers = ['alpha', 'beta'].map(value => Bun.spawn([process.execPath, '--no-env-file', '-e',
    `import { MemoryStore } from ${JSON.stringify(modulePath)};
     await new MemoryStore(${JSON.stringify(baseDir)}).appendMemoryFile('MEMORY.md', '${value}');`,
  ]));
  expect(await Promise.all(writers.map(w => w.exited))).toEqual([0, 0]);
  expect((await store.readMemoryFile('MEMORY.md')).split('\n').sort()).toEqual(['alpha', 'beta']);
}, 30000);
