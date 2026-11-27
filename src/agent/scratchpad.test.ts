/**
 * TDD tests for the context_summary features added to Scratchpad:
 *   - ScratchpadEntry.type 'context_summary'
 *   - getContentToBeCleared(keepCount)
 *   - addContextSummary(text)
 *   - getToolResults() rendering of summaries
 *
 * File system isolation: we chdir() into a tmpdir before each test and
 * restore afterwards — this keeps scratchpad files out of the project tree.
 */
import { FIXED_TEST_DATE, FIXED_TEST_NOW_MS, deterministicRandom, nextTestId } from '@/utils/test-determinism.js';
import { describe, it, expect, beforeEach, afterEach, setSystemTime } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

beforeEach(() => {
  setSystemTime(FIXED_TEST_DATE);
});

afterEach(() => {
  setSystemTime();
});

const { Scratchpad, pruneScratchpadDir } = await import('./scratchpad.js');

// ---------------------------------------------------------------------------
// Isolation helpers
// ---------------------------------------------------------------------------

let tmpDir: string;
let originalCwd: string;

beforeEach(() => {
  originalCwd = process.cwd();
  tmpDir = mkdtempSync(join(tmpdir(), 'scratchpad-test-'));
  process.chdir(tmpDir);
});

afterEach(() => {
  process.chdir(originalCwd);
  rmSync(tmpDir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function addTools(sp: InstanceType<typeof Scratchpad>, count: number): void {
  for (let i = 0; i < count; i++) {
    sp.addToolResult(`tool_${i}`, { ticker: `T${i}` }, JSON.stringify({ value: i * 100 }));
  }
}

// ---------------------------------------------------------------------------
// getContentToBeCleared
// ---------------------------------------------------------------------------

describe('Scratchpad.getContentToBeCleared', () => {
  it('returns empty array when tool count is within keepCount', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 2);
    expect(sp.getContentToBeCleared(3)).toHaveLength(0);
  });

  it('returns empty array when tool count equals keepCount', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 3);
    expect(sp.getContentToBeCleared(3)).toHaveLength(0);
  });

  it('returns one entry when tool count exceeds keepCount by 1', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 4);
    const result = sp.getContentToBeCleared(3);
    expect(result).toHaveLength(1);
  });

  it('returns the OLDEST entries (those that would be dropped first)', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 3);
    const result = sp.getContentToBeCleared(2);
    expect(result).toHaveLength(1);
    expect(result[0]!.toolName).toBe('tool_0'); // oldest
  });

  it('includes toolName, args, and snippet in each entry', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('financial_search', { ticker: 'AAPL', period: 'annual' }, '{"revenue": 123}');
    sp.addToolResult('web_search', { query: 'AAPL news' }, '{"results": []}');
    const result = sp.getContentToBeCleared(1);
    expect(result[0]!.toolName).toBe('financial_search');
    expect(result[0]!.args).toEqual({ ticker: 'AAPL', period: 'annual' });
    expect(result[0]!.snippet).toContain('revenue');
  });

  it('does not return already-cleared entries', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 5);
    // Clear 3, keeping 2
    sp.clearOldestToolResults(2);
    // Now we have 2 active — ask what would be cleared to keep 2 → none
    const result = sp.getContentToBeCleared(2);
    expect(result).toHaveLength(0);
  });

  it('truncates snippet to 600 chars', () => {
    const sp = new Scratchpad('test query');
    const longResult = 'x'.repeat(1200);
    sp.addToolResult('big_tool', {}, longResult);
    sp.addToolResult('other_tool', {}, 'small');
    const result = sp.getContentToBeCleared(1);
    expect(result[0]!.snippet.length).toBeLessThanOrEqual(600);
  });
});

// ---------------------------------------------------------------------------
// addContextSummary
// ---------------------------------------------------------------------------

describe('Scratchpad.addContextSummary', () => {
  it('persists a context_summary entry to the JSONL file', () => {
    const sp = new Scratchpad('test query');
    sp.addContextSummary('AAPL had $391B revenue in 2024');

    const output = sp.getToolResults();
    expect(output).toContain('AAPL had $391B revenue in 2024');
  });

  it('renders the summary under a [Prior Research Summary] heading', () => {
    const sp = new Scratchpad('test query');
    sp.addContextSummary('Revenue grew 12%');

    const output = sp.getToolResults();
    expect(output).toContain('[Prior Research Summary]');
    expect(output).toContain('Revenue grew 12%');
  });

  it('only the latest summary is rendered (earlier ones are superseded)', () => {
    const sp = new Scratchpad('test query');
    sp.addContextSummary('First summary');
    sp.addContextSummary('Second summary');

    const output = sp.getToolResults();
    // Only the latest is shown to the LLM; first is superseded by the merged second.
    expect(output).not.toContain('First summary');
    expect(output).toContain('Second summary');
  });
});

// ---------------------------------------------------------------------------
// getToolResults — integration of context_summary rendering
// ---------------------------------------------------------------------------

describe('Scratchpad.getToolResults — context_summary rendering', () => {
  it('shows [Prior Research Summary] when a context_summary entry exists', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 2);
    sp.clearOldestToolResults(1);
    sp.addContextSummary('Earlier: tool_0 returned value=0');

    const output = sp.getToolResults();
    expect(output).toContain('[Prior Research Summary]');
    expect(output).toContain('Earlier: tool_0 returned value=0');
  });

  it('does NOT show "[Tool result #N cleared]" when entries have been replaced by a summary', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 3);
    sp.clearOldestToolResults(2); // clears 1
    sp.addContextSummary('Summary for cleared result');

    const output = sp.getToolResults();
    expect(output).not.toContain('[Tool result #');
    expect(output).not.toContain('cleared from context');
  });

  it('still shows remaining (non-cleared) tool results alongside the summary', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 3);
    sp.clearOldestToolResults(2);
    sp.addContextSummary('Summary');

    const output = sp.getToolResults();
    expect(output).toContain('tool_1'); // kept
    expect(output).toContain('tool_2'); // kept
  });

  it('context_summary entries do not affect tool result indexing', () => {
    const sp = new Scratchpad('test query');
    addTools(sp, 2);
    const cleared = sp.clearOldestToolResults(1);
    expect(cleared).toBe(1);

    // After clearing 1, active count should be 1
    expect(sp.getActiveToolResultCount()).toBe(1);
  });

  it('returns empty string when only an init entry and no tools', () => {
    const sp = new Scratchpad('test query');
    expect(sp.getToolResults()).toBe('');
  });

  it('summary appears before remaining tool results in output', () => {
    const sp = new Scratchpad('test query');
    sp.addContextSummary('Condensed earlier results');
    sp.addToolResult('live_tool', {}, '{"price": 150}');

    const output = sp.getToolResults();
    const summaryPos = output.indexOf('Prior Research Summary');
    const toolPos = output.indexOf('live_tool');
    expect(summaryPos).toBeLessThan(toolPos);
  });
});

// ---------------------------------------------------------------------------
// collectSourceUrls
// ---------------------------------------------------------------------------

describe('Scratchpad.collectSourceUrls', () => {
  it('returns empty array when no tool results have URLs', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('get_market_data', { ticker: 'AAPL' }, JSON.stringify({ data: { price: 150 } }));
    expect(sp.collectSourceUrls()).toEqual([]);
  });

  it('extracts sourceUrls from top-level { sourceUrls } field', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('web_search', { query: 'AAPL' }, JSON.stringify({
      data: { results: [] },
      sourceUrls: ['https://example.com/a', 'https://example.com/b'],
    }));
    expect(sp.collectSourceUrls()).toEqual(['https://example.com/a', 'https://example.com/b']);
  });

  it('extracts sourceUrls from nested { data: { sourceUrls } } field', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('get_financials', { ticker: 'MSFT' }, JSON.stringify({
      data: { revenue: 200_000_000_000, sourceUrls: ['https://fmp.com/msft'] },
    }));
    expect(sp.collectSourceUrls()).toContain('https://fmp.com/msft');
  });

  it('deduplicates URLs across multiple tool results', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('web_search', {}, JSON.stringify({ sourceUrls: ['https://a.com', 'https://b.com'] }));
    sp.addToolResult('web_search', {}, JSON.stringify({ sourceUrls: ['https://b.com', 'https://c.com'] }));
    const urls = sp.collectSourceUrls();
    expect(urls).toContain('https://a.com');
    expect(urls).toContain('https://b.com');
    expect(urls).toContain('https://c.com');
    // Deduplicated: 'https://b.com' appears only once
    expect(urls.filter(u => u === 'https://b.com')).toHaveLength(1);
  });

  it('ignores non-http strings in sourceUrls', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('tool', {}, JSON.stringify({
      sourceUrls: ['https://valid.com', 'not-a-url', 'ftp://ftp.example.com'],
    }));
    const urls = sp.collectSourceUrls();
    expect(urls).toContain('https://valid.com');
    expect(urls).not.toContain('not-a-url');
    // ftp:// does not start with 'http' so it's excluded
    expect(urls).not.toContain('ftp://ftp.example.com');
  });

  it('handles tool results that are plain strings (not JSON objects)', () => {
    const sp = new Scratchpad('test query');
    sp.addToolResult('tool', {}, 'plain text result');
    expect(sp.collectSourceUrls()).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// One file per scratchpad
// ---------------------------------------------------------------------------

function filepathOf(sp: InstanceType<typeof Scratchpad>): string {
  return Object.getOwnPropertyDescriptor(sp, 'filepath')?.value as string;
}

describe('Scratchpad file', () => {
  it('gives two runs of the same query in the same second their own file', () => {
    const first = new Scratchpad('same query');
    first.addToolResult('tool_a', { ticker: 'AAA' }, JSON.stringify({ value: 1 }));
    const second = new Scratchpad('same query');

    expect(filepathOf(second)).not.toBe(filepathOf(first));
    expect(second.getToolResults()).not.toContain('tool_a');
  });
});

describe('Scratchpad entries', () => {
  it('serves accessors from memory instead of re-reading the file', () => {
    const sp = new Scratchpad('cached query');
    sp.addToolResult('tool_a', { ticker: 'AAA' }, JSON.stringify({ value: 1 }));
    writeFileSync(filepathOf(sp), '');

    expect(sp.hasToolResults()).toBe(true);
    expect(sp.getToolResults()).toContain('tool_a');
    expect(sp.getToolCallRecords()).toHaveLength(1);
  });
});

describe('Scratchpad retention', () => {
  const OLD = '2025-12-01-120000_aaaaaaaaaaaa_0011aabb.jsonl'; // 45 days before FIXED_TEST_DATE
  const RECENT = '2026-01-10-120000_bbbbbbbbbbbb_2233ccdd.jsonl';

  it('deletes run files older than 30 days and leaves recent and unrelated files', async () => {
    const dir = join(tmpDir, 'scratch');
    mkdirSync(dir);
    for (const name of [OLD, RECENT, 'notes.txt']) writeFileSync(join(dir, name), '{}\n');

    await pruneScratchpadDir(dir, FIXED_TEST_NOW_MS);

    expect(readdirSync(dir).sort()).toEqual([RECENT, 'notes.txt']);
  });

  it('prunes the scratchpad directory when a process creates its first scratchpad', async () => {
    const { Scratchpad: FreshScratchpad } = await import(`./scratchpad.js?retention=${nextTestId('module')}`) as typeof import('./scratchpad.js');
    const dir = join('.cramer-short', 'scratchpad');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, OLD), '{}\n');

    new FreshScratchpad('first run');
    for (let i = 0; i < 100 && existsSync(join(dir, OLD)); i++) await Bun.sleep(10);

    expect(existsSync(join(dir, OLD))).toBe(false);
  });
});
