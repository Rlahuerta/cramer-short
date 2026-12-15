import { MemoryManager } from './index.js';
import { autoStoreFromRunCore, seedWatchlistEntriesCore, type WatchlistEntryLike } from './auto-store-core.js';
import type { ToolCallRecord } from '../agent/scratchpad.js';

export { extractTickers, type WatchlistEntryLike } from './auto-store-core.js';

export async function seedWatchlistEntries(
  entries: WatchlistEntryLike[],
  getManager = () => MemoryManager.get(),
): Promise<void> {
  await seedWatchlistEntriesCore(entries, getManager);
}

export async function autoStoreFromRun(
  query: string,
  answer: string,
  toolCalls: ToolCallRecord[],
  getManager = () => MemoryManager.get(),
): Promise<void> {
  await autoStoreFromRunCore(query, answer, toolCalls, getManager);
}
