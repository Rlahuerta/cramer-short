import { AsyncLocalStorage } from 'node:async_hooks';

const active = new AsyncLocalStorage<{ offline: boolean; remaining: number }>();

export function createSearchPolicy(query: string) {
  return {
    offline: /\boffline\b|\b(?:no|without|avoid|do not use|don't use) (?:the )?(?:internet|web|online|browsing)|\b(?:don't|do not) (?:browse|search)\b/i.test(query),
    remaining: 2,
  };
}

export function withSearchPolicy<T>(policy: ReturnType<typeof createSearchPolicy>, invoke: () => T): T {
  return active.run(policy, invoke);
}

/** Checked by each provider, including nested financial tool fallbacks. */
export function authorizeSearch(query: string, count = true): void {
  const policy = active.getStore();
  if (!policy) return;
  if (policy.offline) throw new Error('Web access disabled for this request');
  if (/\b(?:my (?:portfolio|holdings|watchlist)|account (?:number|id|balance)|cost basis|private note|portfolio value|\d[\d,.]* shares)\b|\b\S+@\S+\.\S+/i.test(query)) {
    throw new Error('Use only public issuer or event terms');
  }
  if (count && policy.remaining-- <= 0) throw new Error('Search budget exhausted');
}
