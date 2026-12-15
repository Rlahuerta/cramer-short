import { expect, it } from 'bun:test';
import { authorizeSearch, createSearchPolicy, withSearchPolicy } from './policy.js';

it('shares budget across simultaneous provider fallbacks but isolates queries', async () => {
  const policy = createSearchPolicy('ABC latest news');
  const results = await Promise.allSettled([1, 2, 3].map(() => withSearchPolicy(policy, async () => {
    await Promise.resolve();
    authorizeSearch('ABC release');
  })));
  expect(results.filter(result => result.status === 'fulfilled')).toHaveLength(2);
  expect(() => withSearchPolicy(createSearchPolicy('offline only'), () => authorizeSearch('ABC'))).toThrow();
  expect(() => withSearchPolicy(createSearchPolicy('ABC'), () => authorizeSearch('ABC'))).not.toThrow();
});

it('blocks holdings and balance data before dispatch', () => {
  for (const q of ['My portfolio balance $12500', 'ABC 500 shares', 'account number 12345678']) {
    expect(() => withSearchPolicy(createSearchPolicy(q), () => authorizeSearch(q))).toThrow();
  }
});
