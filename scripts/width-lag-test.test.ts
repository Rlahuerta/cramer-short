import { describe, expect, it } from 'bun:test';
import { trailingVol } from './width-lag-test.js';

describe('width-lag-test', () => {
  it('is the root mean square of the w daily log returns ending at the origin', () => {
    const closes = [100, 110, 99, 99, 108.9];
    const r = [Math.log(1.1), Math.log(0.9), 0, Math.log(1.1)];
    expect(trailingVol(closes, 4, 2)).toBeCloseTo(Math.sqrt((r[2]! ** 2 + r[3]! ** 2) / 2), 12);
    expect(trailingVol(closes, 4, 4)).toBeCloseTo(Math.sqrt(r.reduce((s, x) => s + x * x, 0) / 4), 12);
  });

  it('needs w returns before the origin', () => {
    expect(trailingVol([100, 101, 102], 2, 3)).toBeUndefined();
    expect(trailingVol([100, 101, 102], 2, 2)).toBeDefined();
  });
});
