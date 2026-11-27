import { describe, expect, it } from 'bun:test';
import { conformal, dsBounds, quantileOf } from './deepseek-forecast-probe.js';

const day = (i: number) => new Date(Date.UTC(2026, 6, 1 + i)).toISOString().slice(0, 10);

describe('deepseek-forecast-probe scoring', () => {
  it('reads percentiles from a survival curve', () => {
    const dist: [number, number][] = [[90, 1], [100, 0.5], [110, 0]];
    expect(quantileOf(dist, 0.5)).toBeCloseTo(100);
    expect(quantileOf(dist, 0.75)).toBeCloseTo(105);
  });

  it("pairs DeepSeek's 1st/99th percentiles with the 98% level, not 99%", () => {
    const f = { p_up: 0.5, q01: -9, q025: -7, q05: -5, q25: -2, q50: 0, q75: 2, q95: 5, q975: 7, q99: 9 };
    const b = dsBounds(f, 1);
    expect(b[0]![0]).toBeCloseTo(-0.05);
    expect(b[2]![0]).toBeCloseTo(-0.09);
    expect(b[2]![1]).toBeCloseTo(0.09);
  });

  it('widens by past misses already resolved at the origin and skips origins with too few', () => {
    const rows = Array.from({ length: 40 }, (_, i) => ({
      date: day(i), b: [[0, 0], [0, 0], [0, 0]] as [number, number][], p: 0.5, y: 1, up: 1,
    }));
    const out = conformal(rows, 28);
    // Origin i has origins 0..i-7 resolved (7-day horizon), so the first with 28 is i = 34.
    expect(out[0]!.date).toBe(day(34));
    expect(out[0]!.b[0]).toEqual([-1, 1]);
    expect(out[0]!.p).toBeCloseTo(0.99);
  });
});
