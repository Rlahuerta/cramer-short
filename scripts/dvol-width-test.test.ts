import { describe, expect, it } from 'bun:test';
import { rescale, sigmaOf, widthRatio } from './dvol-width-test.js';

// Survival falls linearly from 1 at 80 to 0 at 120: median 100.
const row = {
  date: '2025-01-01', realized: 100, p: 0.625, lo: [90, 85, 80], hi: [110, 115, 120],
  dist: [[80, 1], [90, 0.75], [100, 0.5], [110, 0.25], [120, 0]] as [number, number][],
};

describe('dvol-width-test', () => {
  it('reads the forecast sigma from its 90% range', () => {
    expect(sigmaOf(row)).toBeCloseTo((Math.log(110) - Math.log(90)) / (2 * 1.6448536), 6);
  });

  it('moves the width from the forecast sigma (w = 0) to c x the DVOL sigma (w = 1)', () => {
    expect(widthRatio(0.04, 0.06, 0.8, 0)).toBeCloseTo(1, 9);
    expect(widthRatio(0.04, 0.06, 0.8, 1)).toBeCloseTo((0.8 * 0.06) / 0.04, 9);
    expect(widthRatio(0.04, 0.06, 0.8, 0.5)).toBeCloseTo(Math.sqrt((0.8 * 0.06) / 0.04), 9);
  });

  it('leaves the forecast unchanged at k = 1', () => {
    const r = rescale(row, 95, 1);
    expect(r.lo.map(Math.exp)).toEqual(row.lo.map((x) => expect.closeTo(x, 9)) as never);
    expect(r.hi.map(Math.exp)).toEqual(row.hi.map((x) => expect.closeTo(x, 9)) as never);
    expect(r.p).toBeCloseTo(0.625, 9);
  });

  it('scales every range around the log median and moves P(up) the same way', () => {
    const r = rescale(row, 95, 2);
    expect(r.lo[0]!).toBeCloseTo(Math.log(100) + 2 * (Math.log(90) - Math.log(100)), 9);
    expect(r.hi[2]!).toBeCloseTo(Math.log(100) + 2 * (Math.log(120) - Math.log(100)), 9);
    // P(up) = P(price > 95): the origin maps to exp((ln 95 + ln 100) / 2) ~ 97.47 on the original curve.
    expect(r.p).toBeCloseTo(0.5 + ((100 - Math.sqrt(9500)) / 10) * 0.25, 6);
  });
});
