import { expect, it } from 'bun:test';
import { evidenceFallback, verifyInlineLinks } from './skill-evidence.js';

const skill = (name: string) => ({ tool: 'skill', args: { skill: name, args: 'ABC' }, result: 'instructions' });
const forecast = (status: string, ticker = 'ABC') => ({
  tool: 'markov_distribution', args: { ticker, horizon: 14 },
  result: JSON.stringify({ data: { status: 'ok', canonical: {
    ticker, currentPrice: 12, horizon: 14, diagnostics: { status }, actionSignal: { actionLevels: { stopLoss: 10, targetPrice: 15 } }, scenarios: [{ probability: 1 }],
  } } }),
});

it('blocks unsupported trade instructions even when outer status is ok', () => {
  for (const name of ['position-sizing', 'swing-trade-setup', 'probability_assessment']) {
    expect(evidenceFallback([skill(name), forecast('context_only')])).toContain('unavailable');
    expect(evidenceFallback([skill(name), forecast('ok', 'XYZ')])).toContain('unavailable');
    expect(evidenceFallback([skill(name), forecast('ok')])).toBeNull();
  }
});

it('does not count instruction loads as full report evidence', () => {
  const calls = ['full-analysis', 'dcf-valuation', 'peer-comparison', 'short-thesis', 'probability_assessment'].map(skill);
  expect(evidenceFallback(calls)).toContain('DCF');
  expect(evidenceFallback([...calls, forecast('ok')])).toContain('partial');
});

it('keeps verified citations without accepting an unrelated inline URL', () => {
  const answer = verifyInlineLinks('[ok](https://a.example) [bad](https://b.example)', ['https://a.example']);
  expect(answer).toContain('[ok](https://a.example)');
  expect(answer).not.toContain('https://b.example');
});

it('rejects invalid risk geometry and mismatched horizons', () => {
  const quote = forecast('ok');
  expect(evidenceFallback([skill('position-sizing'), quote], 'size a short for ABC')).toContain('unavailable');
  expect(evidenceFallback([skill('position-sizing'), quote], 'ABC 7-day outlook')).toContain('unavailable');
  const equalStop = { ...quote, result: quote.result.replace('"stopLoss":10', '"stopLoss":12') };
  expect(evidenceFallback([skill('position-sizing'), equalStop])).toContain('unavailable');
});

it('requires comparable periods, a matching DCF scenario and filings published by cutoff', () => {
  const calls = ['full-analysis', 'dcf-valuation', 'peer-comparison', 'short-thesis', 'probability_assessment'].map(skill);
  const data = (tool: string, value: object) => ({ tool, args: {}, result: JSON.stringify({ data: value }) });
  const report = (period: string, date: string, wacc: number) => evidenceFallback([
    ...calls, forecast('ok'),
    { ...skill('dcf-valuation'), args: { ...skill('dcf-valuation').args, params: { wacc: 0.1 } } },
    data('dcf_valuation', { ticker: 'ABC', fairValuePerShare: 32, years: 5, wacc }),
    data('get_financials', {
      ratios_ABC: { pe: 10 }, ratios_XYZ: { pe: 11 },
      _observations: [
        { ticker: 'ABC', key: 'ratios_ABC', period: '2025-12-31', currency: 'USD' },
        { ticker: 'XYZ', key: 'ratios_XYZ', period, currency: 'USD' },
      ],
    }),
    data('read_filings', { accession: { risk: 'debt' }, _filings: [{ ticker: 'ABC', accession_number: 'accession', filing_date: date }] }),
  ], 'Full analysis of ABC as of 2026-03-01');
  expect(report('2025-12-31', '2026-02-01', 0.1)).toBeNull();
  expect(report('2024-12-31', '2026-02-01', 0.1)).toContain('comparable');
  expect(report('2025-12-31', '2026-04-01', 0.1)).toContain('filing');
  expect(report('2025-12-31', '2026-02-01', 0.2)).toContain('DCF');
});

it('matches USD crypto pairs while rejecting other assets and expiries', () => {
  const request = { ...skill('probability_assessment'), args: { skill: 'probability_assessment', args: 'BTC' } };
  expect(evidenceFallback([request, forecast('ok', 'BTC-USD')], 'BTC 14 days')).toBeNull();
  expect(evidenceFallback([request, forecast('ok', 'ETH-USD')], 'BTC 14 days')).toContain('unavailable');
  expect(evidenceFallback([request, forecast('ok', 'BTC-USD')], 'BTC 7 days')).toContain('unavailable');
});

it('retains independently quoted markets and spot when a forecast is context only', () => {
  const request = { ...skill('probability_assessment'), args: { skill: 'probability_assessment', args: 'BTC' } };
  const output = evidenceFallback([request, forecast('context_only', 'BTC-USD')], 'BTC 14 days', [
    { question: 'Will Bitcoin reach $80000?', probability: 0.41, endDate: '2027-01-01' },
    { question: 'Will Bitcoin reach $80000?', probability: 0.41 },
    { question: 'Will Ethereum exceed $5000?', probability: 0.61 },
  ]);
  expect(output).toContain('Markov');
  expect(output).toContain('$12');
  expect(output?.match(/41% YES/g)).toHaveLength(1);
  expect(output).not.toContain('Ethereum');
  expect(output).not.toContain('stopLoss');
  expect(output).toContain('abstain');
});
