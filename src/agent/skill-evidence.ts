import { z } from 'zod';
import { extractTickers } from '../memory/ticker-extractor.js';
import { parseToolCallData } from './query-router/types.js';
import type { ToolCallRecord } from './scratchpad.js';

const forecast = z.object({
  status: z.literal('ok'),
  manualSynthesisForbidden: z.literal(false).optional(),
  canonical: z.object({
    ticker: z.string(),
    currentPrice: z.number().positive(),
    horizon: z.number().int().positive(),
    diagnostics: z.object({ status: z.literal('ok'), manualSynthesisForbidden: z.literal(false).optional() }),
    scenarios: z.union([z.array(z.unknown()).nonempty(), z.record(z.string(), z.unknown()).refine(v => Object.keys(v).length > 0)]),
    actionSignal: z.object({ actionLevels: z.object({ stopLoss: z.number().positive(), targetPrice: z.number().positive() }).optional() }),
  }),
});

type Market = { question: string; probability: number; endDate?: string | null };

function marketContext(ticker: string, markov: ToolCallRecord | undefined, markets: Market[]): string {
  const raw = markov && parseToolCallData(markov);
  const snapshot = z.object({
    ticker: z.string(), currentPrice: z.number().positive(), horizon: z.number().positive(),
    diagnostics: z.object({ status: z.string() }),
  }).safeParse(raw?.canonical);
  const symbol = ticker.toUpperCase().replace(/-USD$/, '');
  const aliases = symbol === 'BTC' ? ['BTC', 'BITCOIN'] : symbol === 'ETH' ? ['ETH', 'ETHEREUM'] : [symbol];
  const lines = [
    `**${symbol} signal evidence**`,
    'Forecast unavailable. The Markov distribution is missing, mismatched or restricted, so we abstain from a combined probability and confidence interval.',
  ];
  if (snapshot.success && aliases.includes(snapshot.data.ticker.toUpperCase().replace(/-USD$/, ''))) {
    const { currentPrice, horizon, diagnostics } = snapshot.data;
    lines.push(`Spot at retrieval: $${currentPrice.toLocaleString('en-US', { maximumFractionDigits: 8 })} (Markov input, ${horizon} days, ${diagnostics.status}).`);
  }
  const unique = new Map<string, Market>();
  for (const market of markets) {
    const words = market.question.toUpperCase().split(/[^A-Z0-9.]+/);
    if (!aliases.some(alias => words.includes(alias)) || !Number.isFinite(market.probability) ||
        market.probability < 0 || market.probability > 1 || unique.has(market.question)) continue;
    unique.set(market.question, market);
  }
  lines.push('', '### Polymarket', 'These market-implied prices apply only to the quoted contracts. Different expiries and touch events are not interchangeable with terminal closes.');
  if (unique.size) {
    lines.push('', '| Signal | Probability | Source | Horizon |', '|---|---|---|---|');
    for (const m of [...unique.values()].slice(0, 6)) {
      const question = m.question.replace(/[|\r\n\u0000-\u001f]/g, ' ').slice(0, 300);
      const expiry = m.endDate?.match(/^\d{4}-\d{2}-\d{2}/)?.[0] ?? 'Check contract';
      lines.push(`| ${question} | ${Math.round(m.probability * 1000) / 10}% YES | Polymarket | ${expiry} |`);
    }
  } else {
    lines.push('No verified market quotes for this symbol were available.');
  }
  lines.push('', '**Bear case** — A price can touch a threshold and still close below it. The available evidence does not establish a downside probability or trade size.');
  return lines.join('\n');
}

/** An instruction load is never proof of a valuation or an actionable forecast. */
export function evidenceFallback(calls: ToolCallRecord[], query = '', markets: Market[] = []): string | null {
  const skills = calls.filter(c => c.tool === 'skill' && !/^Error:/i.test(c.result));
  const full = skills.find(c => c.args.skill === 'full-analysis');
  const trade = skills.find(c => ['position-sizing', 'swing-trade-setup'].includes(String(c.args.skill)));
  const request = full ?? trade ?? skills.find(c => c.args.skill === 'probability_assessment');
  if (!request) return null;
  const subject = String(request.args.args ?? query).trim();
  const ticker = (/^[a-z0-9.-]{1,15}$/i.test(subject) ? subject : extractTickers(subject)[0])?.toUpperCase();
  const matches = (value: unknown) => typeof value === 'string' && ticker !== undefined &&
    value.toUpperCase().replace(/-USD$/, '') === ticker.replace(/-USD$/, '');
  const params = request.args.params as Record<string, unknown> | undefined;
  const horizon = params?.horizon ?? query.match(/(\d+)[ -](?:trading )?days?\b/i)?.[1];
  const markov = calls.filter(c => c.tool === 'markov_distribution' &&
    matches(c.args.ticker) &&
    (!horizon || Number(c.args.horizon) === Number(horizon))).at(-1);
  const result = forecast.safeParse(markov && parseToolCallData(markov));
  const canonical = result.success ? result.data.canonical : null;
  const levels = canonical?.actionSignal.actionLevels;
  const isShort = /\b(?:short(?:ing)? (?:position|trade|on|for)|size a short|sell short)\b/i.test(query + ' ' + subject);
  const validStop = levels && canonical && (isShort
    ? levels.targetPrice < canonical.currentPrice && canonical.currentPrice < levels.stopLoss
    : levels.stopLoss < canonical.currentPrice && canonical.currentPrice < levels.targetPrice);
  const valid = canonical && ticker && matches(canonical.ticker) &&
    canonical.horizon === Number(markov?.args.horizon) && (!trade || validStop);
  if (!full) {
    if (!trade && !markov && !calls.some(c => c.tool === 'markov_distribution')) return null;
    if (valid) return null;
    if (!trade && ticker) return marketContext(ticker, markov, markets);
    return 'Forecast unavailable for this subject and horizon. No actionable signal or position size is supported.';
  }

  const missing: string[] = [];
  const cutoff = query.match(/as of\s+(\d{4}-\d{2}-\d{2})/i)?.[1] ?? new Date().toISOString().slice(0, 10);
  const assumptions = skills.filter(c => c.args.skill === 'dcf-valuation').at(-1)?.args.params as Record<string, unknown> | undefined;
  const dcf = calls.filter(c => c.tool === 'dcf_valuation').map(parseToolCallData)
    .find(d => d && !d.error && d.ticker === ticker && ticker && Number.isFinite(d.fairValuePerShare) &&
      Number.isFinite(d.wacc) && Number.isFinite(d.years) &&
      ['wacc', 'years', 'growth_rate', 'terminal_growth_rate'].every(key => {
        const field = key.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
        return assumptions?.[key] === undefined || Number(assumptions[key]) === d[field];
      }));
  if (!dcf) missing.push('DCF');
  const groups = new Map<string, Set<string>>();
  let risk = false;
  for (const call of calls) {
    const data = parseToolCallData(call);
    if (!data || data.error || !ticker) continue;
    if (call.tool === 'get_financials' && Array.isArray(data._observations)) {
      for (const item of data._observations) {
        if (typeof item?.ticker !== 'string' || typeof item.key !== 'string' || !data[item.key] ||
            !item.currency || !/^\d{4}-\d{2}-\d{2}$/.test(item.period) || item.period > cutoff) continue;
        const key = [item.key.slice(0, -item.ticker.length), item.period, item.currency].join('/');
        const symbols = groups.get(key) ?? new Set<string>();
        symbols.add(item.ticker);
        groups.set(key, symbols);
      }
    }
    if (call.tool === 'read_filings' && Array.isArray(data._filings)) {
      risk ||= data._filings.some(f => f?.ticker === ticker && f.accession_number &&
        data[f.accession_number] && /^\d{4}-\d{2}-\d{2}$/.test(f.filing_date) && f.filing_date <= cutoff);
    }
  }
  if (!ticker || ![...groups.values()].some(group => group.has(ticker) && group.size > 1)) missing.push('comparable financials');
  if (!risk) missing.push('dated filing evidence for the short thesis');
  if (!valid) missing.push('probability');
  if (!missing.length) return null;
  return [`${ticker ?? 'Requested subject'} research is partial. Evidence unavailable for ${missing.join(', ')}.`,
    dcf ? `${ticker} DCF fair value per share: ${Number(dcf.fairValuePerShare).toFixed(2)} (WACC ${dcf.wacc}, ${dcf.years} years).` : '',
    'A combined rating is withheld.'].filter(Boolean).join('\n');
}

export function verifyInlineLinks(answer: string, urls: string[]): string {
  const known = new Set(urls);
  return answer.replace(/\[([^\]]*)\]\((https?:\/\/[^)]+)\)/gi,
    (link, label, url) => known.has(url) ? link : label + ' (source unverified)');
}
