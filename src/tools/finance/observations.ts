/** Record the provider that actually returned a nonempty payload, including fallbacks. */
export function addObservation(data: Record<string, unknown>, key: string, ticker: string | undefined, urls: string[]): import('../../utils/api-routing-cache.js').ApiPreference | undefined {
  const value = data[key];
  if (!ticker || !value || typeof value !== 'object' || 'error' in value || !Object.keys(value).length) return;
  const hosts = new Set(urls.flatMap(url => {
    try { return [new URL(url).hostname]; } catch { return []; }
  }));
  const provider = [...hosts].some(h => /(^|\.)yahoo\.com$/.test(h)) ? 'yahoo'
    : hosts.has('financialmodelingprep.com') ? 'fmp'
    : hosts.has('api.financialdatasets.ai') ? 'financial-datasets'
    : hosts.has('robinhood.com') ? 'robinhood' : undefined;
  if (!provider) return;
  const observations = (data._observations ??= []) as unknown[];
  const latest = Array.isArray(value) ? value[0] : value as Record<string, unknown>;
  observations.push({
    ticker: ticker.toUpperCase(), key, provider, observedAt: Date.now(),
    period: latest?.report_period ?? latest?.date, currency: latest?.currency,
  });
  return provider;
}
