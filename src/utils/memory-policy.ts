import { getSetting } from './config.js';

export function memoryAllowed(runEnabled?: boolean): boolean {
  return runEnabled !== false && getSetting<{ enabled?: boolean }>('memory', {})?.enabled !== false;
}

export function isScopedResearch(call: { tool: string }): boolean {
  return ['store_financial_insight', 'recall_financial_context', 'memory_update', 'memory_search',
    'memory_get', 'get_market_data', 'get_financials', 'read_filings', 'web_search', 'web_fetch', 'browser', 'x_search'].includes(call.tool);
}
