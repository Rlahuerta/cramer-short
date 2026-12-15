import { createHash } from 'node:crypto';
import type { MemoryDatabase, FinancialInsightRecord } from './database.js';
import type { EdgeRelation, RoutingResult } from './financial-tags.js';

// ---------------------------------------------------------------------------
// TTL definitions (milliseconds). Controls how long each category of insight
// remains valid before it is filtered out from recall and search results.
// ---------------------------------------------------------------------------
const TTL_ANALYST_MS = 7 * 24 * 3600 * 1000;    // 7 days  — analyst estimates / consensus
const TTL_VALUATION_MS = 90 * 24 * 3600 * 1000;  // 90 days — DCF / thesis / risk
const TTL_DEFAULT_MS = 60 * 24 * 3600 * 1000;    // 60 days — everything else

export function getTtlMs(tags: string[]): number {
  if (tags.includes('analysis:consensus')) return TTL_ANALYST_MS;
  if (tags.some((t) => ['analysis:valuation', 'analysis:thesis', 'analysis:risk'].includes(t)))
    return TTL_VALUATION_MS;
  if (tags.some((t) => t.startsWith('routing:'))) return TTL_ANALYST_MS;
  return TTL_DEFAULT_MS;
}

export function isExpired(insight: { tags: string[]; updatedAt?: number; createdAt?: number }, nowMs = Date.now()): boolean {
  const ttl = getTtlMs(insight.tags);
  const lastUpdate = insight.updatedAt ?? insight.createdAt ?? 0;
  return nowMs - lastUpdate > ttl;
}

export function isInsightRowExpired(row: FinancialInsightRecord, nowMs = Date.now()): boolean {
  const tags = JSON.parse(row.tags || '[]') as string[];
  return isExpired({ tags, updatedAt: row.updated_at, createdAt: row.created_at }, nowMs);
}

export interface FinancialInsight {
  id?: number;
  ticker: string;
  exchange?: string;
  sector?: string;
  tags: string[];
  content: string;
  routing?: RoutingResult;
  source?: string;
  namespace?: string;
  createdAt?: number;
  updatedAt?: number;
}

export interface RelatedInsight {
  insight: FinancialInsight;
  relation: string;
  confidence: number;
}

function rowToInsight(row: FinancialInsightRecord): FinancialInsight {
  return {
    id: row.id,
    ticker: row.ticker,
    exchange: row.exchange ?? undefined,
    sector: row.sector ?? undefined,
    tags: JSON.parse(row.tags || '[]') as string[],
    content: row.content,
    routing: (row.routing as RoutingResult) ?? undefined,
    source: row.source ?? undefined,
    namespace: row.namespace ?? undefined,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

export function computeHash(ticker: string, content: string, namespace?: string | null): string {
  return createHash('sha256').update(JSON.stringify([ticker.toUpperCase(), namespace ?? null, content])).digest('hex');
}

export class FinancialMemoryStore {
  constructor(private readonly db: MemoryDatabase) {}

  async storeInsight(params: Omit<FinancialInsight, 'id' | 'createdAt' | 'updatedAt'>): Promise<number> {
    const contentHash = computeHash(params.ticker, params.content, params.namespace);
    return this.db.upsertInsight({
      ticker: params.ticker,
      exchange: params.exchange,
      sector: params.sector,
      tags: JSON.stringify(params.tags),
      content: params.content,
      contentHash,
      routing: params.routing,
      source: params.source,
      namespace: params.namespace,
    });
  }

  recallByTicker(ticker: string, namespace?: string): FinancialInsight[] {
    const results = this.db.searchInsightsByTicker(ticker).map(rowToInsight).filter((i) => !isExpired(i));
    if (namespace !== undefined) {
      return results.filter((i) => (i.namespace ?? null) === namespace);
    }
    return results;
  }

  search(
    query: string,
    options?: { tags?: string[]; ticker?: string; maxResults?: number; namespace?: string },
  ): FinancialInsight[] {
    const limit = options?.maxResults ?? 6;
    const matches: FinancialInsight[] = [];
    for (let offset = 0; matches.length < limit; offset += 64) {
      const rows = this.db.searchInsightsFts(query, 64, options, offset);
      for (const row of rows) {
        const insight = rowToInsight(row);
        if (!isExpired(insight) && (!options?.tags?.length || options.tags.some(tag => insight.tags.includes(tag)))) {
          matches.push(insight);
        }
      }
      if (rows.length < 64) break;
    }
    return matches.slice(0, limit);
  }

  getRouting(ticker: string, namespace?: string): RoutingResult | null {
    const insights = this.recallByTicker(ticker, namespace);
    const sorted = insights.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    for (const insight of sorted) {
      if (insight.routing && Date.now() - (insight.updatedAt ?? 0) <= TTL_ANALYST_MS) return insight.routing;
    }
    return null;
  }

  previewDeletion(ticker: string, namespace?: string, id?: number) {
    const rows = this.db.searchInsightsByTicker(ticker)
      .filter(row => (namespace === undefined || row.namespace === namespace) && (id === undefined || row.id === id))
      .sort((a, b) => a.id - b.id);
    if (!rows.length) throw new Error('No matching insights. Refresh the preview.');
    const ids = rows.map(row => row.id);
    const edges = new Map(ids.flatMap(key => this.db.getEdgesForInsight(key)).map(edge => [edge.id, edge]));
    const version = createHash('sha256').update(JSON.stringify([rows, [...edges.values()]])).digest('hex');
    return { version, ids, edges: edges.size };
  }

  forget(ticker: string, namespace: string | undefined, id: number | undefined, version: string): void {
    const { ids } = this.previewDeletion(ticker, namespace, id);
    this.db.deleteInsights(ids, () => {
      if (this.previewDeletion(ticker, namespace, id).version !== version) throw new Error('Insights changed after preview');
    });
  }

  reconcileWatchlist(expected: Map<string, string>): void {
    this.db.reconcileWatchlist(expected);
  }

  addEdge(sourceId: number, targetId: number, relation: EdgeRelation, confidence = 1.0): void {
    this.db.addEdge(sourceId, targetId, relation, confidence);
  }

  getRelatedInsights(insightId: number, ticker?: string): RelatedInsight[] {
    const root = this.db.getInsightById(insightId);
    if (!root || isInsightRowExpired(root)) return [];
    const edges = this.db.getEdgesForInsight(insightId);
    const results: RelatedInsight[] = [];
    for (const edge of edges) {
      const otherId = edge.source_id === insightId ? edge.target_id : edge.source_id;
      const row = this.db.getInsightById(otherId);
      if (row && !isInsightRowExpired(row) && row.namespace === root.namespace &&
          (!ticker || row.ticker.toUpperCase() === ticker.toUpperCase())) {
        results.push({ insight: rowToInsight(row), relation: edge.relation, confidence: edge.confidence });
      }
    }
    return results;
  }

  /** Format recent insights as compact context text for system prompt injection. */
  static formatForContext(insights: FinancialInsight[], limit = 10): string {
    return insights
      .slice(0, limit)
      .map((i) => {
        const routing = i.routing ? ` [${i.routing}]` : '';
        const excerpt = i.content.length > 120 ? `${i.content.slice(0, 120)}…` : i.content;
        return `- **${i.ticker}**${routing}: ${excerpt}`;
      })
      .join('\n');
  }
}
