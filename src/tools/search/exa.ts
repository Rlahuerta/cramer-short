import { authorizeSearch } from '../search/policy.js';
import { DynamicStructuredTool } from '@langchain/core/tools';
import { ExaSearchResults } from '@langchain/exa';
import Exa from 'exa-js';
import { z } from 'zod';
import { formatToolResult, parseSearchResults, wrapSearchResults } from '../types.js';
import { getEnv, hasEnv } from '../../utils/env.js';
import { logger } from '../../utils/logger.js';
import { tavilySearch } from './tavily.js';

// Lazily initialized to avoid errors when API key is not set
let exaTool: { invoke: (query: string) => Promise<unknown> } | null = null;
type ExaSearchResultsOptions = ConstructorParameters<typeof ExaSearchResults>[0];

function createLangChainExaClient(apiKey: string): ExaSearchResultsOptions['client'] {
  // exa-js@2.x (root) vs exa-js@1.x (inside @langchain/exa) have
  // incompatible private fields but are compatible at runtime.
  const compatibleClient: unknown = new Exa(apiKey);
  return compatibleClient as ExaSearchResultsOptions['client'];
}

function getExaTool(): { invoke: (query: string) => Promise<unknown> } {
  if (!exaTool) {
    const apiKey = getEnv('EXASEARCH_API_KEY')?.trim();
    if (!apiKey) {
      throw new Error('EXASEARCH_API_KEY is required to use Exa search');
    }
    exaTool = new ExaSearchResults({
      client: createLangChainExaClient(apiKey),
      searchArgs: { numResults: 5, highlights: true },
    });
  }
  return exaTool!;
}

/**
 * LangChain web-search tool backed by Exa when EXASEARCH_API_KEY is configured.
 */
export const exaSearch = new DynamicStructuredTool({
  name: 'web_search',
  description:
    'Search the web for current information on any topic. Returns relevant search results with URLs and content snippets.',
  schema: z.object({
    query: z.string().max(10_000).describe('The search query to look up on the web'),
  }),
  func: async (input) => {
    authorizeSearch(input.query);
    try {
      const result = await getExaTool().invoke(input.query);
      const { parsed, urls } = parseSearchResults(result);
      return formatToolResult(wrapSearchResults(parsed), urls);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      logger.error(`[Exa API] error: ${message}`);
      // web_search registers one provider; when Exa fails (quota, 402, timeout), try Tavily before giving up.
      if (hasEnv('TAVILY_API_KEY')) return tavilySearch.invoke({ query: input.query });
      throw new Error(`[Exa API] ${message}`);
    }
  },
});
