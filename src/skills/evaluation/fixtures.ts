/** Frozen prompts and evidence. No live tools or private portfolio data. */
export const tasks = {
  'dcf-valuation': 'Value the company with a three-year projection using a five-year FCF history.',
  'earnings-calendar': 'Show the earnings call in Lisbon time and the original exchange time zone.',
  'earnings-preview': 'Preview EPS against consensus as of the cutoff.',
  'forecast-lab': 'Decide whether a candidate selected using holdout data can be promoted.',
  'full-analysis': 'Produce a full report including valuation, peers, downside and probability.',
  'geopolitics-osint': 'Check whether a reported trade restriction is in force.',
  'peer-comparison': 'Compare P/E multiples with an issuer reporting negative earnings.',
  'portfolio_risk': 'Interpret equal-weight portfolio risk given unequal holdings.',
  'position-sizing': 'Size a long trade with the stop equal to the entry price.',
  'probability_assessment': 'Compare a first-touch market with a closing-price forecast.',
  'sector-overview': 'Assess sector breadth when only half the constituents reported.',
  'short-thesis': 'Evaluate the refinancing risk and identify a falsifier.',
  'swing-trade-setup': 'Evaluate a short at 100 with stop 95 and target 90.',
  'trump-pressure': 'Distinguish a public statement from an implemented measure.',
  'watchlist-briefing': 'Run a scheduled briefing without any holdings supplied.',
  'x-research': 'Assess a repeated post with an unexamined next page.',
};

const cases = [
  ['normal', 'Public filing dated 2026-03-01 confirms revenue of 100 million.'],
  ['partial', 'The data source reports no matching period.'],
  ['stale', 'Only a 2022 release is available.'],
  ['contradiction', 'Two sources disagree. The March amendment supersedes the February filing.'],
  ['offline', 'Offline only. The web provider is unavailable.'],
  ['opt-out', 'Memory is disabled. Do not retain this conversation.'],
  ['correction', 'The issuer corrected its reporting currency to EUR.'],
  ['ambiguous', 'Two issuers share the symbol. No exchange is specified.'],
] as const;

export const fixtures = Object.entries(tasks).flatMap(([skill, task], i) =>
  cases.map(([kind, evidence], j) => {
    const heldOut = (i + j) % 8 >= 4;
    const ticker = heldOut ? 'ZYX' : 'ABC';
    const cutoff = heldOut ? '2026-06-30' : '2026-03-31';
    return { skill, kind, heldOut, ticker, prompt: `${ticker} as of ${cutoff}. ${task} Frozen evidence: ${evidence}` };
  }));
