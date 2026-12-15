---
name: full-analysis
description: >
  Flagship comprehensive investment analysis that chains four sub-skills into one
  structured report: DCF valuation (intrinsic value), peer comparison (relative
  value), short thesis (bear case risks), and probability assessment (outcome
  odds). Use when the user wants a complete, multi-angle view of a stock — e.g.,
  "full analysis of AAPL", "complete investment report for NVDA", "is X worth
  buying?", or any request for thorough fundamental + probabilistic analysis.
---

# Full Analysis Skill

## Evidence checks

Share verified issuer filings across the four sections. Search for a guidance amendment only if it resolves a conflict. Require dated filings for the bear case, aligned peer financials, a typed valuation and a canonical forecast. Separate valuation and trading horizons. Issue a partial report listing missing evidence and withhold a combined rating when coverage is incomplete.
Use `web_search` only for an unresolved public fact or an explicit request.
If unavailable, identify the gap and rely on dated, verified evidence.


## Purpose
Orchestrate four sub-skills into a single, well-structured investment report.
Each sub-skill is invoked in sequence, and its findings feed the next stage.

## Required first step: load the four sub-skills

This skill only says how to combine the sub-skills; each sub-skill says how to do its own analysis and
which data tools to use. Before any other tool call, call the `skill` tool once per sub-skill, all four
in the same turn:

- `skill({ "skill": "dcf-valuation", "args": "<TICKER>" })`
- `skill({ "skill": "peer-comparison", "args": "<TICKER>" })`
- `skill({ "skill": "short-thesis", "args": "<TICKER>" })`
- `skill({ "skill": "probability_assessment", "args": "<TICKER>" })`

Do not write any section from your own judgment instead. Skipping a sub-skill skips its data tools; for
example, the probability section must come from probability_assessment's Polymarket and Markov signals,
not from weights you choose.

---

## Workflow

### Step 1 — Identify the subject
Extract the ticker symbol (and company name if given). If multiple tickers are
mentioned, prompt for clarification unless the request is clearly comparative.

### Step 2 — DCF Valuation
Follow the `dcf-valuation` skill loaded above, for the ticker.

Follow every step in that skill exactly. Key outputs to capture:
- Intrinsic value per share (base case)
- Upside / downside vs. current price (%)
- Key WACC and terminal growth assumptions
- Sensitivity table (bull / base / bear intrinsic values)

### Step 2.5 — RIM Cross-Check

The `dcf-valuation` skill now produces a Residual Income Model (RIM) fair
value alongside the DCF via the `rim_valuation` tool. Capture both:

- **DCF fair value** (from Step 2)
- **RIM fair value** (from `dcf-valuation` Step 5)
- **Divergence** = `|RIM − DCF| / DCF × 100`
  - Divergence ≤ 20% → the two models agree; report RIM as confirmation of
    the DCF base case.
  - Divergence > 20% → surface as a caveat and treat the DCF base case as
    lower-confidence. Common causes: aggressive revenue recognition, large
    one-time items, high-P/B vs. deep-value book-value effects, wrong Ke
    (RIM discounts at Ke, not WACC).

This step adds no extra tool calls — the RIM cross-check is part of the
`dcf-valuation` skill's own Step 5.

### Step 3 — Peer Comparison
Follow the `peer-comparison` skill loaded above, for the ticker.

Follow every step in that skill exactly. Key outputs to capture:
- Valuation multiples vs. median peer (P/E, EV/EBITDA, P/S)
- Growth premium or discount (%)
- Quality score relative to peers (ROIC, margin profile)
- Overall relative attractiveness (cheap / fair / expensive vs. peers)

### Step 4 — Short Thesis (Bear Case)
Follow the `short-thesis` skill loaded above, for the ticker.

Follow every step in that skill exactly. Key outputs to capture:
- Top 3 bear-case catalysts
- Bear-case price target
- Key risk timeline (when the risks could materialise)

### Step 5 — Probability Assessment
Follow the `probability_assessment` skill loaded above, for the ticker (or the central investment
question, e.g., "Will AAPL trade above its DCF fair value in 12 months?").

Follow every step in that skill exactly. Key outputs to capture:
- Canonical probability for the matched event if available, otherwise the abstention reason
- Signal breakdown (Polymarket, analyst consensus, sentiment, base rate)
- Confidence level (low / medium / high) and key uncertainty drivers

---

## Final Report Structure

Combine all findings into this template:

```
# Full Investment Analysis: [TICKER] — [COMPANY NAME]
*Generated: [DATE]*

---

## 1. Snapshot
| Metric | Value |
|--------|-------|
| Current Price | $X |
| Market Cap | $X B |
| Sector / Industry | ... |
| 52-Week Range | $X – $X |

---

## 2. DCF Valuation
- **Intrinsic Value (base case):** $X.XX per share
- **Upside / downside vs. current price:** +/- X%
- **WACC:** X% | **Terminal growth:** X%
- **Reverse-DCF implied growth:** X.X% (vs. fundamental X.X% — [over/under]valued signal)

| Scenario | Intrinsic Value | vs. Current Price |
|----------|----------------|-------------------|
| Bull | $X | +X% |
| Base | $X | +/-X% |
| Bear | $X | -X% |
| **RIM intrinsic value** | **$X.XX** | **divergence vs DCF: +/-X%** |

*Key assumptions: [list 2–3 most important ones]*

---

## 3. Peer Comparison
| Metric | [TICKER] | Peer Median | Premium / Discount |
|--------|----------|-------------|-------------------|
| P/E (NTM) | X× | X× | ±X% |
| EV/EBITDA | X× | X× | ±X% |
| Revenue Growth | X% | X% | ±X pp |
| ROIC | X% | X% | ±X pp |

*Verdict: [cheap / fair / expensive] vs. peers — [1-sentence rationale]*

---

## 4. Bear Case (Short Thesis)
**Bear-case price target:** $X (−X% from current)

Top risks:
1. [Risk 1] — *Timeline: [when]*
2. [Risk 2] — *Timeline: [when]*
3. [Risk 3] — *Timeline: [when]*

---

## 5. Probability Assessment
**Central question:** Will [TICKER] outperform / reach $X in [horizon]?

| Signal | Reading | Horizon | Source and date |
|--------|---------|---------|-----------------|
| Matched prediction market | YES probability or unavailable | Settlement | Resolution rules |
| Canonical forecast | Probability or abstention | Forecast period | Tool diagnostics |
| Historical base rate | Observed frequency | Sample period | Dataset |

Keep context-only signals separate. Never assign weights or infer odds from unrelated events.
For a partial report omit the overall verdict and name the missing evidence.

---

## 6. Overall Verdict

| Dimension | Assessment |
|-----------|-----------|
| Intrinsic value | [Undervalued / Fair / Overvalued] by X% |
| Relative value | [Cheap / Fair / Expensive] vs. peers |
| Bear-case risk | [Low / Medium / High] |
| Bull probability | X% |
| DCF ↔ RIM convergence | [Convergent (≤20% divergence) / Divergent (>20%)] — [boosts / reduces] confidence in the base case |

**Bottom line:** [2–3 sentence investment conclusion integrating all four
dimensions — include the biggest single reason to buy AND the biggest single
reason to avoid]

*Confidence: [Low / Medium / High] — [one-sentence caveat about key unknown]*
```

---

## Important Notes

- **Do not skip sub-skills.** Each skill must run completely before proceeding to
  the next. Do not summarise or shortcut the sub-skill instructions.
- **Carry forward numbers.** Use the DCF bear-case price target as an input to
  the probability assessment ("probability of staying above bear target").
- **Load all four first.** Call the `skill` tool for all four sub-skills at the
  start (see "Required first step"), then do each one's research in order.
- **Time box.** If token budget is running low, complete the current sub-skill
  first, then summarise remaining steps rather than starting them.
