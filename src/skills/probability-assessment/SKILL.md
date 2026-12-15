---
name: probability_assessment
description: Assess event probabilities and asset price distributions using matched prediction markets, dated evidence and canonical forecasts. Use for binary outcomes, price thresholds and short-term trajectories.
---

# Probability assessment

## Evidence checks

If the contract is ambiguous, check the exact official resolution source, asset, deadline, time zone and inequality. A first touch or intraday dip is a different event from a terminal close. Exclude mismatches.
Use `web_search` only for an unresolved public fact or an explicit request.
If unavailable, identify the gap and rely on dated, verified evidence.


## Step 1 — Identify the event and asset

Restate the binary or probabilistic question you are answering, e.g.:
- "Will NVDA beat Q2 2026 EPS consensus?"
- "Will the Fed cut rates before July 2026?"
- "Will PFE receive FDA approval for [drug] in 2026?"

Identify the **asset type** (tech_semiconductor, healthcare, financials, energy,
consumer, crypto, macro) so you know which signal categories to prioritise.

If the query is about an **asset price** or price movement, call `get_market_data`
for the asset now to anchor the analysis with the current spot price before you
compute probabilities. Include that live dollar price explicitly in **Signal
Evidence** (for example: `Current BTC spot: $84,532`).

---

## Step 2 — Check pre-injected Polymarket context

Look in the system prompt for the **🎯 Prediction Markets** block. If it is
present, read the crowd-implied probabilities and their signal categories
directly — do **not** make redundant Polymarket API calls for the same queries.
When you later write **Signal Evidence**, copy at least one relevant market line
verbatim from that block, preserving the raw question text, dollar threshold,
and `% YES` formatting instead of paraphrasing it away.

If the block is absent or incomplete, call `polymarket_search` using the most
relevant signal-category search phrases.

## Step 3 — Validate each event

For each candidate record asset, observation time, rule, deadline, settlement source,
currency, direction and strike. Separate comparable and rejected contracts.
Use `price_distribution_chart` only with terminal upper-tail probabilities for
the same close. Report missing coverage instead of recasting a touch, dip or
different expiry. Show the chart verbatim when available.

## Step 4 — Model evidence

For price distributions call `markov_distribution` with ticker and horizon.
For requested daily paths set `trajectory: true` and report only returned rows.
Use the three-state regime in canonical.diagnostics.regimeState as context.
Read canonical.diagnostics.status even when outer status is ok. If context_only,
abstain, manualSynthesisForbidden, null scenarios or null actionSignal appears,
withhold a combined forecast and trading action. State the reason and preserve
independent market observations. Never manually blend probabilities.

For crypto, check `get_onchain_crypto`, `social_sentiment` and `get_fixed_income`
as context. Distinguish a changed base rate from a change in market sentiment.
For earnings or policy events compare dated base rates and primary disclosures.
Identify a plausible contrary scenario and evidence that would change the assessment.

## Step 5 — Report

Start with Signal Evidence. Include the exact settlement question, observed YES
probability, data timestamp and eligible spot price. In the range stage report
only tool-supported intervals. In the point stage quote a point estimate only
when the typed result permits it. Show a probability summary table with Signal,
Probability, Source and Horizon columns. If no comparable signal exists, explain
why. Cite original sources and distinguish uncertainty from missing data.

End with a Bear case section. State the strongest evidence against the leading
interpretation, the observation that could overturn it and which source to watch.
Keep a dated Sources section with the original market URL and settlement terms.
