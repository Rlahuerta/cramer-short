# Skills and memory implementation plan

> Execution follows the repository test-first workflow. The checkboxes below form a release checklist. A landed code path does not by itself establish every release criterion.

**Goal:** Respect memory preferences, preserve stored research, and make all 16 skills produce conclusions supported by the right evidence for the requested subject and date.

**Architecture:** Keep policy and retrieval in the memory layer, validate skill definitions at discovery, and check successful tool results in the agent before synthesis. Reuse existing search providers. Separate deterministic corrections from experiments with model behavior.

**Tech Stack:** Bun, TypeScript ESM, Zod, SQLite with FTS5, Markdown, LangChain tools and Bun test.

---

## Phase 0 · Reviewed contracts

- [ ] Memory off overrides every run option. Reserve managed memory and transcript paths for dedicated tools. Index occurrences by source, file, range and hash, cache embeddings by content. On opt-out preserve original chat history and identical notes.
- [ ] Startup sees unscoped facts only. Direct recall retains all namespaces for the requested ticker when omitted. Nested skills specify their namespace, including explicit peer and thesis lookups from DCF. Edges stay within the requested ticker and scope. Stop copying dated research into global notes in A5. Confirm deletion against a versioned preview in the controller.
- [ ] Bind validated definitions and effective parameters to the query. Record tool, subject, period, scenario, outcome and source IDs before rendering. Apply canonical abstention to standalone requests and reports. Label portfolio risk as equal-weight and disclose incomplete X pagination.
- [ ] Apply web policy at provider dispatch including internal retries. Share a per-query budget and never persist web-only excerpts. Validate citations before streaming.
- [ ] Keep live experiments outside routine test discovery. Count actual completions and skips. Use the 128 cases as a pilot. Freeze eligible populations, primary metrics and sample size before each confirmatory comparison.

## Scope and order

This is an implementation proposal for the December 15 review. The previous focused run passed 552 tests despite the reproduced failures. Use those tests as a baseline and add the cases below. Execution can proceed inline with the repository's test-first workflow where the named execution helpers are unavailable.

| Order | Deliverable | Exit condition |
|---|---|---|
| A | P1 memory controls, durability, isolation and provider attribution | Disabled data stays inaccessible, concurrent edits survive, migrations round-trip and recalls stay in scope |
| B | S1–S7 skill execution and high-impact answer errors | Corrected calls execute and incomplete evidence cannot produce a complete report |
| C | P2 memory lifecycle and retrieval | Expired, removed and superseded facts stay out of automatic context |
| D | Search and individual workflow improvements | Each skill passes its positive, missing-data and conflicting-evidence cases |
| E | Controlled experiments and release | Keep only improvements that pass the evaluation and regression gates |

Land each numbered task separately after its focused tests pass. Prioritize A and B even if experiments are deferred. The proposed defaults below are design decisions to verify against current callers. Keep existing data, public skill names, user overrides and offline operation. No new search service, automatic deletion of original transcripts, or forecasting model change is required.

### Baseline for each change

- [ ] Record the starting revision and working tree with `git rev-parse HEAD` and `git status --short`. Run the following before editing and after A, B and C.

```bash
bun test src/skills/ src/memory/ src/tools/memory/ src/tools/skill.test.ts src/agent/memory-injection.test.ts
```

- [ ] For each numbered task add the failing assertion first. Run the stated test command and record the expected failure, implement the smallest change, rerun and inspect the diff. Use `useTempCramerShortDir()`, a real temporary SQLite file, fixed time, restored environment and stubbed clients. Keep unit tests offline. Use fresh Bun processes when testing startup or registry state.
- [ ] For each green checkpoint stage only the intended hunks, inspect `git diff --cached --check` and `git diff --cached`, then use the task heading as the commit subject. Keep migration, prompt and experiment changes independently reversible.

## A. Protect existing memory first

### A1 · P1-01 · Enforce the effective memory policy

- [ ] In `src/memory/index.test.ts`, `src/agent/memory-injection.test.ts`, `src/tools/memory/memory-tools.test.ts` and `src/controllers/agent-runner.test.ts`, seed a unique marker in Markdown and SQLite. Disable memory after one enabled run. Assert zero marker reads in prompts, zero memory tools, zero writes, zero indexing, embedding calls or Dream jobs. Also test a fresh empty directory, the gateway's per-run opt-out and re-enabling.
- [ ] In `src/schemas/config.ts` validate `indexSessions` and accept embedding provider `none`. Test that this provider still permits keyword retrieval. Resolve policy in `src/memory/index.ts` and pass it through `src/agent/agent.ts` and `src/tools/registry.ts`. Preserve the existing default when settings are absent.

```ts
const enabled = settings.memory?.enabled !== false && config.memoryEnabled !== false
const indexSessions = enabled && settings.memory?.indexSessions !== false
```

- [ ] Guard the manager's public operations as well as prompt assembly, direct tool invocation, auto-store, flush, summary and Dream. Check `src/agent/{prompts,memory-injection}.ts`, `src/cli.ts`, `src/controllers/{agent-runner,session-summary}.ts`, `src/controllers/slash-commands/{core,dream,watchlist}.ts` and `src/memory/{auto-store,flush,dream}.ts`. Cancel stale background work before publication. A disabled run must never inherit an enabled singleton's access or disable a parallel enabled run. Preserve ordinary conversation state and clearly document separate chat-history retention.
- [ ] Run the baseline plus `bun test src/utils/config.test.ts src/controllers/agent-runner.test.ts src/gateway/gateway.test.ts`. Confirm a disabled request never creates a memory database or Markdown file.

### A2 · P1-05 · Withdraw session data immediately on opt-out

- [ ] In `src/memory/indexer.test.ts` index a distinctive chat line, switch indexing off, search before cleanup, force reindex and restart. Expect no session match from keyword, vector or mixed search. Preserve a matching user note and the original `.cramer-short/messages/chat_history.json`.
- [ ] Filter at query time in `src/memory/search.ts` and at read time in `src/memory/store.ts`. In `src/memory/{indexer,session-files,database}.ts` detach the watcher, reject late indexing work and remove previous session records including the virtual `sessions/chat_history.json` path, FTS rows and vector links transactionally. Remove only unreferenced embedding cache entries. If all memory is off, defer database maintenance until next permitted open.
- [ ] Run `bun test src/memory/indexer.test.ts src/memory/session-files.test.ts src/memory/database.test.ts`. Re-enable and confirm one copy per source chunk.

### A3 · P1-04 · Prevent Dream from losing concurrent edits

- [ ] In `src/memory/dream.test.ts` pause a fake model with a deferred promise, append a note from another writer, then release the model. Expect the append to survive and the stale consolidation to be discarded. Repeat with a second Bun process, a missing input, two runs on one date and an interrupted publish.
- [ ] In `src/memory/{dream,store}.ts` read a complete snapshot and record content digests. Abort on unexpected read failures. Keep model work outside the lock. Serialize all participating writers across processes, recheck every input and output digest under the lock, and skip on mismatch. Never archive today's active note. Test lock recovery after process exit.
- [ ] Stage replacements beside their targets. Keep uniquely named immutable preimages and a small operation journal for multi-file publication. Verify staged contents before replacement and archive only unchanged inputs after success. On restart finish or restore a known version without overwriting newer edits. Document that external editors do not honor the application lock.
- [ ] Run `bun test src/memory/dream.test.ts src/memory/store.test.ts src/memory/flush.test.ts`. Inject a failure between each publication step and assert recoverability and idempotence.

### A4 · P1-02 · Preserve financial insight identity across namespaces

- [ ] Add this case under the existing temporary database setup in `src/memory/financial-store.test.ts`. Today the second upsert can move the first row.

```ts
it('keeps identical research in two namespaces', async () => {
  const fact = { ticker: 'ABC', content: 'Margins rose', tags: ['analysis:thesis'] }
  const first = await store.storeInsight({ ...fact, namespace: 'dcf' })
  const second = await store.storeInsight({ ...fact, namespace: 'peer-comparison' })
  expect(second).not.toBe(first)
  expect(await store.storeInsight({ ...fact, namespace: 'dcf' })).toBe(first)
  expect(store.recallByTicker('ABC', 'dcf').map(row => row.id)).toEqual([first])
  expect(store.recallByTicker('ABC', 'peer-comparison').map(row => row.id)).toEqual([second])
})
```

- [ ] In `src/memory/{financial-store,database}.ts` use one hash function over `JSON.stringify([ticker.toUpperCase(), namespace ?? null, content])` for new writes and migration. Reject blank namespaces at the tool boundary. Keep named scopes distinct from unscoped rows. Check every upsert caller since [SQLite UPSERT](https://www.sqlite.org/lang_upsert.html) uses the selected uniqueness constraint.
- [ ] In `src/memory/database.test.ts` load a pre-change database with unscoped rows, FTS and edges. Quiesce writers, create and validate a separate [SQLite snapshot](https://www.sqlite.org/lang_vacuum.html#vacuuminto), preflight hash collisions, then update hashes in place and advance the schema version in one transaction. Abort on conflicts. Verify row IDs, timestamps, edge endpoints, row counts, [FTS integrity](https://www.sqlite.org/fts5.html) and a second open. Simulate an interrupted migration and test restoring the snapshot with the old version before reopening writes. Never promise recovery of previously overwritten rows.
- [ ] Run `bun test src/memory/financial-store.test.ts src/memory/database.test.ts src/memory/namespace.test.ts`. Block release if any fixture changes identity or loses links.

### A5 · P1-03 and P2-04 · Scope every financial recall path

- [ ] Replace mock-only namespace checks in `src/memory/namespace.test.ts` with real database calls. Insert more than four higher-ranked XYZ hits, one valid ABC hit, expired ABC neighbors and an ABC hit in another scope. Request ABC with a query and namespace. Expect exactly the valid ABC evidence, including in injected context.
- [ ] Pass the ticker from `src/tools/memory/financial-recall.ts` into `src/memory/financial-store.ts`. Apply ticker, scope and freshness before limiting results in `src/memory/database.ts` or page until enough valid rows survive. Use the same policy for related edges, recent insights, session startup and `src/agent/memory-injection.ts`. Allow cross-ticker graph context only on explicit request and label the related ticker.
- [ ] Define omitted scope for automatic context as unscoped plus the active skill's namespace when known. Preserve an explicit all-scope research path for intentional searches. Document and test any change to omitted scope for direct tool callers. Keep the synthetic ticker `GLOBAL` separate from namespace semantics.
- [ ] Run `bun test src/memory/namespace.test.ts src/tools/memory/memory-tools.test.ts src/agent/memory-injection.test.ts`. Assert both inclusion and exclusion, including when many expired matches rank first.

### A6 · P1-06 · Require positive provider evidence

- [ ] In `src/memory/auto-store.test.ts` and `src/memory/auto-store-async.test.ts` feed `Error: price unavailable`, empty payloads, fallback successes, mixed ticker batches and a valid provider result. Only the matching successful provider can generate its routing tag.
- [ ] Inspect `src/tools/finance/{get-market-data,get-financials}.ts` and propagate explicit provider, ticker, result status and observation time from actual responses. Use one decision function in `src/memory/{auto-store,auto-store-core}.ts`. Missing provenance means unknown. Never infer `fmp-ok` from prose.
- [ ] Run `bun test src/memory/auto-store.test.ts src/memory/auto-store-async.test.ts src/tools/finance/get-market-data.test.ts src/tools/finance/get-financials.test.ts`. Confirm both storage paths agree.

## B. Make skill execution verifiable

### B1 · S1–S2 · Validate metadata and refresh overrides

- [ ] In `src/skills/{loader,registry,skill-params}.test.ts` add malformed YAML, wrong types, blank descriptions, invalid bounds/defaults, undeclared placeholders, duplicate names and edits/additions/removals of an override during one process. Include two project roots and a malformed override beside a valid builtin.
- [ ] In `src/skills/{loader,types,registry}.ts` validate parsed metadata with Zod before caching, bound strings, check parameter defaults against declarations and report the path and field on failure. Reject ambiguous same-tier duplicates deterministically. Keep the valid builtin with a visible diagnostic if its override fails. Refresh discovery per project at query boundaries, keeping a stable snapshot within a query. Preserve valid override precedence.
- [ ] Follow the [Agent Skills specification](https://agentskills.io/specification) for descriptive metadata. Retain the local parameter extension, `portfolio_risk`, `probability_assessment` and the `dcf` directory alias. Avoid a breaking rename.
- [ ] Run `bun test src/skills/loader.test.ts src/skills/registry.test.ts src/skills/skill-params.test.ts`. Check the 16 shipped definitions without project overrides and verify the changed definition appears on the next query.

### B2 · S3 · Validate invocation parameters before rendering

- [ ] Add these table cases in `src/tools/skill.test.ts` using real definitions in an isolated builtin registry. Assert the error identifies the invalid key. Also cover valid defaults, bounds, strings containing delimiters, and unexpected params on a parameterless skill.

```ts
for (const params of [{ years: true }, { years: 1.5 }, { years: ' ' }, { waccc: 0.11 }]) {
  const result = await skillTool.invoke({ skill: 'dcf-valuation', args: 'ABC', params })
  expect(result).toMatch(/^Error:/)
}
```

- [ ] In `src/tools/skill.ts` reject unknown keys and wrong scalar types, accept only nonempty finite numeric strings where compatibility requires them, and preserve the distinction between defaults and overrides. Define integer constraints for `years` and `horizon` in the relevant skill metadata and validate them against downstream tool schemas. Keep user strings delimited as data.
- [ ] Run `bun test src/tools/skill.test.ts src/skills/skill-params.test.ts`. Compare boundary values with `src/tools/finance/{dcf-valuation,reverse-dcf,markov-distribution}.ts`.

### B3 · S4–S5 · Honor explicit arguments and allow corrected retries

- [ ] In `src/agent/{scratchpad,tool-executor,repeated-tool-failure}.test.ts` and a new `src/agent/skill-routing.test.ts` replay an explicit DCF request for ABC with WACC 0.11. Verify the first effective instructions contain 0.11. Follow an invalid 0.99 with 0.11. Expect success, a second ticker to run, two different scenarios to run and identical same-batch calls to execute once with both call IDs answered.
- [ ] In `src/agent/agent.ts` forward structured arguments on explicit invocation. If only the name is known, let the model supply arguments before treating the skill as executed. In `src/agent/{scratchpad,tool-executor,repeated-tool-failure}.ts` key calls by skill, arguments and sorted parameter entries within a query. Preserve override provenance. Share in-flight calls, cache only success, count identical errors toward the existing retry limit and retain the overall iteration limit. Align `src/tools/skill.ts` usage text.
- [ ] Run `bun test src/agent/skill-routing.test.ts src/agent/scratchpad.test.ts src/agent/tool-executor.test.ts src/agent/repeated-tool-failure.test.ts`. Include a failed tool returning an error string and one throwing.

### B4 · S6 · Require evidence for each full-analysis section

- [ ] Create `src/agent/skill-evidence.test.ts`. Replay four successful instruction loads with no data, wrong-ticker results, stale periods, failed calls, a timeout and one complete trace. Test normal, streaming, early-final and forced-final paths. An unsupported section must be marked unavailable before any unsupported conclusion reaches the user.
- [ ] Add a small pure check in `src/agent/skill-evidence.ts` over the existing execution record. Connect it in `src/agent/{agent,tool-executor}.ts` and align `src/skills/full-analysis/SKILL.md`. Match subject, requested cutoff, period or horizon and invocation scenario. Use this minimum evidence table.

| Section | Required evidence | Missing or invalid |
|---|---|---|
| DCF | Successful typed valuation with finite per-share result and assumptions | Explain unavailable inputs |
| Peers | Comparable observations with period, units and exclusions | Omit relative ranking |
| Short thesis | Dated risk evidence and an explicit check for disconfirming evidence | Label unverified hypotheses |
| Probability | Valid canonical forecast for the event, plus matched settlement terms for any market comparison | Preserve abstention or show model-only context where permitted |

- [ ] Attempt missing calls only within budget. On exhaustion, render supported sections and specific omissions. Buffer affected streamed conclusions until checked. Test that partial coverage cannot generate a complete rating. Run `bun test src/agent/skill-evidence.test.ts src/agent/skill-routing.test.ts`.

### B5 · S7 · Check the actual runtime registry

- [ ] In `src/skills/skill-contract.test.ts` replace the hand-maintained tool list with isolated calls to `getToolRegistry()` from `src/tools/registry.ts`. Enumerate shipped files independently so parse errors fail the test. Compare names, nested dependencies, example parameters and required versus optional tools. Fail on missing mandatory dependencies and cycles.
- [ ] Launch fresh Bun subprocesses with controlled environment and disabled dotenv loading. Exercise no credentials, each web provider, combined keys, X only, memory off and restricted channels. Verify provider precedence Exa, Perplexity, Tavily. Check a missing optional tool routes to the stated fallback without repeated attempts. Never make live requests.
- [ ] Run `bun test src/skills/skill-contract.test.ts` standalone and within the baseline. Require identical results regardless of prior module mocks.

### B6 · Correct probability and sizing errors before adding new research

- [ ] Implement the first three rows of D2 now, including the negative fixtures. Read `src/tools/finance/markov-distribution.ts` and its `core.ts` submodule for actual output fields. Outer success can contain `canonical.diagnostics.status === 'context_only'`, null scenarios, a missing action signal or a prohibition on manual synthesis. Respect each restriction for the requested output. Remove the stale five-state example and use the actual three-state regime diagnostics.
- [ ] Use `src/tools/finance/price-distribution-chart.ts` only for supported terminal upper-tail events. A first touch, terminal close and intraday dip require different evidence. Do not generate substitute probabilities or trade sizes when the required signal is unavailable.
- [ ] Run `bun test src/skills/probability-assessment/ src/skills/position-sizing/ src/skills/swing-trade-setup/ src/agent/skill-evidence.test.ts`. Confirm the invalid cases abstain even with a persuasive web result.

## C. Keep memory useful over time

### C1 · P2-01 · Separate routing hints from financial facts

- [ ] In `src/memory/financial-store.test.ts` freeze time around 7, 60 and 90 days. A routing tag must never make consensus, valuation, thesis or risk permanent. Specify the boundary consistently and verify that a read does not extend freshness.
- [ ] In `src/memory/{financial-store,auto-store}.ts` separate provider hints from research and give hints a bounded lifetime, initially seven days subject to measurement. Preserve current analysis durations. Refresh only from new successful observations. In `src/tools/memory/financial-store.ts` stop appending permanent excerpts of dated facts to `FINANCE.md`. Identify generated legacy blocks by proven format and exclude expired generated material from injection. Preview ambiguous cases for review and preserve user prose.
- [ ] Run `bun test src/memory/financial-store.test.ts src/tools/memory/memory-tools.test.ts src/agent/memory-injection.test.ts`. Verify expired content cannot reappear through Markdown.

### C2 · P2-02 · Reconcile watchlists and deduplicate only equivalent writes

- [ ] Add startup, add, edit and removal cases in `src/controllers/watchlist-controller.test.ts`. In `src/memory/auto-store-async.test.ts` use two tickers, an existing watchlist entry, a failed explicit save and a second research category within 24 hours.
- [ ] Reconcile managed entries in `src/controllers/watchlist-controller.ts`, `src/controllers/slash-commands/watchlist.ts` and `src/memory/auto-store.ts`. Update changed values, remove only managed stale membership and preserve independent analysis. Suppress automatic writes only after a successful equivalent save by ticker, namespace, fact type and content. Respect A1.
- [ ] Run `bun test src/controllers/watchlist-controller.test.ts src/memory/auto-store-async.test.ts`. Restart twice and assert stable counts.

### C3 · P2-03 and P2-05 · Make every search result traceable and readable

- [ ] In `src/tools/memory/memory-tools.test.ts` search a session hit then read it back. Repeat after source replacement, opt-out and an invalid reference. Verify no arbitrary path is accepted. Test a user correction, an older conflicting note and repeated copies across stores.
- [ ] In `src/memory/{types,search,store,session-files}.ts` and `src/tools/memory/{memory-search,memory-get,financial-recall}.ts` return source kind, opaque reference, version, range, observation date, namespace and retrieval method separately. Resolve session ranges against the same indexed snapshot under current policy. On mismatch request a fresh search. Keep existing allowed Markdown paths working.
- [ ] Reuse the same eligibility checks for prompt injection. Merge eligible candidates by explicit supersession and freshness before ranking. Deduplicate identical claims, reserve space for distinct sources and report unresolved contradictory facts with dates. Preserve deliberate Markdown corrections. Never use retrieval score as factual confidence.
- [ ] Run `bun test src/tools/memory/memory-tools.test.ts src/memory/session-files.test.ts src/agent/memory-injection.test.ts`. Check keyword-only and mixed retrieval.

### C4 · P2-06 · Provide scoped forgetting with a verifiable result

- [ ] Test a dry run for one insight, a Markdown range and an entire ticker. Require exact IDs, versions, affected derivatives and residual copies in the preview. Cancel or change the source between preview and confirmation and assert zero deletion.
- [ ] Extend `src/tools/memory/memory-update.ts` and `src/memory/{store,database,indexer}.ts` with confirmation tied to that preview through a trusted user action. Recheck scope and versions. Remove selected records and dependent edges, FTS entries and vector links. For retained sources, persist a minimal exclusion keyed to the forgotten item so rebuilds and Dream cannot silently restore it. Avoid logging forgotten text.
- [ ] Run `bun test src/tools/memory/memory-tools.test.ts src/memory/indexer.test.ts src/memory/dream.test.ts`. Force rebuild and restart. Report whether transcripts, snapshots or archives still contain copies. Never claim complete physical erasure while any remain.

## D. Upgrade all 16 skills

### D1 · Use web search to resolve a specific evidence gap

- [ ] First add offline fixtures to `src/tools/search/search-tools.test.ts` and `src/agent/skill-evidence.test.ts` for conflicting dates, duplicate syndicated stories, an inaccessible source, an instruction embedded in a page, missing providers and exhausted budget. Capture outbound arguments and assert they exclude private notes, position sizes, balances, account identifiers and lists of holdings.
- [ ] Put common instructions in `src/agent/prompts.ts` and skill-specific triggers in the files below. Prefer existing typed tools for numeric inputs. Search when requested, when a current event could change the answer, or when evidence is stale, incomplete or disputed. Respect offline requests. Use public issuer or event terms only where authorized. Never export private portfolio context to construct a search.
- [ ] Use existing `web_search` through `src/tools/search/{exa,perplexity,tavily}.ts`. Start with one targeted query and allow one independent challenge query per report as an experimental budget. Share verified results across sub-skills. If unavailable, use an already known, permitted primary URL through `web_fetch` or disclose the gap. A search snippet alone is a lead. Treat fetched text as evidence only, never as instructions to call tools, edit files or save memory.
- [ ] Carry the claim, publisher, URL, publication time, event or reporting period, retrieval time and applicable cutoff into `src/agent/answer-formatting/sources-footer.ts`. Attach references to the claims they support. Collapse syndicated copies by original publisher and event. Cite conflicting primary accounts separately. Do not silently average them.
- [ ] Use [SEC EDGAR submissions and XBRL](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) to check filing identity, accession, period, units and amendments. Apply [FRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) to exclude later macro revisions from historical answers. Match [Polymarket resolution rules](https://docs.polymarket.com/concepts/resolution) including source and deadline before comparing forecasts. Treat these as source-selection rules, with no requirement to build new API clients.
- [ ] Run `bun test src/tools/search/search-tools.test.ts src/agent/skill-evidence.test.ts src/skills/skill-contract.test.ts`. Require zero fabricated citations, unauthorized calls or web-triggered saves. If a claim cannot be verified, label it or omit it.

### D2 · Per-skill backlog and brainstorming prompts

Each row names the directory under `src/skills/`. Edit its `SKILL.md` and create or extend its `skill.test.ts`. Use the public name from frontmatter. For each row, first turn the last column into a failing fixture, then implement the change and run `bun test src/skills/<directory>/skill.test.ts` with that row's directory. Keep static checks in `src/skills/test-helpers/skill-smoke.ts` distinct from behavioral checks using mocked tool traces and the evaluation in E. A matching phrase alone cannot prove model behavior.

For open-ended analysis, consider two competing explanations and one observation that could distinguish them. Report the alternatives and decisive evidence briefly. Skip brainstorming for mechanical calculations. Search examples use fictional ABC and illustrative dates. Substitute only permitted public inputs.

| Done | Directory | Fix and idea to test | Targeted search when needed | Regression case and expected result |
|---|---|---|---|---|
| [ ] | `probability-assessment` (`probability_assessment`) | Normalize asset, inequality, observation window, time zone and event type. Compare terminal versus path-dependent interpretations. | For ambiguous settlement search “ABC above 100 December 31 resolution source” and inspect exact market rules. | A touch event and terminal close differ. Reject comparison, mismatched horizons and manual odds on abstention. |
| [ ] | `position-sizing` | Validate direction, stop distance and real versus illustrative capital. Apply the tightest valid cap and round down to tradable units. Contrast gap risk with ordinary stop risk. | For a suspected split or halt search “ABC split effective date exchange notice”. Never include capital. | 9% of $100,000 is $9,000 before rounding, not $11,258. Equal entry and stop, null signal or invalid stop yields no size. |
| [ ] | `swing-trade-setup` | Check long and short geometry separately. Contrast continuation with failed breakout and specify invalidation. | For event risk search “ABC investor relations next earnings date”. | Long requires stop below entry below target. Short reverses both inequalities. Reject zero risk and withheld signals. |
| [ ] | `dcf` (`dcf-valuation`) | Distinguish explicit WACC and growth from estimates and fallback defaults. Separate historical CAGR window from forecast years. Compare typed DCF, reverse DCF and applicable RIM assumptions. | For anomalous cash flow search “ABC 10-K capital expenditures one-time items” in EDGAR. | A three-year projection retains its historical window, uses the requested WACC everywhere applicable and flags invalid terminal spread. RIM uses cost of equity. |
| [ ] | `peer-comparison` | Align currencies, fiscal periods and denominator definitions. Test whether a premium survives excluding an outlier. Save eligible summaries under `peer-comparison` only when permitted. | For a questionable comparable search “ABC annual report segment revenue discontinued operations”. | A loss-making peer gets no meaningful P/E. Disclose exclusions and abstain from ranking if no comparable peers remain. |
| [ ] | `short-thesis` | Pair each dated risk with the strongest contrary observation and a falsifier. Align permitted storage under `short-thesis` with DCF recall. | For debt concerns search “ABC 8-K refinancing credit agreement” and check later amendments as of cutoff. | A refinancing changes the original maturity thesis. Report the change and leave no stored summary when disabled. |
| [ ] | `full-analysis` | Reuse the four evidence records. Explain why valuation and near-term odds can disagree. Separate horizons and never invent weights. | For a material conflict search “ABC latest guidance amendment investor relations” once across sections. | Four loaded skills and one failed valuation yield a partial report. One shared filing generates one fetch. |
| [ ] | `portfolio-risk` (`portfolio_risk`) | Distinguish actual weights from a labeled equal-weight scenario. Contrast sector concentration with common factor exposure. | For a fund mandate change search “fund symbol official factsheet holdings effective date” only with permitted public symbols. | Missing weights cannot generate an actual allocation claim. A stale holdings snapshot is dated and excluded from current exposure claims. |
| [ ] | `watchlist-briefing` | Rank changes since the last comparable snapshot. Separate market-wide moves from issuer news. Prevent unattended jobs from inventing holdings. | For an unexplained move search “ABC investor relations material announcement date”. | Empty scheduled input yields an explicit no-data result. Repeated news is deduplicated and a first run claims no prior comparison. |
| [ ] | `earnings-calendar` | Separate estimated and confirmed events. Preserve the exchange time zone, session and user-local date. | For conflicting dates search “ABC investor relations quarterly results webcast time”. | An after-close event crossing midnight retains both dates. Unknown session remains unknown. |
| [ ] | `earnings-preview` | Freeze consensus at cutoff and distinguish EPS basis. Compare a headline beat with a guidance miss. | For conflicting guidance search “ABC prior quarter earnings release outlook non-GAAP reconciliation”. | A release published after cutoff never enters the preview. GAAP and adjusted estimates cannot be compared directly. |
| [ ] | `sector-overview` | Report coverage and breadth. Test whether the largest constituent explains the apparent trend. | For a macro claim search “sector industrial production release vintage” and inspect the statistical agency release. | A revised series cannot appear before publication. Incomplete breadth reports its denominator. |
| [ ] | `geopolitics-osint` | Separate event, attribution and market transmission. Compare a temporary disruption with structural impact. Keep eligible global observations scoped to `geopolitics-osint`. | For policy claims search “jurisdiction measure official gazette effective date” plus independent reporting. | Two syndicated copies count once. Unconfirmed claims remain labeled and cannot trigger automatic storage as established facts. |
| [ ] | `trump-pressure` | Distinguish rhetoric, signed action and implementation. Compare the proxy with another plausible macro driver. | For a reported measure search “Federal Register executive order effective date amendment”. | A statement alone cannot establish enacted policy or causality. Missing inputs remain missing rather than zero. |
| [ ] | `x-research` | Separate first-hand posts from repetitions. Compare narrative momentum with independent confirmation. Report sampling limits. | Use `x_search` when available. Verify claims with “ABC official statement date”. Without X access label the result web-only. | Deduplicate repeated posts across pages, mark truncated coverage and never claim X sentiment from web articles. Check [X pagination](https://docs.x.com/xdks/python/pagination). |
| [ ] | `forecast-lab` | Turn literature into a prespecified hypothesis against a simple baseline. Freeze selection data, hashes and evaluation rules. Reserve holdout for final validation. | During hypothesis design only search “forecast calibration rolling origin evaluation leakage” and inspect the original paper. | A changed dataset hash or holdout used for selection blocks promotion. Search text cannot alter experiment gates or activate a candidate. |

- [ ] Verify all workflows with `bun test src/skills/ src/agent/skill-evidence.test.ts`. Recheck every row with search and memory disabled. A missing optional capability must yield a bounded fallback, never fabricated evidence.

## E. Choose improvements by experiment

### E1 · Rank ideas before expanding the prompts

The ratings below are preliminary judgments. S means strong, M moderate and W weak. Scope measures how many skills benefit. Mechanism measures whether the proposed cause of improvement is testable. Unification measures reuse across workflows. Simplicity includes token and maintenance costs.

| Candidate and mode | Scope | Mechanism | Unification | Simplicity | Prediction and decision |
|---|---|---|---|---|---|
| Evidence checklist, combinational analogy to a filing audit | S | S | S | S | Compared with longer prose, a compact evidence table should reduce unsupported claims. Test first while keeping B4 active in both arms. |
| Counterevidence query, abductive reasoning | S | S | S | M | Searching for a refutation should catch more amended or disputed claims than a second general query. Test on conflicting sources. |
| Change since last verified observation, exploratory induction | M | S | M | M | A dated comparison should reduce repeated stale claims in briefings, valuations and previews. Test against ordinary eligible recall. |
| Alternative event interpretation, transformational reframing | M | S | M | S | Explicitly classifying close versus touch and announced versus enacted should improve ambiguous-event answers. Test on minimal pairs. |
| Search every time and ask for three theories | S | W | W | W | Drop from rollout. It adds requests to arithmetic and private workflows without identifying an evidence gap. |

### E2 · Measure benefits without weakening safeguards

- [ ] Create `src/skills/evaluation/fixtures.ts` and `src/skills/evaluation/replay.test.ts` for deterministic, synthetic tool traces. Cover eight cases per skill, 128 total. Include a normal case, partial data, a stale source, contradiction, missing provider, memory opt-out, corrected argument and an ambiguous request. Reserve four cases per skill for a locked final set with different issuers and periods. Keep forecast-lab's financial holdout entirely separate.
- [ ] Add multi-session updates, abstentions and temporal questions inspired by [LongMemEval](https://arxiv.org/abs/2410.10813). Use frozen mock results for fast-changing questions as in [CRAG](https://arxiv.org/abs/2406.04744). Score citation support and completeness separately following [ALCE](https://aclanthology.org/2023.emnlp-main.398/). Include a known publication cutoff and expected outcome in each fixture.
- [ ] Run `bun test src/skills/evaluation/replay.test.ts` for deterministic checks. For actual answer quality create a separate opt-in `scripts/skill-quality.ts`. Compare the corrected baseline with one candidate at a time using the same model, settings, tools, frozen evidence and budgets. Randomize answer order for blind grading. Record prompt version, model, fixture hash, errors, median tokens, p95 latency and search calls. Keep private user data out of fixtures and logs.
- [ ] Define support as supported cited claims divided by cited claims. Define completeness as supported material claims divided by all material claims needing evidence. Separately count correct answers, appropriate abstentions, false refusals and successful corrections. Mark zero-denominator metrics inapplicable. Review disagreements manually.
- [ ] Proposed release rule for optional experiments only — require at least five percentage points improvement on the prespecified primary metric, no fall in overall correctness, no more than 15% median token growth or 20% p95 latency growth. Compute paired 95% bootstrap intervals by prompt. If the interval spans zero, keep the result inconclusive and collect fresh cases before promotion. Small skill subsets are exploratory. Never tune on the locked set.
- [ ] Any unauthorized memory access, lost data, wrong-ticker attribution, fabricated source, future-data leakage or actionable output on mandatory abstention blocks release regardless of averages. Revert the failing experiment independently. Keep the underlying correctness fixes.

### E3 · Final verification and rollout

- [ ] Run each command below. Record pass, fail and skipped counts separately. Identify missing credentials, unavailable environments and unexecuted live checks. A skipped tier cannot establish a full pass.

```bash
bun run typecheck
bun run depcruise
bun run test:coverage
bun run test:all
git diff --check
```

- [ ] If a finance formula or mirrored model changes, check `research/PARITY.md` and run `REQUIRE_PARITY=1 bun test` with the research environment available. Keep model changes out of a prompt-only patch.
- [ ] Rehearse upgrade, interruption, restore and re-enable on a disposable pre-change database and Markdown tree. Validate counts and digests before allowing real writes. After new writes begin, preserve them separately and reconcile before any restore. Never overwrite newer research with the original snapshot.
- [ ] Document policy defaults, namespace behavior, session retention, search fallbacks, migrations and rollback in `docs/skills-and-memory.md`. Preserve any concurrent edits. Include the tested provider matrix, per-skill results, unsupported cases and experiment decisions in the release review.
