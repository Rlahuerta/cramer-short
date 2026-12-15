# Skills and memory

## Memory controls

Project settings live in `.cramer-short/settings.json`. Merge the following example into the existing settings to keep local keyword search and exclude conversation transcripts.

```json
{
  "memory": {
    "enabled": true,
    "indexSessions": false,
    "embeddingProvider": "none"
  }
}
```

Set `enabled` to false to opt out of persistent memory. A run can also disable memory. Both settings must allow access for the agent to register its five memory tools. The generic file tools reserve the managed memory and messages directories for dedicated operations. Opting out does not delete existing notes, the original chat transcript, session history, scratchpads, routing cache or backups. Restart an existing CLI after editing settings to refresh previously built prompts.

With indexing enabled, `memory_search` returns the retrieval method in `source` and the source kind in `contentSource`. Pass the exact session reference to `memory_get`. A changed transcript invalidates the reference. Repeat the search after indexing. Identical content may reuse an embedding while retaining independent file and turn locations.

## Financial research

- Startup includes unscoped, unexpired insights. Direct financial recall searches all namespaces for one ticker unless a namespace is specified. Related entries in the tool must match the ticker and the originating namespace.
- DCF, peer comparison and short thesis use distinct namespaces. A routing tag no longer keeps analysis alive indefinitely. Routing hints and consensus last seven days. Valuation, thesis and risk typically last 90 days. The default lifetime is 60 days.
- Automatic provider observations require a supported successful result. They omit the query and answer excerpt. User-managed watchlist entries are reconciled on startup and watchlist changes.
- The memory update tool requests one-time approval for edits, deletion and `forget_insights`. Specify the ticker and optionally the namespace and insight ID. Omitting both selectors targets every financial insight for that ticker. Review the IDs and dependent edges before approving. Changed versions require a new preview. The approval expires after two minutes.
- Forgetting removes the selected data and dependent index entries. A local digest excludes turns containing an exact copy as a line or full answer from future session indexing. This may also hide a matching line from an unrelated turn. Independent copies and paraphrases in other sources, transcripts, archives, backups or previous chat summaries can remain. A watchlist entry can be reseeded while the ticker remains on the watchlist. Remove that membership separately. These operations do not guarantee physical erasure.

## Migration and recovery

On first open, a database with existing financial rows gets a SQLite snapshot named `index.sqlite.before-scope-<uuid>.bak`. The migration updates hashes in place and preserves financial row IDs. Check that the snapshot exists and has enough disk space before rolling out across multiple projects. Existing overwritten rows cannot be recreated from hashes.

Dream reads its inputs before the model call and checks them under a shared SQLite writer lock before publication. A conflicting edit cancels the consolidation. It keeps versioned backups and a pending journal for the two main files. On recovery it rolls back only files still matching the interrupted publication. Independent external editors do not participate in this lock. The current daily file remains active.

For rollback, stop writers first. Preserve the current database, WAL, SHM, notes and archives together. Inspect the snapshot in a separate directory and run SQLite integrity checks before using the prior code against it. Compare insight IDs, counts, links and edits made after migration. Keep the current files until those newer changes have been reconciled. Treat snapshots and journals as sensitive project data.

## Skill execution and evaluation

An agent captures validated builtin definitions and project overrides at creation. Start a new agent to pick up edits. A malformed override emits a warning and leaves the builtin available. Numeric strings are supported. Unknown parameter keys, booleans in numeric fields and fractional horizons are rejected.

Search providers share a two-attempt search budget per agent run. Provider fallback also spends a search attempt. Fetching a known source and browser navigation are separate operations. The offline web policy applies to the search, browser and fetch paths. It is not a network sandbox for models or financial data clients. Public-query filtering is heuristic. Keep private information out of provider requests. Retrieved URLs support citation checks, but URL matching cannot prove a claim follows from a source.

Use `bun test src/skills/evaluation/replay.test.ts` for offline fixture checks. The pilot has 64 development prompts and 64 reserved prompts. The replay verifies invocation and policy behavior. It does not grade investment conclusions.

The optional pilot is outside test discovery. For example, `bun scripts/skill-quality.ts --model MODEL --pairs 2 --experiment evidence` requests four model responses with synthetic inputs. Substitute an authorized model. Each pair compares the current instructions against one addition. The experiment choices are `evidence`, `challenge`, `change` and `event`. Capture output privately and grade the paired answers against the plan before drawing conclusions. A pilot is exploratory and does not justify rollout by itself.
