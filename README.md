<img src="assets/icon.svg" width="64" height="64" alt="">

# t3-importer

Full-fidelity, strictly idempotent Rust CLI for importing existing Claude Code sessions (and future Codex, OpenCode, Antigravity, and Grok Build sessions) into [T3 Code](https://t3.codes).

> **Unofficial community tool:** `t3-importer` is an independent open-source utility and is not affiliated with or endorsed by T3 Code. It writes directly to T3 Code's local `userdata/statev2.sqlite` database and is tested against **schema migrations `163`–`188`** (minimum `163`, latest tested `188`). By default, `apply` refuses to write to newer untested schema versions unless `--allow-untested-schema` is explicitly passed. Always take a `--backup ~/.t3/backups` before bulk imports.

## Supported platforms

- **macOS** (primary target; verified locally against live `t3 serve` + WebSocket subscriptions, and covered by `.github/workflows/ci.yml`)
- **Linux** (portable Rust + bundled SQLite 3.55.0 + FTS5; covered by `.github/workflows/ci.yml`)
- **Windows** (untested experimental verbatim-path and `.exe`/`.cmd` lookup support)

## What it imports

| Category | Source (Claude Code) | Target (T3 Code) |
|---|---|---|
| Projects & worktrees | `cwd`, `.git` worktree detection | `projection_projects` (matched by canonical `workspace_root` first) + `project.created` event |
| Threads & metadata | `sessionId`, `custom-title`, `ai-title`, `gitBranch`, `permissionMode`, `mode`, `pr-link` | `orchestration_v2_projection_threads` + `thread.created` event |
| Native resume binding | Claude session UUID + last assistant UUID per turn | `orchestration_v2_projection_provider_{sessions,threads,turns}` + `provider_session_bindings` + `run_attempts.nativeThreadId` |
| Full timeline | DAG active-chain walk (`uuid`/`parentUuid` + `logicalParentUuid` across `compact_boundary`), thinking, Bash, Edit/Write/MultiEdit unified diffs, Read/Glob/Grep/MCP tools, TodoWrite, ExitPlanMode, AskUserQuestion, compaction, errors, queued prompts, notices | `orchestration_v2_projection_{runs,run_attempts,nodes,messages,turn_items,plans}` + `turn_item_positions` + FTS5 (`search_text` + `cjk_bigrams`) |
| Subagents | `<session>/subagents/**/agent-*.jsonl` + `.meta.json` (including nested workflow subagents) | `orchestration_v2_projection_subagents` + recursively imported child thread (`lineage.relationshipToParent = "subagent"`) |
| Images & documents | Inline base64/text/URL `image` and `document` blocks in user turns and `tool_result`s | Content-addressed atomic writes in `~/.t3/userdata/attachments/` (without duplicating multi-MB base64 inside `turn_items`) + inline `t3-context://v1/image/...` records |
| Scratchpads, plans, tool results, file history, memory | Strictly contained, non-symlink files under `/tmp/claude*` scratchpads, `~/.claude/plans/`, `<session>/tool-results/`, `<session>/workflows/`, `~/.claude/file-history/<session>/`, `<project>/memory/` | Atomic content-hashed mirror under `~/.t3/imported/claude/<session-id>/` (memory files linked in place) + one trailing `system_notice` listing all files |
| Per-project settings | `~/.claude.json`, `<project>/.mcp.json`, `<project>/.claude/settings{,.local}.json` | Non-destructive merge into `~/.t3/userdata/settings.json` `projectSettingsOverrides[project_id]` (respects user deletions on re-import) |

## Safety, security & idempotency guarantees

- **No separate thread ledger DB:** All importer-owned rows carry the `t3-importer:v1:` prefix, so thread ownership is derived directly from `statev2.sqlite`.
- **Five explicit thread states:** `Absent`, `Imported`, `Continued` (sealed — zero writes once T3 Code appends its own runs), `T3Owned` (deduped across the union of `provider_threads` and `run_attempts` across all provider instances), and `Deleted` (tombstones are never resurrected).
- **Strict file & config trust boundaries:**
  - `<persisted-output>` hydration is restricted to non-symlink regular files canonicalizing inside that session's own `tool-results/` directory and capped at 256 KB on read.
  - Sidecar artifact paths reject relative paths, `..` traversal, symlinks, repo-interior files, and cross-UID `/tmp` files.
  - Servers from checked-in `<project>/.mcp.json` are imported with **`enabled: false`** unless explicitly approved in user-owned `~/.claude.json` (`enabledMcpjsonServers` / `enableAllProjectMcpServers`).
  - Project-interior `<project>/.claude/settings.json` and `<project>/.claude/settings.local.json` can never elevate a project above `approval-required` (a cloned repo or archive can ship either file); Claude's `dontAsk` mode also maps to `approval-required`.
- **Online-safe by default:** `apply` automatically detects whether T3 Code is running (`userdata/server-owner.sqlite`). When T3 Code is live, it runs in **online mode** — diffing rows on a lock-free WAL snapshot outside `BEGIN IMMEDIATE` (taking **0 ms** write lock on no-change re-runs), committing both writes and stale-row prunes in short bounded chunks (~80 ops / ~1 MB per chunk with `SQLITE_BUSY` retries and `PRAGMA wal_autocheckpoint = 0` so T3's 5 s `busy_timeout` is never starved), re-verifying schema migration ID + ownership/deleted/continued/active-run guards inside every transaction, creating new on-disk projects via `t3 project add`, publishing created/updated threads through the live T3 server (`t3 thread configure`) so connected sidebars show them immediately, and writing post-notify `thread.created` refresh anchors for mutated top-level and child subagent threads so reconnecting/reopening an open thread tab loads the fresh snapshot (provided no subsequent live event on that thread advanced the open tab's cursor past the anchor; closing/reopening without a stale cursor always loads the full snapshot). Pass `--offline-only` to require the exclusive `server-owner.sqlite` lock.
- **Private WAL-safe backups (`0700` / `0600`):** `--backup <dir>` rejects symlinked backup directories, creates `0700` directories and `0600` database files, pins a read-only WAL snapshot, and copies `statev2.sqlite` + `-wal` via `/bin/cp -c` on macOS (instant copy-on-write clone on APFS; full copy on non-APFS volumes) or `cp --reflink=always` on Linux — falling back to a snapshot-pinned SQLite online backup when CoW clone is unavailable — and verifies the backup opens cleanly.
- **Zero-mutation re-runs & incremental sync:** Every SQLite upsert uses `ON CONFLICT DO UPDATE` with payload-change guards (never `INSERT OR REPLACE`, preserving rowids for FTS5 and count triggers). Re-running on an unchanged session performs 0 writes; re-running after new Claude turns appends only the delta while preserving user-renamed titles, model changes, PR links, pins, and settled state.

## Usage

```bash
cargo build --release
```

```bash
# 1. Discover and classify all Claude Code sessions (read-only, safe while T3 is open)
./target/release/t3-importer scan

# 2. Preview exact import / update actions (read-only)
./target/release/t3-importer plan --all

# 3. Simulate full row-level diff without mutating any files or database (read-only)
./target/release/t3-importer apply --all --dry-run

# 4. Apply directly while T3 Code is running (with a private WAL-safe backup in ~/.t3/backups)
./target/release/t3-importer apply --all --backup ~/.t3/backups

# Or require T3 Code to be closed (exclusive lock mode)
./target/release/t3-importer apply --all --offline-only

# Import or update one specific session (or an explicit JSONL file)
./target/release/t3-importer apply --session <session-uuid>
./target/release/t3-importer apply --file /path/to/session.jsonl

# 5. Verify counts, positions, FTS5, events, referential integrity, and attachments (read-only)
./target/release/t3-importer verify
```

### Environment variables & schema flags

| Variable / Flag | Purpose |
|---|---|
| `T3CODE_HOME` / `--t3-home <DIR>` | Override T3 Code data root (default: `~/.t3`) |
| `CLAUDE_CONFIG_DIR` / `--claude-home <DIR>` | Override Claude Code config root (default: `~/.claude`) |
| `T3_BIN` | Override path to `t3` CLI binary used for online live notifications |
| `--strict-schema` | Refuse `apply` unless `statev2.sqlite` is at the exact latest tested migration (`188`) |
| `--allow-untested-schema` | Allow `apply` to write when `statev2.sqlite` has migrated past `188` |

### Restoring from a `--backup` snapshot

1. Quit T3 Code completely so `userdata/server-owner.sqlite` is unlocked.
2. Replace `~/.t3/userdata/statev2.sqlite` (and remove any stale `-wal` / `-shm` files before copying the backup's `-wal` if present):
   ```bash
   BACKUP_RUN_DIR="$HOME/.t3/backups/statev2-backup-<timestamp>-<id>"
   rm -f "$HOME/.t3/userdata/statev2.sqlite-wal" "$HOME/.t3/userdata/statev2.sqlite-shm"
   cp -p "$BACKUP_RUN_DIR/statev2.sqlite" "$HOME/.t3/userdata/statev2.sqlite"
   if [[ -f "$BACKUP_RUN_DIR/statev2.sqlite-wal" ]]; then
     cp -p "$BACKUP_RUN_DIR/statev2.sqlite-wal" "$HOME/.t3/userdata/statev2.sqlite-wal"
   fi
   ```
3. Relaunch T3 Code. (Optional sidecar copies live under `~/.t3/imported/` and can be removed independently if desired.)

## Testing & real-server verification

```bash
# Runs all unit & integration tests (works out-of-the-box without T3 installed via tests/fixtures/minimal_t3_schema_v188.sql,
# and automatically runs live `t3 serve` + WebSocket verification when `t3` and `node` are available)
cargo test
```

```bash
# End-to-end live server harness against isolated temp directories
./scripts/verify-with-t3.sh --session <session-uuid>
```

## License

[MIT](LICENSE)
