use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, TimeZone, Utc};
use rusqlite::Connection;
use serde_json::{Value, json};
use similar::TextDiff;

use crate::claude::path_guard::{
    has_no_symlink_chain, is_regular_non_symlink_dir, is_regular_non_symlink_file,
};
use crate::codex::jsonl::parse_apply_patch_changes;
use crate::codex::sqlite::{
    PendingTurnItem, SubagentSpawnRequest, extract_prs_from_text, map_file_change_op,
};
use crate::model::{
    CanonicalAttachment, CanonicalItem, CanonicalTurn, EntrypointKind, ItemStatus, ModelSelection,
    PullRequestRef, RuntimeMode, TodoStep, TokenUsage,
};
use crate::opencode::OpenCodeSourceConfig;
use crate::opencode::artifacts::{
    DEFAULT_OPENCODE_MODEL, decode_opencode_inline_attachment, format_opencode_model,
    make_opencode_model_selection, map_opencode_permission_to_runtime_mode,
    read_contained_shell_log, read_contained_tool_output, read_user_default_opencode_model,
};

const DEFAULT_OPENCODE_MAX_CONTEXT: u64 = 200_000;
const MAX_STORAGE_WALK_DEPTH: usize = 6;
/// Maximum idle gap (10 minutes) under which a `user` message arriving mid `finish == "tool-calls"`
/// loop is classified as a live steering message (`inputIntent: "steer"`) rather than a resumed turn.
const STEER_MAX_GAP_SECS: i64 = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenCodeStorageEra {
    SqliteV2,
    SqliteV1,
    LegacyJsonDir,
}

#[derive(Debug, Clone)]
pub(crate) struct OpenCodeProjectRow {
    pub id: String,
    pub worktree: PathBuf,
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct OpenCodeSessionMeta {
    pub id: String,
    pub era: OpenCodeStorageEra,
    pub project_id: String,
    pub parent_id: Option<String>,
    pub fork_session_id: Option<String>,
    pub directory: PathBuf,
    pub title: Option<String>,
    pub permission_raw: Option<String>,
    pub revert_raw: Option<String>,
    pub agent: Option<String>,
    pub model_raw: Option<String>,
    pub cost: f64,
    pub time_created_ms: i64,
    pub time_updated_ms: i64,
    pub time_archived_ms: Option<i64>,
    pub message_count: usize,
    pub fully_reverted: bool,
    pub first_user_preview: Option<String>,
    pub legacy_json_path: Option<PathBuf>,
}

#[derive(Debug, Default)]
pub(crate) struct OpenCodeCatalog {
    pub projects_by_id: HashMap<String, OpenCodeProjectRow>,
    pub sessions_by_id: HashMap<String, OpenCodeSessionMeta>,
    pub parent_by_child: HashMap<String, String>,
    pub children_by_parent: HashMap<String, Vec<String>>,
    pub top_level_ids: HashSet<String>,
    pub t3_instruction_session_ids: HashSet<String>,
    pub user_default_model: Option<String>,
}

pub(crate) struct SubagentParentPolicy<'a> {
    pub current_parent_id: &'a str,
    pub parent_by_child: &'a HashMap<String, String>,
    pub top_level_ids: &'a HashSet<String>,
}

impl SubagentParentPolicy<'_> {
    pub fn can_claim_child(&self, child_id: &str) -> bool {
        if child_id.is_empty()
            || child_id == self.current_parent_id
            || self.top_level_ids.contains(child_id)
        {
            return false;
        }
        match self.parent_by_child.get(child_id) {
            Some(owner) => owner == self.current_parent_id,
            None => true,
        }
    }
}

pub(crate) struct LoadedOpenCodeTurns {
    pub raw_turns: Vec<RawOpenCodeTurn>,
    pub inferred_model: Option<(String, Option<String>)>,
    pub inferred_agent: Option<String>,
    pub inferred_cwd: Option<PathBuf>,
    pub total_cost: f64,
    pub latest_context_usage: Option<TokenUsage>,
    pub referenced_paths: BTreeSet<PathBuf>,
    pub pull_requests: Vec<PullRequestRef>,
    pub claimed_children: HashSet<String>,
    pub revert_cutoff_ts: Option<DateTime<Utc>>,
    pub warnings: Vec<String>,
}

pub(crate) struct RawOpenCodeTurn {
    pub turn_key: String,
    pub user_message_key: String,
    pub user_text: String,
    pub user_attachments: Vec<CanonicalAttachment>,
    pub started_at: DateTime<Utc>,
    pub completed_at: DateTime<Utc>,
    pub model_selection: Option<ModelSelection>,
    pub cumulative_usage: Option<TokenUsage>,
    pub last_context_usage: Option<TokenUsage>,
    pub last_assistant_id: Option<String>,
    pub items: Vec<PendingTurnItem>,
    pub recorded_errors: HashSet<String>,
}

pub(crate) fn ts_from_opencode_ms(ms_opt: Option<i64>, fallback: DateTime<Utc>) -> DateTime<Utc> {
    let Some(raw) = ms_opt.filter(|&v| v > 0) else {
        return fallback;
    };
    if raw >= 100_000_000_000 {
        Utc.timestamp_millis_opt(raw).single().unwrap_or(fallback)
    } else {
        Utc.timestamp_opt(raw, 0).single().unwrap_or(fallback)
    }
}

pub(crate) fn is_placeholder_opencode_title(title: &str) -> bool {
    let t = title.trim();
    t.is_empty() || t.starts_with("New session - ") || t.starts_with("Child session - ")
}

pub(crate) fn summarize_opencode_prompt(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let single_line: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (idx, ch) in single_line.chars().enumerate() {
        if idx >= 80 {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    Some(out)
}

pub(crate) fn classify_opencode_entrypoint(
    permission_raw: Option<&str>,
    has_t3_instruction: bool,
    first_prompt: Option<&str>,
) -> EntrypointKind {
    if has_t3_instruction {
        return EntrypointKind::T3Code;
    }
    if let Some(perm) = permission_raw
        && (perm.contains("\"t3-code-") || perm.contains("\"t3u-"))
    {
        return EntrypointKind::T3Code;
    }
    if let Some(fp) = first_prompt
        && fp.trim_start().starts_with("[T3 Code:")
    {
        return EntrypointKind::T3Code;
    }
    EntrypointKind::Cli
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [table],
        |r| r.get(0),
    )?;
    Ok(n > 0)
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut cols = HashSet::new();
    let sql = format!("PRAGMA table_info(\"{}\")", table.replace('"', "\"\""));
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    for c in rows {
        cols.push_or_insert(c?);
    }
    Ok(cols)
}

trait SetInsertExt {
    fn push_or_insert(&mut self, v: String);
}
impl SetInsertExt for HashSet<String> {
    fn push_or_insert(&mut self, v: String) {
        self.insert(v);
    }
}

/// Builds the fast in-memory `OpenCodeCatalog` across `opencode.db` (`session_v2` + `session`)
/// and any pre-SQLite `storage/session/**/*.json` files without reading bulk `session_part` payloads.
pub(crate) fn build_opencode_catalog(cfg: &OpenCodeSourceConfig) -> Result<OpenCodeCatalog> {
    let mut cat = OpenCodeCatalog {
        user_default_model: read_user_default_opencode_model(cfg),
        ..OpenCodeCatalog::default()
    };

    let db_path = cfg.db_path();
    if db_path.exists() || fs::symlink_metadata(&db_path).is_ok() {
        let conn = cfg.open_db_ro()?;
        populate_catalog_from_sqlite(&conn, &db_path, &mut cat)?;
    }

    populate_catalog_from_legacy_storage(cfg, &mut cat);

    // Finalize authoritative parent/child indexes across all eras (`L11` + `Low 4`):
    // - Ignore self-parenting (`pid == s.id`) and parents that are missing or have `0` surviving
    //   messages (e.g. empty shell or fully reverted parent) so their children promote to top-level.
    // - Break any parent cycles (`A -> B -> A`) deterministically so cycled sessions never vanish.
    let mut child_ids_sorted: Vec<(String, String, i64)> = cat
        .sessions_by_id
        .values()
        .filter_map(|s| {
            s.parent_id
                .as_ref()
                .map(|p| p.trim())
                .filter(|p| {
                    !p.is_empty()
                        && *p != s.id
                        && cat
                            .sessions_by_id
                            .get(*p)
                            .is_some_and(|pm| pm.message_count > 0 && !pm.fully_reverted)
                })
                .map(|p| (s.id.clone(), p.to_string(), s.time_created_ms))
        })
        .collect();
    child_ids_sorted.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

    for (cid, pid, _) in child_ids_sorted {
        cat.parent_by_child.insert(cid, pid);
    }

    // Detect and break any `parent_by_child` cycle by detaching the lexicographically smallest ID
    // in each cycle (promoting it to `top_level_ids`).
    let candidate_children: Vec<String> = cat.parent_by_child.keys().cloned().collect();
    for start_id in candidate_children {
        if !cat.parent_by_child.contains_key(&start_id) {
            continue;
        }
        let mut chain: Vec<String> = vec![start_id.clone()];
        let mut cur = start_id;
        while let Some(next_parent) = cat.parent_by_child.get(&cur).cloned() {
            if let Some(cycle_pos) = chain.iter().position(|x| x == &next_parent) {
                if let Some(break_id) = chain[cycle_pos..].iter().min().cloned() {
                    cat.parent_by_child.remove(&break_id);
                }
                break;
            }
            chain.push(next_parent.clone());
            cur = next_parent;
        }
    }

    let mut finalized_edges: Vec<(String, String, i64)> = cat
        .parent_by_child
        .iter()
        .map(|(cid, pid)| {
            let tc = cat.sessions_by_id.get(cid).map_or(0, |m| m.time_created_ms);
            (cid.clone(), pid.clone(), tc)
        })
        .collect();
    finalized_edges.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    for (cid, pid, _) in finalized_edges {
        let list = cat.children_by_parent.entry(pid).or_default();
        if !list.contains(&cid) {
            list.push(cid);
        }
    }

    for meta in cat.sessions_by_id.values() {
        if !cat.parent_by_child.contains_key(&meta.id) {
            cat.top_level_ids.insert(meta.id.clone());
        }
    }

    Ok(cat)
}

fn populate_catalog_from_sqlite(
    conn: &Connection,
    db_path: &Path,
    cat: &mut OpenCodeCatalog,
) -> Result<()> {
    if table_exists(conn, "project")? {
        let cols = table_columns(conn, "project")?;
        let name_expr = if cols.contains("name") {
            "name"
        } else {
            "NULL"
        };
        let sql = format!("SELECT id, worktree, {name_expr} FROM project");
        let mut stmt = conn
            .prepare(&sql)
            .with_context(|| format!("preparing project query on {}", db_path.display()))?;
        let rows = stmt.query_map([], |r| {
            Ok(OpenCodeProjectRow {
                id: r.get(0)?,
                worktree: PathBuf::from(r.get::<_, Option<String>>(1)?.unwrap_or_default()),
                name: r
                    .get::<_, Option<String>>(2)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            })
        })?;
        for row in rows {
            let p = row?;
            cat.projects_by_id.insert(p.id.clone(), p);
        }
    }

    if table_exists(conn, "instruction_entry")? {
        let cols = table_columns(conn, "instruction_entry")?;
        let sql = if cols.contains("removed") {
            "SELECT DISTINCT session_id FROM instruction_entry WHERE key = 't3-code' AND COALESCE(removed, 0) = 0"
        } else {
            "SELECT DISTINCT session_id FROM instruction_entry WHERE key = 't3-code'"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        for r in rows {
            cat.t3_instruction_session_ids.insert(r?);
        }
    }

    // 1. Active v2 sessions (`session_v2` + `session_message`).
    if table_exists(conn, "session_v2")? && table_exists(conn, "session_message")? {
        let mut msg_counts: HashMap<String, usize> = HashMap::new();
        {
            let mut cstmt = conn.prepare(
                "SELECT session_id, COUNT(*)
                 FROM session_message
                 WHERE type IN ('user', 'assistant', 'shell', 'skill', 'compaction')
                 GROUP BY session_id",
            )?;
            let crows = cstmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
            })?;
            for cr in crows {
                let (sid, cnt) = cr?;
                msg_counts.insert(sid, cnt);
            }
        }

        let cols = table_columns(conn, "session_v2")?;
        let opt_col =
            |c: &'static str| -> &'static str { if cols.contains(c) { c } else { "NULL" } };
        let sql = format!(
            "SELECT id, project_id, {parent}, {fork}, directory, {title}, {perm}, {rev},
                    {agent}, {model}, COALESCE({cost}, 0.0), time_created, time_updated, {arch}
             FROM session_v2",
            parent = opt_col("parent_id"),
            fork = opt_col("fork_session_id"),
            title = opt_col("title"),
            perm = opt_col("permission"),
            rev = opt_col("revert"),
            agent = opt_col("agent"),
            model = opt_col("model"),
            cost = opt_col("cost"),
            arch = opt_col("time_archived"),
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            let id: String = r.get(0)?;
            Ok(OpenCodeSessionMeta {
                message_count: msg_counts.get(&id).copied().unwrap_or(0),
                id,
                era: OpenCodeStorageEra::SqliteV2,
                project_id: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                parent_id: r
                    .get::<_, Option<String>>(2)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                fork_session_id: r
                    .get::<_, Option<String>>(3)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                directory: PathBuf::from(r.get::<_, Option<String>>(4)?.unwrap_or_default()),
                title: r
                    .get::<_, Option<String>>(5)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                permission_raw: r.get(6)?,
                revert_raw: r.get(7)?,
                agent: r
                    .get::<_, Option<String>>(8)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                model_raw: r.get(9)?,
                cost: r.get::<_, Option<f64>>(10)?.unwrap_or(0.0),
                time_created_ms: r.get::<_, Option<i64>>(11)?.unwrap_or(0),
                time_updated_ms: r.get::<_, Option<i64>>(12)?.unwrap_or(0),
                time_archived_ms: r.get::<_, Option<i64>>(13)?.filter(|&v| v > 0),
                fully_reverted: false,
                first_user_preview: None,
                legacy_json_path: None,
            })
        })?;

        let mut need_preview_ids: Vec<String> = Vec::new();
        let mut revert_check_ids: Vec<(String, RevertBoundary)> = Vec::new();
        for row in rows {
            let meta = row?;
            if meta.message_count > 0
                && let Some(rev) = extract_revert_boundary(meta.revert_raw.as_deref())
            {
                revert_check_ids.push((meta.id.clone(), rev));
            }
            let needs_preview = meta.message_count > 0
                && meta.parent_id.is_none()
                && (meta
                    .title
                    .as_deref()
                    .is_none_or(is_placeholder_opencode_title)
                    || (!cat.t3_instruction_session_ids.contains(&meta.id)
                        && !meta
                            .permission_raw
                            .as_deref()
                            .is_some_and(|p| p.contains("\"t3-code-") || p.contains("\"t3u-"))));
            if needs_preview {
                need_preview_ids.push(meta.id.clone());
            }
            cat.sessions_by_id.insert(meta.id.clone(), meta);
        }

        // `Low 4` (Notes 2 & 3): mark fully reverted v2 sessions with `fully_reverted = true`
        // (preserving raw `message_count` so an older v1 row is NEVER resurrected!) even when
        // non-counted rows (`model-switched`, etc.) precede the first user message or `partID` is set.
        if !revert_check_ids.is_empty() {
            let has_sp = table_exists(conn, "session_part")?;
            for (sid, rev) in revert_check_ids {
                if is_v2_session_fully_reverted(conn, &sid, &rev, has_sp)?
                    && let Some(entry) = cat.sessions_by_id.get_mut(&sid)
                {
                    entry.fully_reverted = true;
                }
            }
        }

        if !need_preview_ids.is_empty() {
            let mut pstmt = conn.prepare(
                "SELECT substr(json_extract(data, '$.text'), 1, 240)
                 FROM session_message
                 WHERE session_id = ?1 AND type = 'user'
                 ORDER BY seq ASC
                 LIMIT 1",
            )?;
            for sid in need_preview_ids {
                if let Ok(Some(txt)) = pstmt.query_row([&sid], |r| r.get::<_, Option<String>>(0))
                    && let Some(entry) = cat.sessions_by_id.get_mut(&sid)
                {
                    entry.first_user_preview = Some(txt);
                }
            }
        }
    }

    // 2. Legacy v1 SQLite sessions (`session` + `message` + `part`) NOT already in `session_v2`.
    if table_exists(conn, "session")? && table_exists(conn, "message")? {
        let mut v1_counts: HashMap<String, usize> = HashMap::new();
        {
            let mut cstmt =
                conn.prepare("SELECT session_id, COUNT(*) FROM message GROUP BY session_id")?;
            let crows = cstmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
            })?;
            for cr in crows {
                let (sid, cnt) = cr?;
                v1_counts.insert(sid, cnt);
            }
        }

        let cols = table_columns(conn, "session")?;
        let opt_col =
            |c: &'static str| -> &'static str { if cols.contains(c) { c } else { "NULL" } };
        let sql = format!(
            "SELECT id, project_id, {parent}, directory, {title}, {perm}, {rev},
                    {agent}, {model}, COALESCE({cost}, 0.0), time_created, time_updated, {arch}
             FROM session",
            parent = opt_col("parent_id"),
            title = opt_col("title"),
            perm = opt_col("permission"),
            rev = opt_col("revert"),
            agent = opt_col("agent"),
            model = opt_col("model"),
            cost = opt_col("cost"),
            arch = opt_col("time_archived"),
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            let id: String = r.get(0)?;
            Ok(OpenCodeSessionMeta {
                message_count: v1_counts.get(&id).copied().unwrap_or(0),
                id,
                era: OpenCodeStorageEra::SqliteV1,
                project_id: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                parent_id: r
                    .get::<_, Option<String>>(2)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                fork_session_id: None,
                directory: PathBuf::from(r.get::<_, Option<String>>(3)?.unwrap_or_default()),
                title: r
                    .get::<_, Option<String>>(4)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                permission_raw: r.get(5)?,
                revert_raw: r.get(6)?,
                agent: r
                    .get::<_, Option<String>>(7)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                model_raw: r.get(8)?,
                cost: r.get::<_, Option<f64>>(9)?.unwrap_or(0.0),
                time_created_ms: r.get::<_, Option<i64>>(10)?.unwrap_or(0),
                time_updated_ms: r.get::<_, Option<i64>>(11)?.unwrap_or(0),
                time_archived_ms: r.get::<_, Option<i64>>(12)?.filter(|&v| v > 0),
                fully_reverted: false,
                first_user_preview: None,
                legacy_json_path: None,
            })
        })?;

        let has_v1_part = table_exists(conn, "part")?;
        let mut v1_preview_ids = Vec::new();
        for row in rows {
            let mut meta = row?;
            if let Some(existing) = cat.sessions_by_id.get(&meta.id) {
                // `L11` + Note 3: if `session_v2` holds only an empty 0-message un-reverted shell row
                // while v1 still has messages, fall back to v1; NEVER resurrect v1 if v2 had messages
                // that the user explicitly undid (`existing.fully_reverted` / `existing.message_count > 0`)!
                if existing.message_count > 0 || existing.fully_reverted || meta.message_count == 0
                {
                    continue;
                }
                if meta.fork_session_id.is_none() {
                    meta.fork_session_id = existing.fork_session_id.clone();
                }
                if meta.time_archived_ms.is_none() {
                    meta.time_archived_ms = existing.time_archived_ms;
                }
            }
            if meta.message_count > 0
                && let Some(rev) = extract_revert_boundary(meta.revert_raw.as_deref())
                && is_v1_session_fully_reverted(conn, &meta.id, &rev, has_v1_part)?
            {
                meta.fully_reverted = true;
            }
            if meta.message_count > 0 && !meta.fully_reverted && meta.parent_id.is_none() {
                v1_preview_ids.push(meta.id.clone());
            }
            cat.sessions_by_id.insert(meta.id.clone(), meta);
        }

        if !v1_preview_ids.is_empty() && table_exists(conn, "part")? {
            let mut pstmt = conn.prepare(
                "SELECT substr(json_extract(p.data, '$.text'), 1, 240)
                 FROM message m
                 JOIN part p ON p.message_id = m.id
                 WHERE m.session_id = ?1
                   AND json_extract(m.data, '$.role') = 'user'
                   AND json_extract(p.data, '$.type') = 'text'
                 ORDER BY m.time_created ASC, p.time_created ASC, p.id ASC
                 LIMIT 1",
            )?;
            for sid in v1_preview_ids {
                if let Ok(Some(txt)) = pstmt.query_row([&sid], |r| r.get::<_, Option<String>>(0))
                    && let Some(entry) = cat.sessions_by_id.get_mut(&sid)
                {
                    entry.first_user_preview = Some(txt);
                }
            }
        }
    }

    Ok(())
}

fn populate_catalog_from_legacy_storage(cfg: &OpenCodeSourceConfig, cat: &mut OpenCodeCatalog) {
    let storage_root = cfg.storage_dir();
    if !is_regular_non_symlink_dir(&storage_root)
        || !has_no_symlink_chain(&cfg.data_dir, &storage_root)
    {
        return;
    }

    let proj_dir = storage_root.join("project");
    if is_regular_non_symlink_dir(&proj_dir) && has_no_symlink_chain(&cfg.data_dir, &proj_dir) {
        let mut proj_files = Vec::new();
        walk_json_files_bounded(&cfg.data_dir, &proj_dir, 0, &mut proj_files);
        proj_files.sort();
        for pf in proj_files {
            if let Ok(raw) = fs::read_to_string(&pf)
                && let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{FEFF}'))
                && let Some(id) = v
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                cat.projects_by_id
                    .entry(id.to_string())
                    .or_insert_with(|| OpenCodeProjectRow {
                        id: id.to_string(),
                        worktree: PathBuf::from(
                            v.get("worktree").and_then(Value::as_str).unwrap_or(""),
                        ),
                        name: v
                            .get("name")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty()),
                    });
            }
        }
    }

    let ses_dir = storage_root.join("session");
    if !is_regular_non_symlink_dir(&ses_dir) || !has_no_symlink_chain(&cfg.data_dir, &ses_dir) {
        return;
    }
    let mut ses_files = Vec::new();
    walk_json_files_bounded(&cfg.data_dir, &ses_dir, 0, &mut ses_files);
    ses_files.sort();

    let msg_root = storage_root.join("message");
    for sf in ses_files {
        let Ok(raw) = fs::read_to_string(&sf) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{FEFF}')) else {
            continue;
        };
        let Some(mut meta) =
            parse_session_info_json(&v, OpenCodeStorageEra::LegacyJsonDir, Some(sf))
        else {
            continue;
        };
        let ses_msg_dir = msg_root.join(&meta.id);
        if is_regular_non_symlink_dir(&ses_msg_dir)
            && has_no_symlink_chain(&cfg.data_dir, &ses_msg_dir)
            && let Ok(rd) = fs::read_dir(&ses_msg_dir)
        {
            meta.message_count = rd
                .flatten()
                .filter(|e| {
                    let p = e.path();
                    is_regular_non_symlink_file(&p)
                        && p.extension().and_then(|x| x.to_str()) == Some("json")
                })
                .count();
        }
        if let Some(existing) = cat.sessions_by_id.get(&meta.id)
            && (existing.message_count > 0 || existing.fully_reverted || meta.message_count == 0)
        {
            continue;
        }
        if meta.message_count > 0
            && let Some(rev) = extract_revert_boundary(meta.revert_raw.as_deref())
            && is_legacy_storage_session_fully_reverted(
                &cfg.data_dir,
                &storage_root,
                &meta.id,
                &rev,
            )
        {
            meta.fully_reverted = true;
        }
        cat.sessions_by_id.insert(meta.id.clone(), meta);
    }
}

fn is_legacy_storage_session_fully_reverted(
    anchor: &Path,
    storage_root: &Path,
    sid: &str,
    rev: &RevertBoundary,
) -> bool {
    let msg_dir = storage_root.join("message").join(sid);
    if !is_regular_non_symlink_dir(&msg_dir) || !has_no_symlink_chain(anchor, &msg_dir) {
        return false;
    }
    let Ok(rd) = fs::read_dir(&msg_dir) else {
        return false;
    };
    let mut raw_msgs: Vec<(i64, String, Value)> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !is_regular_non_symlink_file(&p)
            || p.extension().and_then(|x| x.to_str()) != Some("json")
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let Ok(mv) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{FEFF}')) else {
            continue;
        };
        let fallback_id = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("msg")
            .to_string();
        let mid = mv
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or(&fallback_id)
            .to_string();
        let tc = mv
            .pointer("/time/created")
            .or_else(|| mv.get("time_created"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        raw_msgs.push((tc, mid, mv));
    }
    raw_msgs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let part_root = storage_root.join("part");
    for (_tc, mid, mv) in raw_msgs {
        if mid == rev.message_id {
            let Some(ref stop_pid) = rev.part_id else {
                return true;
            };
            let has_direct_text = mv
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let pdir = part_root.join(&mid);
            if is_regular_non_symlink_dir(&pdir)
                && has_no_symlink_chain(anchor, &pdir)
                && let Ok(prd) = fs::read_dir(&pdir)
            {
                let mut parts: Vec<(i64, String, Value)> = Vec::new();
                for pe in prd.flatten() {
                    let pp = pe.path();
                    if !is_regular_non_symlink_file(&pp)
                        || pp.extension().and_then(|x| x.to_str()) != Some("json")
                    {
                        continue;
                    }
                    if let Ok(praw) = fs::read_to_string(&pp)
                        && let Ok(mut pv) =
                            serde_json::from_str::<Value>(praw.trim_start_matches('\u{FEFF}'))
                    {
                        let pid = pv
                            .get("id")
                            .and_then(Value::as_str)
                            .or_else(|| pp.file_stem().and_then(|s| s.to_str()))
                            .unwrap_or("part")
                            .to_string();
                        if let Some(obj) = pv.as_object_mut() {
                            obj.entry("id")
                                .or_insert_with(|| Value::String(pid.clone()));
                        }
                        let ptc = pv
                            .pointer("/time/start")
                            .or_else(|| pv.pointer("/time/created"))
                            .or_else(|| pv.pointer("/state/time/start"))
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        parts.push((ptc, pid, pv));
                    }
                }
                parts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut kept = 0usize;
                let mut matched = false;
                for (_, _, pv) in parts {
                    if part_matches_revert_id(&pv, None, stop_pid) {
                        matched = true;
                        break;
                    }
                    kept += 1;
                }
                return !matched || (kept == 0 && !has_direct_text);
            }
            return true;
        }
        let role = mv
            .get("role")
            .or_else(|| mv.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if matches!(
            role,
            "user" | "assistant" | "shell" | "skill" | "compaction"
        ) {
            return false;
        }
    }
    false
}

fn walk_json_files_bounded(anchor: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_STORAGE_WALK_DEPTH
        || !is_regular_non_symlink_dir(dir)
        || !has_no_symlink_chain(anchor, dir)
    {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if is_regular_non_symlink_dir(&p) {
            walk_json_files_bounded(anchor, &p, depth + 1, out);
        } else if is_regular_non_symlink_file(&p)
            && p.extension().and_then(|e| e.to_str()) == Some("json")
        {
            out.push(p);
        }
    }
}

pub(crate) fn parse_session_info_json(
    v: &Value,
    era: OpenCodeStorageEra,
    legacy_json_path: Option<PathBuf>,
) -> Option<OpenCodeSessionMeta> {
    let id = v.get("id")?.as_str()?.trim();
    if id.is_empty() {
        return None;
    }
    let project_id = v
        .get("projectID")
        .or_else(|| v.get("project_id"))
        .and_then(Value::as_str)
        .unwrap_or("global")
        .to_string();
    let parent_id = v
        .get("parentID")
        .or_else(|| v.get("parent_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let fork_session_id = v
        .get("forkSessionID")
        .or_else(|| v.get("fork_session_id"))
        .or_else(|| v.pointer("/fork/sessionID"))
        .or_else(|| v.pointer("/fork/sessionId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let directory = PathBuf::from(
        v.get("directory")
            .or_else(|| v.pointer("/location/directory"))
            .or_else(|| v.pointer("/path/cwd"))
            .and_then(Value::as_str)
            .unwrap_or(""),
    );
    let title = v
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let permission_raw = v
        .get("permission")
        .or_else(|| v.get("permissions"))
        .and_then(|p| {
            if p.is_null() {
                None
            } else if let Some(s) = p.as_str() {
                let st = s.trim();
                if st.starts_with('{') || st.starts_with('[') || st.starts_with('"') {
                    Some(st.to_string())
                } else {
                    serde_json::to_string(p).ok()
                }
            } else {
                serde_json::to_string(p).ok()
            }
        });
    let revert_raw = v.get("revert").and_then(|rv| {
        if rv.is_null() {
            None
        } else if let Some(s) = rv.as_str() {
            Some(s.to_string())
        } else {
            serde_json::to_string(rv).ok()
        }
    });
    let agent = v
        .get("agent")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let model_raw = v.get("model").and_then(|m| {
        if m.is_null() {
            None
        } else if let Some(s) = m.as_str() {
            Some(s.to_string())
        } else {
            serde_json::to_string(m).ok()
        }
    });
    let time_created_ms = v
        .pointer("/time/created")
        .or_else(|| v.get("time_created"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let time_updated_ms = v
        .pointer("/time/updated")
        .or_else(|| v.get("time_updated"))
        .and_then(Value::as_i64)
        .unwrap_or(time_created_ms);
    let time_archived_ms = v
        .pointer("/time/archived")
        .or_else(|| v.get("time_archived"))
        .and_then(Value::as_i64)
        .filter(|&ms| ms > 0);
    let cost = v.get("cost").and_then(Value::as_f64).unwrap_or(0.0);

    Some(OpenCodeSessionMeta {
        id: id.to_string(),
        era,
        project_id,
        parent_id,
        fork_session_id,
        directory,
        title,
        permission_raw,
        revert_raw,
        agent,
        model_raw,
        cost,
        time_created_ms,
        time_updated_ms,
        time_archived_ms,
        message_count: 0,
        fully_reverted: false,
        first_user_preview: None,
        legacy_json_path,
    })
}

pub(crate) fn parse_model_json_str(raw: Option<&str>) -> Option<(String, Option<String>)> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return extract_model_and_variant(&v);
    }
    format_opencode_model(None, Some(s)).map(|m| (m, None))
}

fn extract_model_and_variant(v: &Value) -> Option<(String, Option<String>)> {
    if let Some(s) = v.as_str() {
        return format_opencode_model(None, Some(s)).map(|m| (m, None));
    }
    let obj = v.as_object()?;
    let provider_id = obj
        .get("providerID")
        .or_else(|| obj.get("providerId"))
        .or_else(|| obj.get("provider"))
        .and_then(Value::as_str);
    let model_id = obj
        .get("id")
        .or_else(|| obj.get("modelID"))
        .or_else(|| obj.get("modelId"))
        .or_else(|| obj.get("model"))
        .and_then(Value::as_str);
    let variant = obj
        .get("variant")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default" && *s != "t3:default")
        .map(ToOwned::to_owned);
    let model = format_opencode_model(provider_id, model_id)?;
    Some((model, variant))
}

#[derive(Debug, Clone)]
struct RevertBoundary {
    message_id: String,
    part_id: Option<String>,
}

fn extract_revert_boundary(revert_raw: Option<&str>) -> Option<RevertBoundary> {
    let raw = revert_raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let v: Value = serde_json::from_str(raw).ok()?;
    let inner = v.get("revert").filter(|rv| rv.is_object()).unwrap_or(&v);
    let message_id = inner
        .get("messageID")
        .or_else(|| inner.get("messageId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let part_id = inner
        .get("partID")
        .or_else(|| inner.get("partId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    Some(RevertBoundary {
        message_id,
        part_id,
    })
}

fn part_matches_revert_id(pval: &Value, call_id: Option<&str>, stop_pid: &str) -> bool {
    pval.get("id")
        .or_else(|| pval.get("partID"))
        .and_then(Value::as_str)
        .is_some_and(|id| id == stop_pid)
        || call_id == Some(stop_pid)
}

fn is_v2_session_fully_reverted(
    conn: &Connection,
    sid: &str,
    rev: &RevertBoundary,
    has_session_part: bool,
) -> Result<bool> {
    let mut stmt = conn.prepare(
        "SELECT id, type, data
         FROM session_message
         WHERE session_id = ?1
         ORDER BY seq ASC, time_created ASC, id ASC",
    )?;
    let rows = stmt.query_map([sid], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;
    for r in rows {
        let (mid, mtype, data_raw) = r?;
        if mid == rev.message_id {
            let Some(ref stop_pid) = rev.part_id else {
                return Ok(true);
            };
            if mtype == "user" {
                return Ok(true);
            }
            if mtype == "assistant" {
                if has_session_part {
                    let mut pstmt = conn.prepare(
                        "SELECT call_id, data
                         FROM session_part
                         WHERE session_id = ?1 AND message_id = ?2
                         ORDER BY ordinal ASC",
                    )?;
                    let prows = pstmt.query_map([sid, mid.as_str()], |pr| {
                        Ok((pr.get::<_, Option<String>>(0)?, pr.get::<_, String>(1)?))
                    })?;
                    let mut idx = 0usize;
                    let mut matched_pos = None;
                    for pr in prows {
                        let (cid, praw) = pr?;
                        if let Ok(pv) = serde_json::from_str::<Value>(&praw)
                            && part_matches_revert_id(&pv, cid.as_deref(), stop_pid)
                        {
                            matched_pos = Some(idx);
                            break;
                        }
                        idx += 1;
                    }
                    if idx > 0 || matched_pos.is_some() {
                        return Ok(matched_pos.is_none_or(|pos| pos == 0));
                    }
                }
                if let Ok(mv) = serde_json::from_str::<Value>(&data_raw)
                    && let Some(arr) = mv.get("content").and_then(Value::as_array)
                {
                    let pos = arr
                        .iter()
                        .position(|pv| part_matches_revert_id(pv, None, stop_pid));
                    return Ok(pos.is_none_or(|p| p == 0));
                }
            }
            return Ok(true);
        }
        if matches!(
            mtype.as_str(),
            "user" | "assistant" | "shell" | "skill" | "compaction"
        ) {
            return Ok(false);
        }
    }
    Ok(false)
}

fn is_v1_session_fully_reverted(
    conn: &Connection,
    sid: &str,
    rev: &RevertBoundary,
    has_part_table: bool,
) -> Result<bool> {
    let mut stmt = conn.prepare(
        "SELECT id, data
         FROM message
         WHERE session_id = ?1
         ORDER BY time_created ASC, id ASC",
    )?;
    let rows = stmt.query_map([sid], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
    })?;
    for r in rows {
        let (mid, raw) = r?;
        let mv = serde_json::from_str::<Value>(&raw).unwrap_or(Value::Null);
        if mid == rev.message_id {
            let Some(ref stop_pid) = rev.part_id else {
                return Ok(true);
            };
            let has_direct_text = mv
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if has_part_table {
                let mut pstmt = conn.prepare(
                    "SELECT id, data
                     FROM part
                     WHERE session_id = ?1 AND message_id = ?2
                     ORDER BY time_created ASC, id ASC",
                )?;
                let prows = pstmt.query_map([sid, mid.as_str()], |pr| {
                    Ok((pr.get::<_, String>(0)?, pr.get::<_, String>(1)?))
                })?;
                let mut kept_non_empty = 0usize;
                let mut matched = false;
                for pr in prows {
                    let (pid, praw) = pr?;
                    let mut pv = serde_json::from_str::<Value>(&praw).unwrap_or(Value::Null);
                    if let Some(obj) = pv.as_object_mut() {
                        obj.entry("id").or_insert_with(|| Value::String(pid));
                    }
                    if part_matches_revert_id(&pv, None, stop_pid) {
                        matched = true;
                        break;
                    }
                    kept_non_empty += 1;
                }
                return Ok(!matched || (kept_non_empty == 0 && !has_direct_text));
            }
            return Ok(true);
        }
        let role = mv
            .get("role")
            .or_else(|| mv.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if matches!(
            role,
            "user" | "assistant" | "shell" | "skill" | "compaction"
        ) {
            return Ok(false);
        }
    }
    Ok(false)
}

type ExportMessageEntry = (Value, Vec<Value>);

/// Applies `RevertBoundary` (`messageID` + optional `partID`) to an ordered slice of `(msg_val, parts)`
/// entries (`M5`), dropping all undone messages/parts from the boundary onward (including when
/// `messageID` is the very first message!) and returning the cutoff timestamp so reverted subagents
/// are never re-attached to an earlier turn.
fn apply_revert_to_export_or_v1_entries(
    entries: Vec<ExportMessageEntry>,
    revert: Option<&RevertBoundary>,
    fallback_ts: DateTime<Utc>,
) -> (Vec<ExportMessageEntry>, Option<DateTime<Utc>>) {
    let Some(rev) = revert else {
        return (entries, None);
    };
    let mut kept = Vec::with_capacity(entries.len());
    let mut cutoff_ts: Option<DateTime<Utc>> = None;
    let mut running_ts = fallback_ts;

    for (mval, parts) in entries {
        let m_ts = ts_from_opencode_ms(
            mval.pointer("/time/created")
                .or_else(|| mval.get("_row_time_created"))
                .and_then(Value::as_i64),
            running_ts,
        );
        running_ts = running_ts.max(m_ts);
        let mid = mval.get("id").and_then(Value::as_str).unwrap_or("");
        if mid == rev.message_id {
            cutoff_ts = Some(m_ts);
            if let Some(ref stop_pid) = rev.part_id {
                let mut kept_parts = Vec::new();
                let mut matched_part = false;
                for p in parts {
                    if part_matches_revert_id(&p, None, stop_pid) {
                        matched_part = true;
                        if let Some(pts) = p
                            .pointer("/time/start")
                            .or_else(|| p.pointer("/time/created"))
                            .or_else(|| p.pointer("/state/time/start"))
                            .or_else(|| p.get("_row_time_created"))
                            .and_then(Value::as_i64)
                            .filter(|&v| v > 0)
                        {
                            cutoff_ts = Some(ts_from_opencode_ms(Some(pts), m_ts));
                        }
                        break;
                    }
                    kept_parts.push(p);
                }
                let has_direct_text = mval
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
                if matched_part && (!kept_parts.is_empty() || has_direct_text) {
                    kept.push((mval, kept_parts));
                }
            }
            break;
        }
        kept.push((mval, parts));
    }
    (kept, cutoff_ts)
}

/// Loads turns and items for `meta` from its backing storage era (`SqliteV2`, `SqliteV1`, or `LegacyJsonDir`).
pub(crate) fn load_turns_for_session_meta(
    cfg: &OpenCodeSourceConfig,
    meta: &OpenCodeSessionMeta,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<LoadedOpenCodeTurns> {
    match meta.era {
        OpenCodeStorageEra::SqliteV2 => {
            let conn = cfg.open_db_ro()?;
            load_v2_turns_from_sqlite(cfg, &conn, meta, policy, expected_uid)
        }
        OpenCodeStorageEra::SqliteV1 => {
            let conn = cfg.open_db_ro()?;
            load_v1_turns_from_sqlite(cfg, &conn, meta, policy, expected_uid)
        }
        OpenCodeStorageEra::LegacyJsonDir => {
            load_legacy_storage_turns(cfg, meta, policy, expected_uid)
        }
    }
}

/// Loads an `opencode export <ses_id>` JSON document (`{ "info": {...}, "messages": [ { "info": {...}, "parts": [...] } ] }`)
/// or a standalone `storage/session/.../ses_*.json` file passed via `--file`.
pub(crate) fn load_standalone_opencode_json_file(
    cfg: &OpenCodeSourceConfig,
    path: &Path,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<(OpenCodeSessionMeta, LoadedOpenCodeTurns)> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("reading OpenCode JSON {}", path.display()))?;
    let root: Value = serde_json::from_str(raw.trim_start_matches('\u{FEFF}'))
        .with_context(|| format!("parsing OpenCode JSON {}", path.display()))?;

    if let Some(info_val) = root.get("info")
        && let Some(msgs_arr) = root.get("messages").and_then(Value::as_array)
    {
        let mut meta = parse_session_info_json(
            info_val,
            OpenCodeStorageEra::LegacyJsonDir,
            Some(path.to_path_buf()),
        )
        .with_context(|| format!("missing session `info.id` in {}", path.display()))?;
        meta.message_count = msgs_arr.len();
        let raw_entries: Vec<(Value, Vec<Value>)> = msgs_arr
            .iter()
            .map(|m| {
                let minfo = m.get("info").cloned().unwrap_or_else(|| m.clone());
                let parts = m
                    .get("parts")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                (minfo, parts)
            })
            .collect();
        let revert = extract_revert_boundary(meta.revert_raw.as_deref());
        let fallback_ts =
            ts_from_opencode_ms(Some(meta.time_created_ms), DateTime::<Utc>::UNIX_EPOCH);
        let (entries, cutoff_ts) =
            apply_revert_to_export_or_v1_entries(raw_entries, revert.as_ref(), fallback_ts);
        let mut loaded =
            convert_export_or_v1_messages(cfg, &meta, &entries, &[], policy, expected_uid);
        loaded.revert_cutoff_ts = cutoff_ts;
        return Ok((meta, loaded));
    }

    // Otherwise check if `path` is a `storage/session/<project>/ses_*.json` file with sibling
    // `storage/message/<ses_id>/*.json` and `storage/part/<msg_id>/*.json` directories.
    let meta = parse_session_info_json(
        &root,
        OpenCodeStorageEra::LegacyJsonDir,
        Some(path.to_path_buf()),
    )
    .with_context(|| format!("unrecognized OpenCode JSON format in {}", path.display()))?;
    let loaded = load_legacy_storage_turns_anchored(cfg, &meta, path, policy, expected_uid)?;
    Ok((meta, loaded))
}

#[derive(Debug)]
struct V2MessageRow {
    id: String,
    msg_type: String,
    time_created_ms: i64,
    time_updated_ms: i64,
    data_raw: String,
}

#[derive(Debug)]
struct V2PartRow {
    ordinal: i64,
    call_id: Option<String>,
    time_created_ms: i64,
    time_updated_ms: i64,
    value: Value,
}

fn load_v2_turns_from_sqlite(
    cfg: &OpenCodeSourceConfig,
    conn: &Connection,
    meta: &OpenCodeSessionMeta,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<LoadedOpenCodeTurns> {
    let fallback_ts = ts_from_opencode_ms(Some(meta.time_created_ms), DateTime::<Utc>::UNIX_EPOCH);
    let revert = extract_revert_boundary(meta.revert_raw.as_deref());

    let mut msg_stmt = conn.prepare(
        "SELECT id, type, time_created, time_updated, data
         FROM session_message
         WHERE session_id = ?1
         ORDER BY seq ASC, time_created ASC, id ASC",
    )?;
    let msg_iter = msg_stmt.query_map([&meta.id], |r| {
        Ok(V2MessageRow {
            id: r.get(0)?,
            msg_type: r.get(1)?,
            time_created_ms: r.get::<_, Option<i64>>(2)?.unwrap_or(0),
            time_updated_ms: r.get::<_, Option<i64>>(3)?.unwrap_or(0),
            data_raw: r.get(4)?,
        })
    })?;

    let mut msg_rows = Vec::new();
    let mut revert_cutoff_ts: Option<DateTime<Utc>> = None;
    let mut revert_part_on_last_msg: Option<String> = None;
    for mr in msg_iter {
        let row = mr?;
        if let Some(ref rev) = revert
            && rev.message_id == row.id
        {
            revert_cutoff_ts = Some(ts_from_opencode_ms(Some(row.time_created_ms), fallback_ts));
            if let Some(ref stop_pid) = rev.part_id {
                revert_part_on_last_msg = Some(stop_pid.clone());
                msg_rows.push(row);
            }
            break;
        }
        msg_rows.push(row);
    }

    let mut parts_by_msg: HashMap<String, Vec<V2PartRow>> = HashMap::new();
    let mut warnings = Vec::new();
    if table_exists(conn, "session_part")? {
        let mut part_stmt = conn.prepare(
            "SELECT message_id, ordinal, call_id, time_created, time_updated, data
             FROM session_part
             WHERE session_id = ?1
             ORDER BY message_id ASC, ordinal ASC",
        )?;
        let part_iter = part_stmt.query_map([&meta.id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<i64>>(3)?.unwrap_or(0),
                r.get::<_, Option<i64>>(4)?.unwrap_or(0),
                r.get::<_, String>(5)?,
            ))
        })?;
        for pr in part_iter {
            let (mid, ord, cid, tc, tu, raw) = pr?;
            match serde_json::from_str::<Value>(&raw) {
                Ok(val) => {
                    parts_by_msg.entry(mid).or_default().push(V2PartRow {
                        ordinal: ord,
                        call_id: cid,
                        time_created_ms: tc,
                        time_updated_ms: tu,
                        value: val,
                    });
                }
                Err(err) => {
                    warnings.push(format!(
                        "skipped malformed `session_part` JSON in `{}` (message `{mid}`, ordinal {ord}): {err}",
                        meta.id
                    ));
                }
            }
        }
    }

    let mut builder =
        TurnStreamBuilder::new(cfg, &meta.project_id, fallback_ts, policy, expected_uid);
    builder.warnings.extend(warnings);
    builder.revert_cutoff_ts = revert_cutoff_ts;
    let stop_msg_id = revert.as_ref().map(|r| r.message_id.as_str());

    for mrow in msg_rows {
        let part_stop_for_row = (stop_msg_id == Some(mrow.id.as_str()))
            .then_some(revert_part_on_last_msg.as_deref())
            .flatten();
        let m_start = ts_from_opencode_ms(Some(mrow.time_created_ms), builder.last_ts);
        let m_end = ts_from_opencode_ms(Some(mrow.time_updated_ms), m_start).max(m_start);
        builder.last_ts = builder.last_ts.max(m_end);

        let val: Value = match serde_json::from_str(&mrow.data_raw) {
            Ok(v) => v,
            Err(err) => {
                builder.warnings.push(format!(
                    "skipped malformed `session_message` JSON `{}` in `{}`: {err}",
                    mrow.id, meta.id
                ));
                continue;
            }
        };

        match mrow.msg_type.as_str() {
            "user" => {
                if part_stop_for_row.is_some() {
                    // A revert targeting a part on a v2 user message reverts from that message boundary.
                    continue;
                }
                let text = val
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let mut atts = Vec::new();
                if let Some(files) = val.get("files").and_then(Value::as_array) {
                    for (f_idx, fval) in files.iter().enumerate() {
                        let slot_key = format!("user:{}:file:{f_idx}", mrow.id);
                        if let Some(att) = decode_opencode_inline_attachment(
                            slot_key,
                            fval,
                            &format!("opencode-attachment-{}", f_idx + 1),
                            &mut builder.warnings,
                        ) {
                            atts.push(att);
                        }
                    }
                }
                builder.collect_referenced_paths_from_text(&text);
                let u_ts = ts_from_opencode_ms(
                    val.pointer("/time/created").and_then(Value::as_i64),
                    m_start,
                );
                builder.on_user_message(&mrow.id, text, atts, u_ts);
            }
            "assistant" => {
                // `Low 6`: if `part_stop_for_row` targets this assistant message, verify that
                // `stop_pid` actually matches a part and leaves at least one preceding part;
                // otherwise revert the entire assistant message cleanly!
                if let Some(stop_pid) = part_stop_for_row {
                    let match_pos = if let Some(norm_parts) = parts_by_msg.get(&mrow.id) {
                        norm_parts.iter().position(|prow| {
                            part_matches_revert_id(&prow.value, prow.call_id.as_deref(), stop_pid)
                        })
                    } else if let Some(inline_arr) = val.get("content").and_then(Value::as_array) {
                        inline_arr
                            .iter()
                            .position(|pval| part_matches_revert_id(pval, None, stop_pid))
                    } else {
                        None
                    };
                    if match_pos.is_none_or(|pos| pos == 0) {
                        continue;
                    }
                }

                let a_start = ts_from_opencode_ms(
                    val.pointer("/time/created").and_then(Value::as_i64),
                    m_start,
                );
                let a_end = ts_from_opencode_ms(
                    val.pointer("/time/completed")
                        .or_else(|| val.pointer("/time/streamed"))
                        .and_then(Value::as_i64),
                    m_end,
                )
                .max(a_start);

                let model_pair = val.get("model").and_then(extract_model_and_variant);
                let agent = val
                    .get("agent")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let cost = val.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
                let usage = parse_opencode_tokens_obj(
                    val.get("tokens"),
                    model_pair.as_ref().map(|(m, _)| m.as_str()),
                );
                let finish = val.get("finish").and_then(Value::as_str);

                builder.ensure_turn_for_assistant(
                    &mrow.id,
                    a_start,
                    a_end,
                    model_pair.as_ref(),
                    agent.as_deref(),
                    cost,
                    usage,
                );

                // Parts live EITHER in normalized `session_part` rows OR inline in `data.content[]`.
                if let Some(norm_parts) = parts_by_msg.remove(&mrow.id) {
                    for prow in norm_parts {
                        if let Some(stop_pid) = part_stop_for_row
                            && part_matches_revert_id(
                                &prow.value,
                                prow.call_id.as_deref(),
                                stop_pid,
                            )
                        {
                            builder.revert_cutoff_ts =
                                Some(ts_from_opencode_ms(Some(prow.time_created_ms), a_start));
                            break;
                        }
                        let p_start = ts_from_opencode_ms(Some(prow.time_created_ms), a_start);
                        let p_end =
                            ts_from_opencode_ms(Some(prow.time_updated_ms), a_end).max(p_start);
                        let key = format!("{}:p{}", mrow.id, prow.ordinal);
                        builder.convert_part(
                            &key,
                            prow.call_id.as_deref(),
                            &prow.value,
                            p_start,
                            p_end,
                        );
                    }
                } else if let Some(inline_arr) = val.get("content").and_then(Value::as_array) {
                    for (c_idx, pval) in inline_arr.iter().enumerate() {
                        if let Some(stop_pid) = part_stop_for_row
                            && part_matches_revert_id(pval, None, stop_pid)
                        {
                            break;
                        }
                        let key = format!("{}:c{c_idx}", mrow.id);
                        builder.convert_part(&key, None, pval, a_start, a_end);
                    }
                }

                let has_err = if let Some(err_obj) = val.get("error")
                    && !err_obj.is_null()
                {
                    builder.push_error_value(&mrow.id, err_obj, a_end);
                    true
                } else {
                    false
                };

                builder.loop_in_tool_calls = !has_err && finish == Some("tool-calls");
                builder.last_assistant_ts = Some(a_end);
            }
            "idle" => {
                builder.loop_in_tool_calls = false;
                if let Some(err_obj) = val.get("error")
                    && !err_obj.is_null()
                {
                    builder.ensure_turn_shell(&mrow.id, m_start);
                    builder.push_error_value(&mrow.id, err_obj, m_end);
                }
            }
            "compaction" => {
                builder.loop_in_tool_calls = false;
                builder.ensure_turn_shell(&mrow.id, m_start);
                builder.push_item(
                    PendingTurnItem::Ready(CanonicalItem::Compaction {
                        native_key: mrow.id.clone(),
                        before_tokens: None,
                        after_tokens: None,
                        started_at: m_start,
                        completed_at: m_end,
                    }),
                    m_end,
                );
                if let Some(summary) = val
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    builder.push_item(
                        PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                            native_key: format!("compaction-summary:{}", mrow.id),
                            title: "Compaction summary".to_string(),
                            message: summary.to_string(),
                            started_at: m_start,
                            completed_at: m_end,
                        }),
                        m_end,
                    );
                }
                if let Some(err_obj) = val.get("error")
                    && !err_obj.is_null()
                {
                    builder.push_error_value(&mrow.id, err_obj, m_end);
                }
            }
            "model-switched" => {
                if let Some((m, var)) = val.get("model").and_then(extract_model_and_variant) {
                    builder.current_model = Some((m, var));
                }
            }
            "agent-switched" => {
                if let Some(ag) = val
                    .get("agent")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    builder.inferred_agent = Some(ag.to_string());
                }
            }
            "location-switched" => {
                if let Some(dir) = val
                    .pointer("/location/directory")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && builder.inferred_cwd.is_none()
                {
                    builder.inferred_cwd = Some(PathBuf::from(dir));
                }
            }
            "synthetic" => {
                if let Some(txt) = val.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
                if let Some(notice) = val
                    .pointer("/metadata/notice")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && !builder.raw_turns.is_empty()
                {
                    builder.push_item(
                        PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                            native_key: format!("synthetic:{}", mrow.id),
                            title: val
                                .get("description")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .unwrap_or("OpenCode notice")
                                .to_string(),
                            message: notice.to_string(),
                            started_at: m_start,
                            completed_at: m_end,
                        }),
                        m_end,
                    );
                }
            }
            "shell" => {
                builder.on_shell_message(&mrow.id, &val, m_start, m_end);
            }
            "skill" => {
                builder.on_skill_message(&mrow.id, &val, m_start, m_end);
            }
            "system" => {
                if let Some(txt) = val.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
            }
            other => {
                if let Some(txt) = val.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
                builder.warnings.push(format!(
                    "unrecognized OpenCode message type `{other}` (`{}`) in `{}`",
                    mrow.id, meta.id
                ));
            }
        }
    }

    Ok(builder.finish(meta.cost))
}

fn load_v1_turns_from_sqlite(
    cfg: &OpenCodeSourceConfig,
    conn: &Connection,
    meta: &OpenCodeSessionMeta,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<LoadedOpenCodeTurns> {
    let revert = extract_revert_boundary(meta.revert_raw.as_deref());

    let mut msg_stmt = conn.prepare(
        "SELECT id, time_created, time_updated, data
         FROM message
         WHERE session_id = ?1
         ORDER BY time_created ASC, id ASC",
    )?;
    let msg_rows = msg_stmt.query_map([&meta.id], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<i64>>(1)?.unwrap_or(0),
            r.get::<_, Option<i64>>(2)?.unwrap_or(0),
            r.get::<_, String>(3)?,
        ))
    })?;

    let mut parts_by_msg: HashMap<String, Vec<Value>> = HashMap::new();
    let mut warnings = Vec::new();
    if table_exists(conn, "part")? {
        let mut pstmt = conn.prepare(
            "SELECT id, message_id, time_created, time_updated, data
             FROM part
             WHERE session_id = ?1
             ORDER BY message_id ASC, time_created ASC, id ASC",
        )?;
        let prows = pstmt.query_map([&meta.id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<i64>>(2)?.unwrap_or(0),
                r.get::<_, Option<i64>>(3)?.unwrap_or(0),
                r.get::<_, String>(4)?,
            ))
        })?;
        for pr in prows {
            let (pid, mid, ptc, ptu, raw) = pr?;
            match serde_json::from_str::<Value>(&raw) {
                Ok(mut pv) => {
                    if let Some(obj) = pv.as_object_mut() {
                        obj.entry("id").or_insert_with(|| Value::String(pid));
                        obj.entry("_row_time_created").or_insert_with(|| json!(ptc));
                        obj.entry("_row_time_updated").or_insert_with(|| json!(ptu));
                    }
                    parts_by_msg.entry(mid).or_default().push(pv);
                }
                Err(err) => {
                    warnings.push(format!(
                        "skipped malformed v1 `part` `{pid}` in `{}`: {err}",
                        meta.id
                    ));
                }
            }
        }
    }

    let mut raw_entries: Vec<(Value, Vec<Value>)> = Vec::new();
    for mr in msg_rows {
        let (mid, tc, tu, raw) = mr?;
        match serde_json::from_str::<Value>(&raw) {
            Ok(mut mv) => {
                if let Some(obj) = mv.as_object_mut() {
                    obj.entry("id")
                        .or_insert_with(|| Value::String(mid.clone()));
                    obj.entry("_row_time_created").or_insert_with(|| json!(tc));
                    obj.entry("_row_time_updated").or_insert_with(|| json!(tu));
                }
                let parts = parts_by_msg.remove(&mid).unwrap_or_default();
                raw_entries.push((mv, parts));
            }
            Err(err) => {
                warnings.push(format!(
                    "skipped malformed v1 `message` `{mid}` in `{}`: {err}",
                    meta.id
                ));
            }
        }
    }
    let fallback_ts = ts_from_opencode_ms(Some(meta.time_created_ms), DateTime::<Utc>::UNIX_EPOCH);
    let (entries, cutoff_ts) =
        apply_revert_to_export_or_v1_entries(raw_entries, revert.as_ref(), fallback_ts);

    let mut table_todos: Vec<TodoStep> = Vec::new();
    if table_exists(conn, "todo")? {
        let mut tstmt = conn.prepare(
            "SELECT position, content, status
             FROM todo
             WHERE session_id = ?1
             ORDER BY position ASC",
        )?;
        let trows = tstmt.query_map([&meta.id], |r| {
            Ok(TodoStep {
                id: format!("todo-{}", r.get::<_, i64>(0)? + 1),
                text: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                status: normalize_todo_status(&r.get::<_, Option<String>>(2)?.unwrap_or_default()),
            })
        })?;
        for tr in trows {
            let step = tr?;
            if !step.text.trim().is_empty() {
                table_todos.push(step);
            }
        }
    }

    let mut loaded =
        convert_export_or_v1_messages(cfg, meta, &entries, &table_todos, policy, expected_uid);
    loaded.revert_cutoff_ts = cutoff_ts;
    loaded.warnings.splice(0..0, warnings);
    Ok(loaded)
}

fn load_legacy_storage_turns(
    cfg: &OpenCodeSourceConfig,
    meta: &OpenCodeSessionMeta,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<LoadedOpenCodeTurns> {
    let ses_file = meta
        .legacy_json_path
        .as_deref()
        .context("missing legacy JSON path on LegacyJsonDir OpenCode session")?;
    load_legacy_storage_turns_anchored(cfg, meta, ses_file, policy, expected_uid)
}

fn load_legacy_storage_turns_anchored(
    cfg: &OpenCodeSourceConfig,
    meta: &OpenCodeSessionMeta,
    session_json_path: &Path,
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> Result<LoadedOpenCodeTurns> {
    // Infer enclosing `storage/` directory either from `cfg.storage_dir()` or from
    // `<storage>/session/<project>/ses_*.json` ancestors when invoked via `--file`.
    let storage_root =
        find_enclosing_storage_root(session_json_path).unwrap_or_else(|| cfg.storage_dir());
    let anchor = storage_root.parent().unwrap_or(&storage_root);

    let msg_dir = storage_root.join("message").join(&meta.id);
    if !is_regular_non_symlink_dir(&msg_dir) || !has_no_symlink_chain(anchor, &msg_dir) {
        bail!(
            "legacy OpenCode message directory {} is missing or contains a symlink",
            msg_dir.display()
        );
    }

    let mut msg_files: Vec<PathBuf> = fs::read_dir(&msg_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            is_regular_non_symlink_file(p) && p.extension().and_then(|x| x.to_str()) == Some("json")
        })
        .collect();
    msg_files.sort();

    let mut raw_msgs: Vec<(i64, String, Value)> = Vec::new();
    for mf in msg_files {
        let Ok(raw) = fs::read_to_string(&mf) else {
            continue;
        };
        let Ok(mut mv) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{FEFF}')) else {
            continue;
        };
        let fallback_id = mf
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("msg")
            .to_string();
        let mid = mv
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or(&fallback_id)
            .to_string();
        if let Some(obj) = mv.as_object_mut() {
            obj.entry("id")
                .or_insert_with(|| Value::String(mid.clone()));
        }
        let tc = mv
            .pointer("/time/created")
            .or_else(|| mv.get("time_created"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        raw_msgs.push((tc, mid, mv));
    }
    raw_msgs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let revert = extract_revert_boundary(meta.revert_raw.as_deref());
    let part_root = storage_root.join("part");
    let mut raw_entries: Vec<(Value, Vec<Value>)> = Vec::new();
    for (_tc, mid, mv) in raw_msgs {
        let mut parts: Vec<(i64, String, Value)> = Vec::new();
        let pdir = part_root.join(&mid);
        if is_regular_non_symlink_dir(&pdir)
            && has_no_symlink_chain(anchor, &pdir)
            && let Ok(rd) = fs::read_dir(&pdir)
        {
            for e in rd.flatten() {
                let pp = e.path();
                if !is_regular_non_symlink_file(&pp)
                    || pp.extension().and_then(|x| x.to_str()) != Some("json")
                {
                    continue;
                }
                if let Ok(praw) = fs::read_to_string(&pp)
                    && let Ok(mut pv) =
                        serde_json::from_str::<Value>(praw.trim_start_matches('\u{FEFF}'))
                {
                    let pid = pv
                        .get("id")
                        .and_then(Value::as_str)
                        .or_else(|| pp.file_stem().and_then(|s| s.to_str()))
                        .unwrap_or("part")
                        .to_string();
                    if let Some(obj) = pv.as_object_mut() {
                        obj.entry("id")
                            .or_insert_with(|| Value::String(pid.clone()));
                    }
                    let ptc = pv
                        .pointer("/time/start")
                        .or_else(|| pv.pointer("/time/created"))
                        .or_else(|| pv.pointer("/state/time/start"))
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                    parts.push((ptc, pid, pv));
                }
            }
        }
        parts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        raw_entries.push((mv, parts.into_iter().map(|(_, _, v)| v).collect()));
    }

    let fallback_ts = ts_from_opencode_ms(Some(meta.time_created_ms), DateTime::<Utc>::UNIX_EPOCH);
    let (entries, cutoff_ts) =
        apply_revert_to_export_or_v1_entries(raw_entries, revert.as_ref(), fallback_ts);
    let mut loaded = convert_export_or_v1_messages(cfg, meta, &entries, &[], policy, expected_uid);
    loaded.revert_cutoff_ts = cutoff_ts;
    Ok(loaded)
}

fn find_enclosing_storage_root(session_json_path: &Path) -> Option<PathBuf> {
    for anc in session_json_path.ancestors().skip(1) {
        if anc.file_name().and_then(|n| n.to_str()) == Some("session")
            && let Some(storage_dir) = anc.parent()
            && is_regular_non_symlink_dir(storage_dir)
        {
            return Some(storage_dir.to_path_buf());
        }
    }
    None
}

fn convert_export_or_v1_messages(
    cfg: &OpenCodeSourceConfig,
    meta: &OpenCodeSessionMeta,
    entries: &[(Value, Vec<Value>)],
    table_todos: &[TodoStep],
    policy: &SubagentParentPolicy<'_>,
    expected_uid: Option<u32>,
) -> LoadedOpenCodeTurns {
    let fallback_ts = ts_from_opencode_ms(Some(meta.time_created_ms), DateTime::<Utc>::UNIX_EPOCH);
    let mut builder =
        TurnStreamBuilder::new(cfg, &meta.project_id, fallback_ts, policy, expected_uid);

    for (m_idx, (mval, parts)) in entries.iter().enumerate() {
        let mid = mval
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("v1-msg-{}", m_idx + 1));

        let m_start = ts_from_opencode_ms(
            mval.pointer("/time/created")
                .or_else(|| mval.get("_row_time_created"))
                .and_then(Value::as_i64),
            builder.last_ts,
        );
        let m_end = ts_from_opencode_ms(
            mval.pointer("/time/completed")
                .or_else(|| mval.pointer("/time/updated"))
                .or_else(|| mval.get("_row_time_updated"))
                .and_then(Value::as_i64),
            m_start,
        )
        .max(m_start);
        builder.last_ts = builder.last_ts.max(m_end);

        if let Some(cwd_s) = mval
            .pointer("/path/cwd")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            && builder.inferred_cwd.is_none()
        {
            builder.inferred_cwd = Some(PathBuf::from(cwd_s));
        }

        let role = mval
            .get("role")
            .or_else(|| mval.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");

        match role {
            "user" => {
                let mut text_chunks: Vec<String> = Vec::new();
                if let Some(direct_t) = mval.get("text").and_then(Value::as_str)
                    && !direct_t.is_empty()
                {
                    text_chunks.push(direct_t.to_string());
                }
                let mut atts: Vec<CanonicalAttachment> = Vec::new();
                if let Some(files) = mval.get("files").and_then(Value::as_array) {
                    for (f_idx, fval) in files.iter().enumerate() {
                        let slot = format!("user:{mid}:file:{f_idx}");
                        if let Some(att) = decode_opencode_inline_attachment(
                            slot,
                            fval,
                            &format!("opencode-attachment-{}", f_idx + 1),
                            &mut builder.warnings,
                        ) {
                            atts.push(att);
                        }
                    }
                }
                for (p_idx, pval) in parts.iter().enumerate() {
                    let ptype = pval.get("type").and_then(Value::as_str).unwrap_or("");
                    match ptype {
                        "text" => {
                            let is_synthetic = pval
                                .get("synthetic")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if !is_synthetic
                                && let Some(t) = pval.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                text_chunks.push(t.to_string());
                            }
                        }
                        "file" => {
                            let slot = format!("user:{mid}:pfile:{p_idx}");
                            if let Some(att) = decode_opencode_inline_attachment(
                                slot,
                                pval,
                                &format!("opencode-file-{}", p_idx + 1),
                                &mut builder.warnings,
                            ) {
                                atts.push(att);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(model_pair) = extract_v1_or_v2_message_model(mval)
                    && builder.current_model.is_none()
                {
                    builder.current_model = Some(model_pair);
                }
                if let Some(ag) = mval
                    .get("agent")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    builder.inferred_agent = Some(ag.to_string());
                }
                let joined_text = text_chunks.join("\n");
                builder.collect_referenced_paths_from_text(&joined_text);
                builder.on_user_message(&mid, joined_text, atts, m_start);
            }
            "assistant" => {
                let model_pair = extract_v1_or_v2_message_model(mval);
                let agent = mval
                    .get("agent")
                    .or_else(|| mval.get("mode"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let mut msg_cost = mval.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
                let mut msg_usage = parse_opencode_tokens_obj(
                    mval.get("tokens"),
                    model_pair.as_ref().map(|(m, _)| m.as_str()),
                );

                // In v1, `step-finish` parts can also carry per-step token counts and cost.
                if msg_usage.is_none() {
                    let mut acc_u: Option<TokenUsage> = None;
                    for pval in parts {
                        if pval.get("type").and_then(Value::as_str) == Some("step-finish") {
                            msg_cost += pval.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
                            if let Some(su) = parse_opencode_tokens_obj(
                                pval.get("tokens"),
                                model_pair.as_ref().map(|(m, _)| m.as_str()),
                            ) {
                                acc_u = Some(match acc_u {
                                    None => su,
                                    Some(prev) => add_token_usage(&prev, &su),
                                });
                            }
                        }
                    }
                    msg_usage = acc_u;
                }

                builder.ensure_turn_for_assistant(
                    &mid,
                    m_start,
                    m_end,
                    model_pair.as_ref(),
                    agent.as_deref(),
                    msg_cost,
                    msg_usage,
                );

                let effective_parts: &[Value] = if !parts.is_empty() {
                    parts
                } else {
                    mval.get("content")
                        .and_then(Value::as_array)
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                };

                let mut edited_files_in_msg: HashSet<String> = HashSet::new();
                let mut deferred_patch_parts: Vec<(String, &Value, DateTime<Utc>, DateTime<Utc>)> =
                    Vec::new();

                for (p_idx, pval) in effective_parts.iter().enumerate() {
                    let pkey = pval
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(|id| format!("{mid}:{p_idx}:{id}"))
                        .unwrap_or_else(|| format!("{mid}:p{p_idx}"));
                    let p_start = ts_from_opencode_ms(
                        pval.pointer("/time/start")
                            .or_else(|| pval.pointer("/time/created"))
                            .or_else(|| pval.pointer("/state/time/start"))
                            .or_else(|| pval.get("_row_time_created"))
                            .and_then(Value::as_i64),
                        m_start,
                    );
                    let p_end = ts_from_opencode_ms(
                        pval.pointer("/time/end")
                            .or_else(|| pval.pointer("/time/completed"))
                            .or_else(|| pval.pointer("/state/time/end"))
                            .or_else(|| pval.get("_row_time_updated"))
                            .and_then(Value::as_i64),
                        m_end,
                    )
                    .max(p_start);

                    if pval.get("type").and_then(Value::as_str) == Some("patch") {
                        deferred_patch_parts.push((pkey, pval, p_start, p_end));
                        continue;
                    }
                    let produced_files = builder.convert_part(&pkey, None, pval, p_start, p_end);
                    for f in produced_files {
                        edited_files_in_msg.insert(f);
                    }
                }

                // Emit fallback `FileChange` items from v1 `patch` parts ONLY for files not already
                // emitted by an `edit`/`write`/`patch` tool call in the same assistant message.
                for (pkey, pval, p_start, p_end) in deferred_patch_parts {
                    if let Some(files_arr) = pval.get("files").and_then(Value::as_array) {
                        let hash = pval.get("hash").and_then(Value::as_str).unwrap_or("");
                        for (f_idx, fval) in files_arr.iter().enumerate() {
                            if let Some(fp) = fval.as_str().map(str::trim).filter(|s| !s.is_empty())
                                && !edited_files_in_msg.contains(fp)
                            {
                                builder.push_item(
                                    PendingTurnItem::Ready(CanonicalItem::FileChange {
                                        native_key: format!("{pkey}:patch:{f_idx}"),
                                        file_name: fp.to_string(),
                                        operation: "edit".to_string(),
                                        diff_str: if hash.is_empty() {
                                            String::new()
                                        } else {
                                            format!("// OpenCode snapshot patch {hash}")
                                        },
                                        status: ItemStatus::Completed,
                                        started_at: p_start,
                                        completed_at: p_end,
                                    }),
                                    p_end,
                                );
                            }
                        }
                    }
                }

                let has_err = if let Some(err_obj) = mval.get("error")
                    && !err_obj.is_null()
                {
                    builder.push_error_value(&mid, err_obj, m_end);
                    true
                } else {
                    false
                };
                let finish = mval.get("finish").and_then(Value::as_str);
                builder.loop_in_tool_calls = !has_err && finish == Some("tool-calls");
                builder.last_assistant_ts = Some(m_end);
            }
            "idle" => {
                builder.loop_in_tool_calls = false;
                if let Some(err_obj) = mval.get("error")
                    && !err_obj.is_null()
                {
                    builder.ensure_turn_shell(&mid, m_start);
                    builder.push_error_value(&mid, err_obj, m_end);
                }
            }
            "compaction" => {
                builder.loop_in_tool_calls = false;
                builder.ensure_turn_shell(&mid, m_start);
                builder.push_item(
                    PendingTurnItem::Ready(CanonicalItem::Compaction {
                        native_key: mid.clone(),
                        before_tokens: None,
                        after_tokens: None,
                        started_at: m_start,
                        completed_at: m_end,
                    }),
                    m_end,
                );
                if let Some(summary) = mval
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    builder.push_item(
                        PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                            native_key: format!("compaction-summary:{mid}"),
                            title: "Compaction summary".to_string(),
                            message: summary.to_string(),
                            started_at: m_start,
                            completed_at: m_end,
                        }),
                        m_end,
                    );
                }
                if let Some(err_obj) = mval.get("error")
                    && !err_obj.is_null()
                {
                    builder.push_error_value(&mid, err_obj, m_end);
                }
            }
            "shell" => {
                builder.on_shell_message(&mid, mval, m_start, m_end);
            }
            "skill" => {
                builder.on_skill_message(&mid, mval, m_start, m_end);
            }
            "model-switched" => {
                if let Some((m, var)) = mval.get("model").and_then(extract_model_and_variant) {
                    builder.current_model = Some((m, var));
                }
            }
            "agent-switched" => {
                if let Some(ag) = mval
                    .get("agent")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    builder.inferred_agent = Some(ag.to_string());
                }
            }
            "location-switched" => {
                if let Some(dir) = mval
                    .pointer("/location/directory")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && builder.inferred_cwd.is_none()
                {
                    builder.inferred_cwd = Some(PathBuf::from(dir));
                }
            }
            "synthetic" => {
                if let Some(txt) = mval.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
                if let Some(notice) = mval
                    .pointer("/metadata/notice")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && !builder.raw_turns.is_empty()
                {
                    builder.push_item(
                        PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                            native_key: format!("synthetic:{mid}"),
                            title: mval
                                .get("description")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .unwrap_or("OpenCode notice")
                                .to_string(),
                            message: notice.to_string(),
                            started_at: m_start,
                            completed_at: m_end,
                        }),
                        m_end,
                    );
                }
            }
            "system" | "" => {
                if let Some(txt) = mval.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
            }
            other => {
                if let Some(txt) = mval.get("text").and_then(Value::as_str) {
                    builder.collect_referenced_paths_from_text(txt);
                }
                builder.warnings.push(format!(
                    "unrecognized OpenCode message role/type `{other}` (`{mid}`) in `{}`",
                    meta.id
                ));
            }
        }
    }

    if !table_todos.is_empty() && !builder.saw_todowrite_item && !builder.raw_turns.is_empty() {
        let last_ts = builder.last_ts;
        builder.push_item(
            PendingTurnItem::Ready(CanonicalItem::TodoList {
                native_key: format!("v1-table-todos:{}", meta.id),
                steps: table_todos.to_vec(),
                started_at: last_ts,
                completed_at: last_ts,
            }),
            last_ts,
        );
    }

    builder.finish(meta.cost)
}

fn extract_v1_or_v2_message_model(mval: &Value) -> Option<(String, Option<String>)> {
    if let Some(mobj) = mval.get("model")
        && let Some(pair) = extract_model_and_variant(mobj)
    {
        return Some(pair);
    }
    let pid = mval.get("providerID").and_then(Value::as_str);
    let mid = mval.get("modelID").and_then(Value::as_str);
    let variant = mval
        .get("variant")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default" && *s != "t3:default")
        .map(ToOwned::to_owned);
    format_opencode_model(pid, mid).map(|m| (m, variant))
}

struct TurnStreamBuilder<'a> {
    cfg: &'a OpenCodeSourceConfig,
    project_id: &'a str,
    last_ts: DateTime<Utc>,
    policy: &'a SubagentParentPolicy<'a>,
    expected_uid: Option<u32>,
    raw_turns: Vec<RawOpenCodeTurn>,
    current_model: Option<(String, Option<String>)>,
    inferred_agent: Option<String>,
    inferred_cwd: Option<PathBuf>,
    total_cost: f64,
    latest_context_usage: Option<TokenUsage>,
    referenced_paths: BTreeSet<PathBuf>,
    pull_requests: Vec<PullRequestRef>,
    claimed_children: HashSet<String>,
    revert_cutoff_ts: Option<DateTime<Utc>>,
    warnings: Vec<String>,
    loop_in_tool_calls: bool,
    last_assistant_ts: Option<DateTime<Utc>>,
    saw_todowrite_item: bool,
    synthetic_turn_seq: u32,
}

impl<'a> TurnStreamBuilder<'a> {
    fn new(
        cfg: &'a OpenCodeSourceConfig,
        project_id: &'a str,
        initial_ts: DateTime<Utc>,
        policy: &'a SubagentParentPolicy<'a>,
        expected_uid: Option<u32>,
    ) -> Self {
        Self {
            cfg,
            project_id,
            last_ts: initial_ts,
            policy,
            expected_uid,
            raw_turns: Vec::new(),
            current_model: None,
            inferred_agent: None,
            inferred_cwd: None,
            total_cost: 0.0,
            latest_context_usage: None,
            referenced_paths: BTreeSet::new(),
            pull_requests: Vec::new(),
            claimed_children: HashSet::new(),
            revert_cutoff_ts: None,
            warnings: Vec::new(),
            loop_in_tool_calls: false,
            last_assistant_ts: None,
            saw_todowrite_item: false,
            synthetic_turn_seq: 0,
        }
    }

    fn collect_referenced_paths_from_text(&mut self, text: &str) {
        let tool_out_str = self.cfg.tool_output_dir().to_string_lossy().to_string();
        let plans_str = self.cfg.plans_dir().to_string_lossy().to_string();
        for token in text.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>' | ','
                )
        }) {
            let clean = token.trim_end_matches(['.', ':', ';']);
            if (!tool_out_str.is_empty() && clean.starts_with(&tool_out_str))
                || (!plans_str.is_empty() && clean.starts_with(&plans_str))
            {
                self.referenced_paths.insert(PathBuf::from(clean));
            }
        }
    }

    fn on_user_message(
        &mut self,
        msg_id: &str,
        text: String,
        atts: Vec<CanonicalAttachment>,
        ts: DateTime<Utc>,
    ) {
        if text.trim().is_empty() && atts.is_empty() {
            return;
        }
        extract_prs_from_text(&text, ts, &mut self.pull_requests);

        let is_live_steer = self.loop_in_tool_calls
            && !self.raw_turns.is_empty()
            && self
                .last_assistant_ts
                .is_some_and(|prev| (ts - prev).num_seconds().abs() <= STEER_MAX_GAP_SECS);

        if is_live_steer {
            self.push_item(
                PendingTurnItem::Ready(CanonicalItem::SteeringUserMessage {
                    native_key: msg_id.to_string(),
                    text,
                    attachments: atts,
                    started_at: ts,
                    completed_at: ts,
                }),
                ts,
            );
            return;
        }

        self.loop_in_tool_calls = false;
        let sel = self
            .current_model
            .as_ref()
            .map(|(m, v)| make_opencode_model_selection(m, v.as_deref()));
        self.raw_turns.push(RawOpenCodeTurn {
            turn_key: msg_id.to_string(),
            user_message_key: msg_id.to_string(),
            user_text: text,
            user_attachments: atts,
            started_at: ts,
            completed_at: ts,
            model_selection: sel,
            cumulative_usage: None,
            last_context_usage: None,
            last_assistant_id: None,
            items: Vec::new(),
            recorded_errors: HashSet::new(),
        });
    }

    fn ensure_turn_shell(&mut self, fallback_id: &str, ts: DateTime<Utc>) {
        if self.raw_turns.is_empty() {
            self.synthetic_turn_seq += 1;
            let tkey = format!("opencode-turn-{}:{fallback_id}", self.synthetic_turn_seq);
            let sel = self
                .current_model
                .as_ref()
                .map(|(m, v)| make_opencode_model_selection(m, v.as_deref()));
            self.raw_turns.push(RawOpenCodeTurn {
                turn_key: tkey.clone(),
                user_message_key: format!("user:{tkey}"),
                user_text: String::new(),
                user_attachments: Vec::new(),
                started_at: ts,
                completed_at: ts,
                model_selection: sel,
                cumulative_usage: None,
                last_context_usage: None,
                last_assistant_id: None,
                items: Vec::new(),
                recorded_errors: HashSet::new(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_turn_for_assistant(
        &mut self,
        asst_id: &str,
        started_at: DateTime<Utc>,
        completed_at: DateTime<Utc>,
        model_pair: Option<&(String, Option<String>)>,
        agent: Option<&str>,
        cost: f64,
        usage: Option<TokenUsage>,
    ) {
        if let Some((m, v)) = model_pair {
            self.current_model = Some((m.clone(), v.clone()));
        }
        if let Some(ag) = agent {
            self.inferred_agent = Some(ag.to_string());
        }
        if cost > 0.0 {
            self.total_cost += cost;
        }
        self.ensure_turn_shell(asst_id, started_at);

        let cur = self.raw_turns.last_mut().expect("turn ensured");
        if completed_at > cur.completed_at {
            cur.completed_at = completed_at;
        }
        cur.last_assistant_id = Some(asst_id.to_string());
        if let Some((m, v)) = model_pair {
            cur.model_selection = Some(make_opencode_model_selection(m, v.as_deref()));
        }
        if let Some(u) = usage {
            if u.used_context_tokens() > 0 {
                self.latest_context_usage = Some(u.clone());
                cur.last_context_usage = Some(u.clone());
            }
            cur.cumulative_usage = Some(match cur.cumulative_usage.take() {
                None => u,
                Some(prev) => add_token_usage(&prev, &u),
            });
        }
    }

    fn push_item(&mut self, item: PendingTurnItem, completed_at: DateTime<Utc>) {
        if let Some(cur) = self.raw_turns.last_mut() {
            if completed_at > cur.completed_at {
                cur.completed_at = completed_at;
            }
            cur.items.push(item);
        }
    }

    fn push_error_value(&mut self, key_prefix: &str, err_obj: &Value, ts: DateTime<Utc>) {
        let Some((title, msg, code, retryable)) = parse_opencode_error_obj(err_obj) else {
            return;
        };
        let Some(cur) = self.raw_turns.last_mut() else {
            return;
        };
        if !cur.recorded_errors.insert(msg.clone()) {
            return;
        }
        let err_idx = cur.recorded_errors.len() - 1;
        let native_key = if err_idx == 0 {
            format!("{}:turn-error", cur.turn_key)
        } else {
            format!("{}:turn-error:{err_idx}:{key_prefix}", cur.turn_key)
        };
        if ts > cur.completed_at {
            cur.completed_at = ts;
        }
        cur.items.push(PendingTurnItem::Ready(CanonicalItem::Error {
            native_key,
            title,
            message: msg,
            code,
            class: "provider".to_string(),
            retryable,
            started_at: ts,
            completed_at: ts,
        }));
    }

    /// Converts one v1 or v2 assistant `part` into canonical turn items and returns any file paths
    /// emitted as `FileChange` items (so v1 trailing `patch` parts never duplicate them).
    fn convert_part(
        &mut self,
        part_key: &str,
        call_id_col: Option<&str>,
        pval: &Value,
        default_start: DateTime<Utc>,
        default_end: DateTime<Utc>,
    ) -> Vec<String> {
        let mut emitted_files = Vec::new();
        let ptype = pval.get("type").and_then(Value::as_str).unwrap_or("");
        let p_start = ts_from_opencode_ms(
            pval.pointer("/time/created")
                .or_else(|| pval.pointer("/time/start"))
                .or_else(|| pval.pointer("/state/time/start"))
                .and_then(Value::as_i64),
            default_start,
        );
        let p_end = ts_from_opencode_ms(
            pval.pointer("/time/completed")
                .or_else(|| pval.pointer("/time/end"))
                .or_else(|| pval.pointer("/state/time/end"))
                .and_then(Value::as_i64),
            default_end,
        )
        .max(p_start);

        match ptype {
            "reasoning" => {
                if let Some(txt) = pval.get("text").and_then(Value::as_str)
                    && !txt.trim().is_empty()
                {
                    self.push_item(
                        PendingTurnItem::Ready(CanonicalItem::Reasoning {
                            native_key: part_key.to_string(),
                            text: txt.to_string(),
                            started_at: p_start,
                            completed_at: p_end,
                        }),
                        p_end,
                    );
                }
            }
            "text" => {
                if let Some(txt) = pval.get("text").and_then(Value::as_str)
                    && !txt.trim().is_empty()
                {
                    extract_prs_from_text(txt, p_end, &mut self.pull_requests);
                    self.collect_referenced_paths_from_text(txt);
                    self.push_item(
                        PendingTurnItem::Ready(CanonicalItem::AssistantMessage {
                            native_key: part_key.to_string(),
                            text: txt.to_string(),
                            attachments: Vec::new(),
                            started_at: p_start,
                            completed_at: p_end,
                        }),
                        p_end,
                    );
                }
            }
            "file" => {
                let slot = format!("asst-file:{part_key}");
                if let Some(att) = decode_opencode_inline_attachment(
                    slot,
                    pval,
                    "opencode-assistant-file",
                    &mut self.warnings,
                ) {
                    self.push_item(
                        PendingTurnItem::Ready(CanonicalItem::AssistantMessage {
                            native_key: part_key.to_string(),
                            text: String::new(),
                            attachments: vec![att],
                            started_at: p_start,
                            completed_at: p_end,
                        }),
                        p_end,
                    );
                }
            }
            "compaction" => {
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::Compaction {
                        native_key: part_key.to_string(),
                        before_tokens: None,
                        after_tokens: None,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            "subtask" => {
                let prompt = pval
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let desc = pval
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("Subtask")
                    .to_string();
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: part_key.to_string(),
                        tool_name: "subtask".to_string(),
                        input: json!({
                            "agent": pval.get("agent"),
                            "description": desc,
                            "prompt": prompt,
                        }),
                        output: None,
                        attachments: Vec::new(),
                        status: ItemStatus::Completed,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            "tool" => {
                emitted_files = self.convert_tool_part(part_key, call_id_col, pval, p_start, p_end);
            }
            _ => {}
        }
        emitted_files
    }

    fn convert_tool_part(
        &mut self,
        part_key: &str,
        call_id_col: Option<&str>,
        pval: &Value,
        p_start: DateTime<Utc>,
        p_end: DateTime<Utc>,
    ) -> Vec<String> {
        let mut emitted_files = Vec::new();
        let tool_name = pval
            .get("name")
            .or_else(|| pval.get("tool"))
            .and_then(Value::as_str)
            .unwrap_or("tool");
        let call_id = call_id_col
            .or_else(|| pval.get("id").and_then(Value::as_str))
            .or_else(|| pval.get("callID").and_then(Value::as_str))
            .filter(|s| !s.is_empty());

        let state = pval.get("state").unwrap_or(&Value::Null);
        let raw_status = state
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("completed");
        let meta = state.get("metadata").unwrap_or(&Value::Null);
        let is_interrupted = meta
            .get("interrupted")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let status = match raw_status {
            "error" | "failed" => ItemStatus::Failed,
            "running" | "pending" => ItemStatus::Interrupted,
            _ if is_interrupted => ItemStatus::Interrupted,
            _ => ItemStatus::Completed,
        };

        let input = state.get("input").cloned().unwrap_or_else(|| json!({}));
        let (mut out_text, tool_atts) =
            extract_opencode_tool_output(part_key, state, &mut self.warnings);

        // Contained hydration from `<data_dir>/tool-output/tool_*` if `metadata.outputPath` is set.
        if let Some(op_str) = meta
            .get("outputPath")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && let Some((canon, hydrated)) =
                read_contained_tool_output(self.cfg, op_str, self.expected_uid)
        {
            self.referenced_paths.insert(canon);
            let cur_len = out_text.as_ref().map_or(0, String::len);
            if hydrated.len() > cur_len {
                out_text = Some(hydrated);
            }
        }

        if let Some(ref ot) = out_text {
            extract_prs_from_text(ot, p_end, &mut self.pull_requests);
            self.collect_referenced_paths_from_text(ot);
        }

        match tool_name {
            "shell" | "bash" => {
                let cmd = input
                    .get("command")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let desc = input
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .or_else(|| {
                        input
                            .get("workdir")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|w| format!("cwd: {w}"))
                    });
                if out_text.as_ref().is_none_or(|s| s.trim().is_empty())
                    && let Some(sh_id) = meta
                        .get("shellID")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    && let Some(sh_out) = read_contained_shell_log(
                        self.cfg,
                        self.project_id,
                        sh_id,
                        self.expected_uid,
                    )
                {
                    extract_prs_from_text(&sh_out, p_end, &mut self.pull_requests);
                    out_text = Some(sh_out);
                }
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::CommandExecution {
                        native_key: part_key.to_string(),
                        command: cmd,
                        description: desc,
                        output: out_text,
                        attachments: tool_atts,
                        status,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            "edit" | "multiedit" => {
                let file_changes =
                    build_edit_file_changes(part_key, &input, meta, status, p_start, p_end);
                for fc in file_changes {
                    if let PendingTurnItem::Ready(CanonicalItem::FileChange {
                        ref file_name, ..
                    }) = fc
                    {
                        emitted_files.push(file_name.clone());
                    }
                    self.push_item(fc, p_end);
                }
            }
            "write" => {
                let path = input
                    .get("path")
                    .or_else(|| input.get("filePath"))
                    .or_else(|| meta.get("filepath"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                self.collect_referenced_paths_from_text(&path);
                let content = input.get("content").and_then(Value::as_str).unwrap_or("");
                let existed = meta.get("exists").and_then(Value::as_bool).unwrap_or(false);
                let operation = if existed { "edit" } else { "create" }.to_string();
                let diff_str = format_added_content_diff(content);
                emitted_files.push(path.clone());
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::FileChange {
                        native_key: part_key.to_string(),
                        file_name: path,
                        operation,
                        diff_str,
                        status,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            "patch" | "apply_patch" => {
                if let Some(files_arr) = meta.get("files").and_then(Value::as_array)
                    && !files_arr.is_empty()
                {
                    let total = files_arr.len();
                    for (idx, fobj) in files_arr.iter().enumerate() {
                        let fp = fobj
                            .get("file")
                            .or_else(|| fobj.get("movePath"))
                            .and_then(Value::as_str)
                            .unwrap_or("patch")
                            .to_string();
                        let op_raw = fobj
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("update");
                        let patch_s = fobj
                            .get("patch")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let key = if total == 1 {
                            part_key.to_string()
                        } else {
                            format!("{part_key}:file:{idx}")
                        };
                        emitted_files.push(fp.clone());
                        self.push_item(
                            PendingTurnItem::Ready(CanonicalItem::FileChange {
                                native_key: key,
                                file_name: fp,
                                operation: map_file_change_op(op_raw),
                                diff_str: patch_s,
                                status,
                                started_at: p_start,
                                completed_at: p_end,
                            }),
                            p_end,
                        );
                    }
                } else {
                    let patch_text = input
                        .get("patchText")
                        .or_else(|| input.get("patch"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    for fc in parse_apply_patch_changes(part_key, patch_text, status, p_end) {
                        if let PendingTurnItem::Ready(CanonicalItem::FileChange {
                            ref file_name,
                            ..
                        }) = fc
                        {
                            emitted_files.push(file_name.clone());
                        }
                        self.push_item(fc, p_end);
                    }
                }
            }
            "todowrite" => {
                let todos_val = input
                    .get("todos")
                    .or_else(|| meta.get("todos"))
                    .and_then(Value::as_array);
                if let Some(arr) = todos_val {
                    let mut steps = Vec::new();
                    for (idx, item) in arr.iter().enumerate() {
                        let text = item
                            .get("content")
                            .or_else(|| item.get("text"))
                            .or_else(|| item.get("step"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        if text.is_empty() {
                            continue;
                        }
                        let st = item
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("pending");
                        let id = item
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| format!("todo-{}", idx + 1));
                        steps.push(TodoStep {
                            id,
                            text,
                            status: normalize_todo_status(st),
                        });
                    }
                    if !steps.is_empty() {
                        self.saw_todowrite_item = true;
                        self.push_item(
                            PendingTurnItem::Ready(CanonicalItem::TodoList {
                                native_key: part_key.to_string(),
                                steps,
                                started_at: p_start,
                                completed_at: p_end,
                            }),
                            p_end,
                        );
                    }
                }
            }
            "question" => {
                let questions = input
                    .get("questions")
                    .cloned()
                    .unwrap_or_else(|| input.clone());
                let answer = meta
                    .get("answers")
                    .cloned()
                    .filter(|v| !v.is_null())
                    .or_else(|| out_text.map(Value::String));
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::UserInputRequest {
                        native_key: part_key.to_string(),
                        questions,
                        answer,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            "subagent" | "task" => {
                let child_sid = meta
                    .get("sessionID")
                    .or_else(|| meta.get("sessionId"))
                    .or_else(|| input.get("sessionID"))
                    .or_else(|| input.get("session_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);

                let prompt_hint = input
                    .get("prompt")
                    .or_else(|| input.get("description"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let agent_role = input
                    .get("agent")
                    .or_else(|| input.get("subagent_type"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let model_hint = input
                    .get("model")
                    .and_then(extract_model_and_variant)
                    .map(|(m, _)| m);

                if let Some(ref cid) = child_sid
                    && self.policy.can_claim_child(cid)
                    && self.claimed_children.insert(cid.clone())
                {
                    self.push_item(
                        PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                            child_id: cid.clone(),
                            tool_use_id: call_id
                                .map(ToOwned::to_owned)
                                .or_else(|| Some(part_key.to_string())),
                            prompt_hint,
                            model_hint,
                            status_hint: status,
                            ts: p_start,
                        }),
                        p_end,
                    );
                } else {
                    self.push_item(
                        PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                            native_key: part_key.to_string(),
                            tool_name: tool_name.to_string(),
                            input: json!({
                                "agent": agent_role,
                                "sessionID": child_sid,
                                "input": input,
                            }),
                            output: out_text.map(Value::String),
                            attachments: tool_atts,
                            status,
                            started_at: p_start,
                            completed_at: p_end,
                        }),
                        p_end,
                    );
                }
            }
            "websearch" | "webfetch" => {
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::WebSearch {
                        native_key: part_key.to_string(),
                        tool_name: tool_name.to_string(),
                        input,
                        output: out_text.map(Value::String),
                        attachments: tool_atts,
                        status,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
            _ => {
                if let Some(p_str) = input
                    .get("path")
                    .or_else(|| input.get("filePath"))
                    .and_then(Value::as_str)
                {
                    self.collect_referenced_paths_from_text(p_str);
                }
                self.push_item(
                    PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: part_key.to_string(),
                        tool_name: tool_name.to_string(),
                        input,
                        output: out_text.map(Value::String),
                        attachments: tool_atts,
                        status,
                        started_at: p_start,
                        completed_at: p_end,
                    }),
                    p_end,
                );
            }
        }

        emitted_files
    }

    fn on_shell_message(
        &mut self,
        msg_id: &str,
        val: &Value,
        m_start: DateTime<Utc>,
        m_end: DateTime<Utc>,
    ) {
        let s_start = ts_from_opencode_ms(
            val.pointer("/time/created").and_then(Value::as_i64),
            m_start,
        );
        let s_end = ts_from_opencode_ms(
            val.pointer("/time/completed").and_then(Value::as_i64),
            m_end,
        )
        .max(s_start);

        let cmd = val
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let raw_status = val
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("completed");
        let exit_code = val.get("exit").and_then(Value::as_i64);
        let status = match raw_status {
            "error" | "failed" => ItemStatus::Failed,
            "running" | "pending" | "interrupted" | "cancelled" | "canceled" => {
                ItemStatus::Interrupted
            }
            _ if exit_code.is_some_and(|c| c != 0) => ItemStatus::Failed,
            _ => ItemStatus::Completed,
        };
        let desc = exit_code.map(|code| format!("user shell (exit {code})"));

        let mut out_text = val
            .get("output")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if out_text.as_ref().is_none_or(|s| s.trim().is_empty())
            && let Some(sh_id) = val
                .get("shellID")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            && let Some(sh_out) =
                read_contained_shell_log(self.cfg, self.project_id, sh_id, self.expected_uid)
        {
            out_text = Some(sh_out);
        }
        if let Some(ref ot) = out_text {
            extract_prs_from_text(ot, s_end, &mut self.pull_requests);
            self.collect_referenced_paths_from_text(ot);
        }

        self.ensure_turn_shell(msg_id, s_start);
        self.push_item(
            PendingTurnItem::Ready(CanonicalItem::CommandExecution {
                native_key: format!("shell-msg:{msg_id}"),
                command: cmd,
                description: desc,
                output: out_text,
                attachments: Vec::new(),
                status,
                started_at: s_start,
                completed_at: s_end,
            }),
            s_end,
        );
    }

    fn on_skill_message(
        &mut self,
        msg_id: &str,
        val: &Value,
        m_start: DateTime<Utc>,
        m_end: DateTime<Utc>,
    ) {
        let s_start = ts_from_opencode_ms(
            val.pointer("/time/created").and_then(Value::as_i64),
            m_start,
        );
        let s_end = m_end.max(s_start);
        let skill_name = val
            .get("name")
            .or_else(|| val.get("skill"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("skill");
        let text = val
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(skill_name);
        self.collect_referenced_paths_from_text(text);
        self.ensure_turn_shell(msg_id, s_start);
        self.push_item(
            PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                native_key: format!("skill:{msg_id}"),
                title: format!("Skill activated: {skill_name}"),
                message: text.to_string(),
                started_at: s_start,
                completed_at: s_end,
            }),
            s_end,
        );
    }

    fn finish(self, session_cost: f64) -> LoadedOpenCodeTurns {
        let final_cost = if self.total_cost > 0.0 {
            self.total_cost
        } else {
            session_cost
        };
        let non_empty_turns: Vec<RawOpenCodeTurn> = self
            .raw_turns
            .into_iter()
            .filter(|t| {
                !t.user_text.trim().is_empty()
                    || !t.user_attachments.is_empty()
                    || !t.items.is_empty()
            })
            .collect();
        LoadedOpenCodeTurns {
            raw_turns: non_empty_turns,
            inferred_model: self.current_model,
            inferred_agent: self.inferred_agent,
            inferred_cwd: self.inferred_cwd,
            total_cost: final_cost,
            latest_context_usage: self.latest_context_usage,
            referenced_paths: self.referenced_paths,
            pull_requests: self.pull_requests,
            claimed_children: self.claimed_children,
            revert_cutoff_ts: self.revert_cutoff_ts,
            warnings: self.warnings,
        }
    }
}

fn extract_opencode_tool_output(
    part_key: &str,
    state: &Value,
    warnings: &mut Vec<String>,
) -> (Option<String>, Vec<CanonicalAttachment>) {
    let mut text_parts: Vec<String> = Vec::new();
    let mut atts: Vec<CanonicalAttachment> = Vec::new();

    if let Some(arr) = state.get("content").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
            match itype {
                "text" => {
                    if let Some(t) = item.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        text_parts.push(t.to_string());
                    }
                }
                "file" | "image" => {
                    let slot = format!("tool:{part_key}:file:{idx}");
                    if let Some(att) = decode_opencode_inline_attachment(
                        slot,
                        item,
                        &format!("opencode-tool-output-{}", idx + 1),
                        warnings,
                    ) {
                        atts.push(att);
                    }
                }
                _ => {}
            }
        }
    } else if let Some(s) = state.get("content").and_then(Value::as_str)
        && !s.is_empty()
    {
        text_parts.push(s.to_string());
    }

    if text_parts.is_empty()
        && let Some(out_s) = state.get("output").and_then(Value::as_str)
        && !out_s.is_empty()
    {
        text_parts.push(out_s.to_string());
    }

    if let Some(err_val) = state.get("error")
        && !err_val.is_null()
    {
        let err_str = if let Some(s) = err_val.as_str() {
            s.to_string()
        } else if let Some(m) = err_val.get("message").and_then(Value::as_str) {
            m.to_string()
        } else {
            serde_json::to_string(err_val).unwrap_or_default()
        };
        if !err_str.trim().is_empty() && !text_parts.iter().any(|t| t.contains(&err_str)) {
            text_parts.push(err_str);
        }
    }

    let joined = text_parts.join("\n");
    let out_opt = (!joined.is_empty()).then_some(joined);
    (out_opt, atts)
}

fn build_edit_file_changes(
    part_key: &str,
    input: &Value,
    meta: &Value,
    status: ItemStatus,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
) -> Vec<PendingTurnItem> {
    if let Some(files_arr) = meta.get("files").and_then(Value::as_array)
        && !files_arr.is_empty()
    {
        let total = files_arr.len();
        return files_arr
            .iter()
            .enumerate()
            .map(|(idx, fobj)| {
                let fp = fobj
                    .get("file")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        input
                            .get("path")
                            .or_else(|| input.get("filePath"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("unknown")
                    .to_string();
                let op_raw = fobj.get("status").and_then(Value::as_str).unwrap_or("edit");
                let patch_s = fobj
                    .get("patch")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let key = if total == 1 {
                    part_key.to_string()
                } else {
                    format!("{part_key}:file:{idx}")
                };
                PendingTurnItem::Ready(CanonicalItem::FileChange {
                    native_key: key,
                    file_name: fp,
                    operation: map_file_change_op(op_raw),
                    diff_str: patch_s,
                    status,
                    started_at,
                    completed_at,
                })
            })
            .collect();
    }

    let path = meta
        .pointer("/filediff/file")
        .or_else(|| input.get("path"))
        .or_else(|| input.get("filePath"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();

    let diff_str = meta
        .pointer("/filediff/patch")
        .or_else(|| meta.get("diff"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            let old_s = input.get("oldString").and_then(Value::as_str).unwrap_or("");
            let new_s = input.get("newString").and_then(Value::as_str).unwrap_or("");
            synthesize_unified_diff(&path, old_s, new_s)
        });

    vec![PendingTurnItem::Ready(CanonicalItem::FileChange {
        native_key: part_key.to_string(),
        file_name: path,
        operation: "edit".to_string(),
        diff_str,
        status,
        started_at,
        completed_at,
    })]
}

fn synthesize_unified_diff(path: &str, old_s: &str, new_s: &str) -> String {
    if old_s.is_empty() && new_s.is_empty() {
        return String::new();
    }
    TextDiff::from_lines(old_s, new_s)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}"))
        .to_string()
}

fn format_added_content_diff(content: &str) -> String {
    if content.is_empty() {
        return String::new();
    }
    content
        .lines()
        .map(|l| format!("+{l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn normalize_todo_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "completed" | "done" => "completed".to_string(),
        "in_progress" | "in-progress" | "active" | "running" => "in_progress".to_string(),
        "cancelled" | "canceled" | "skipped" => "cancelled".to_string(),
        _ => "pending".to_string(),
    }
}

fn parse_opencode_tokens_obj(val: Option<&Value>, model: Option<&str>) -> Option<TokenUsage> {
    let v = val?;
    let obj = v.as_object()?;
    let input = obj.get("input").and_then(Value::as_u64).unwrap_or(0);
    let output = obj.get("output").and_then(Value::as_u64).unwrap_or(0);
    let reasoning = obj.get("reasoning").and_then(Value::as_u64).unwrap_or(0);
    let cache_read = v
        .pointer("/cache/read")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = v
        .pointer("/cache/write")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    if input == 0 && output == 0 && reasoning == 0 && cache_read == 0 && cache_write == 0 {
        return None;
    }

    let models = model
        .filter(|m| !m.is_empty())
        .map(|m| vec![m.to_string()])
        .unwrap_or_default();

    Some(TokenUsage {
        input_tokens: input,
        output_tokens: output,
        cached_input_tokens: cache_read,
        cache_creation_tokens: cache_write,
        reasoning_tokens: reasoning,
        max_context_tokens: infer_opencode_context_window(model),
        models,
    })
}

fn infer_opencode_context_window(model: Option<&str>) -> u64 {
    let m = model.unwrap_or("").to_ascii_lowercase();
    if m.contains("gemini") || m.contains("1m") {
        1_048_576
    } else if m.contains("gpt-5") || m.contains("codex") {
        258_400
    } else {
        DEFAULT_OPENCODE_MAX_CONTEXT
    }
}

fn add_token_usage(a: &TokenUsage, b: &TokenUsage) -> TokenUsage {
    let mut models = a.models.clone();
    for m in &b.models {
        if !models.contains(m) {
            models.push(m.clone());
        }
    }
    TokenUsage {
        input_tokens: a.input_tokens.saturating_add(b.input_tokens),
        output_tokens: a.output_tokens.saturating_add(b.output_tokens),
        cached_input_tokens: a.cached_input_tokens.saturating_add(b.cached_input_tokens),
        cache_creation_tokens: a
            .cache_creation_tokens
            .saturating_add(b.cache_creation_tokens),
        reasoning_tokens: a.reasoning_tokens.saturating_add(b.reasoning_tokens),
        max_context_tokens: a.max_context_tokens.max(b.max_context_tokens),
        models,
    }
}

fn parse_opencode_error_obj(err_obj: &Value) -> Option<(String, String, String, bool)> {
    if let Some(s) = err_obj.as_str() {
        let t = s.trim();
        if t.is_empty() {
            return None;
        }
        return Some((
            "Turn failed".to_string(),
            t.to_string(),
            "opencode_error".to_string(),
            false,
        ));
    }
    let obj = err_obj.as_object()?;
    let code = obj
        .get("type")
        .or_else(|| obj.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("opencode_error")
        .to_string();
    let msg = obj
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| err_obj.pointer("/data/message").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| serde_json::to_string(err_obj).unwrap_or_default());
    if msg.trim().is_empty() {
        return None;
    }
    let retryable = obj.get("retryAfterMs").is_some_and(|v| !v.is_null())
        || err_obj
            .pointer("/data/isRetryable")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || code.contains("rate-limit")
        || code.contains("transport");
    let title = if code == "aborted" || code == "MessageAbortedError" {
        "Turn interrupted".to_string()
    } else {
        "Turn failed".to_string()
    };
    Some((title, msg, code, retryable))
}

/// Converts `RawOpenCodeTurn` entries into finalized `CanonicalTurn` entries, resolving subagent
/// spawns and attaching any unclaimed child subagents of the parent session.
pub(crate) fn finalize_opencode_turns<F>(
    mut raw_turns: Vec<RawOpenCodeTurn>,
    default_selection: &ModelSelection,
    unclaimed_children: Vec<(String, DateTime<Utc>)>,
    mut build_subagent: F,
) -> Vec<CanonicalTurn>
where
    F: FnMut(SubagentSpawnRequest) -> crate::model::CanonicalSubagent,
{
    if !unclaimed_children.is_empty() && !raw_turns.is_empty() {
        for (cid, child_ts) in unclaimed_children {
            // Attach to the latest turn whose `started_at <= child_ts`, or the final turn.
            let target_idx = raw_turns
                .iter()
                .enumerate()
                .rev()
                .find(|(_, t)| t.started_at <= child_ts)
                .map(|(i, _)| i)
                .unwrap_or(raw_turns.len() - 1);
            let turn = &mut raw_turns[target_idx];
            turn.items
                .push(PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                    child_id: cid,
                    tool_use_id: None,
                    prompt_hint: None,
                    model_hint: None,
                    status_hint: ItemStatus::Completed,
                    ts: child_ts.max(turn.started_at),
                }));
        }
    }

    let mut out = Vec::with_capacity(raw_turns.len());
    for (idx, rt) in raw_turns.into_iter().enumerate() {
        let ordinal = (idx + 1) as u32;
        let mut completed_at = rt.completed_at.max(rt.started_at);
        let mut items = Vec::with_capacity(rt.items.len());
        for pi in rt.items {
            match pi {
                PendingTurnItem::Ready(ci) => items.push(ci),
                PendingTurnItem::SubagentSpawn(req) => {
                    let sa = build_subagent(req);
                    if sa.completed_at > completed_at {
                        completed_at = sa.completed_at;
                    }
                    items.push(CanonicalItem::Subagent(sa));
                }
            }
        }
        let sel = rt
            .model_selection
            .unwrap_or_else(|| default_selection.clone());
        out.push(CanonicalTurn {
            ordinal,
            native_turn_key: rt.turn_key,
            native_last_assistant_uuid: rt.last_assistant_id,
            user_message_id_key: rt.user_message_key,
            user_text: rt.user_text,
            user_attachments: rt.user_attachments,
            is_compact_summary: false,
            started_at: rt.started_at,
            completed_at,
            model_selection: sel,
            token_usage: rt.cumulative_usage,
            last_context_usage: rt.last_context_usage,
            items,
        });
    }
    out
}

pub(crate) fn resolve_opencode_project_and_worktree(
    session_dir: &Path,
    project_row: Option<&OpenCodeProjectRow>,
    fallback_home: &Path,
) -> (PathBuf, Option<PathBuf>, Option<String>, bool) {
    let valid_proj_wt = project_row
        .map(|p| p.worktree.as_path())
        .filter(|p| !p.as_os_str().is_empty() && *p != Path::new("/") && p.parent().is_some());
    let proj_name = project_row.and_then(|p| p.name.clone());

    let effective_session_dir =
        if !session_dir.as_os_str().is_empty() && session_dir != Path::new("/") {
            Some(session_dir.to_path_buf())
        } else {
            valid_proj_wt.map(Path::to_path_buf)
        };

    let Some(raw_cwd) = effective_session_dir else {
        return (
            fallback_home.join("unknown-workspace"),
            None,
            proj_name,
            true,
        );
    };

    if let Some(pwt) = valid_proj_wt {
        let pwt_canon = crate::claude::path_guard::canonicalize_clean(pwt)
            .unwrap_or_else(|_| pwt.to_path_buf());
        let cwd_canon = crate::claude::path_guard::canonicalize_clean(&raw_cwd)
            .unwrap_or_else(|_| raw_cwd.clone());
        if cwd_canon != pwt_canon {
            return (pwt_canon, Some(cwd_canon), proj_name, false);
        }
        return (pwt_canon, None, proj_name, false);
    }

    let (proj_root, wt) = crate::claude::jsonl::resolve_project_and_worktree(&raw_cwd);
    (proj_root, wt, proj_name, false)
}

pub(crate) fn resolve_opencode_runtime_mode(permission_raw: Option<&str>) -> RuntimeMode {
    let Some(raw) = permission_raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return RuntimeMode::ApprovalRequired;
    };
    let val = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
    map_opencode_permission_to_runtime_mode(Some(&val), true)
        .unwrap_or(RuntimeMode::ApprovalRequired)
}

pub(crate) fn default_opencode_model_name() -> &'static str {
    DEFAULT_OPENCODE_MODEL
}
