use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, TimeZone, Utc};
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::claude::path_guard::is_regular_non_symlink_file;
use crate::codex::CodexSourceConfig;
use crate::codex::artifacts::{
    decode_data_image_url, is_real_codex_model, load_contained_local_image,
};
use crate::model::{
    CanonicalAttachment, CanonicalItem, CanonicalSubagent, CanonicalTurn, EntrypointKind,
    ItemStatus, ModelSelection, PullRequestRef, TodoStep,
};

#[derive(Debug, Clone)]
pub(crate) struct StateThreadMeta {
    pub id: String,
    pub rollout_path: Option<PathBuf>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub source: String,
    pub cwd: PathBuf,
    pub auto_title: String,
    pub explicit_name: Option<String>,
    pub sandbox_policy: String,
    pub approval_mode: String,
    pub git_branch: Option<String>,
    pub first_user_message: String,
    pub agent_nickname: Option<String>,
    pub agent_role: Option<String>,
    pub agent_path: Option<String>,
    pub model: Option<String>,
    pub reasoning_effort: Option<String>,
    pub originator: Option<String>,
    pub attached_thread_parent_id: Option<String>,
    pub subagent_parent_from_source: Option<String>,
    pub is_subagent: bool,
}

#[derive(Debug, Default)]
pub(crate) struct CodexStateIndex {
    pub threads: HashMap<String, StateThreadMeta>,
    pub children_by_parent: HashMap<String, Vec<String>>,
    pub parent_by_child: HashMap<String, String>,
    pub all_child_ids: HashSet<String>,
    pub top_level_thread_ids: HashSet<String>,
    pub external_mirror_ids: HashSet<String>,
    pub history_turn_counts: HashMap<String, (usize, bool)>,
}

/// Authoritative parenting guard preventing sibling `interacted` pings or history-only threads
/// from claiming top-level sessions or subagents owned by another parent (H1).
pub(crate) struct SubagentParentPolicy<'a> {
    pub current_parent_id: &'a str,
    pub known_children_for_parent: &'a [String],
    pub parent_by_child: &'a HashMap<String, String>,
    pub top_level_thread_ids: &'a HashSet<String>,
}

impl<'a> SubagentParentPolicy<'a> {
    pub fn can_claim_child(&self, child_id: &str, is_explicit_spawn: bool) -> bool {
        if child_id.is_empty() || child_id == self.current_parent_id {
            return false;
        }
        if let Some(recorded_parent) = self.parent_by_child.get(child_id) {
            return recorded_parent == self.current_parent_id;
        }
        if self.top_level_thread_ids.contains(child_id) {
            return false;
        }
        is_explicit_spawn
    }
}

pub(crate) fn load_external_mirror_ids(cfg: &CodexSourceConfig) -> HashSet<String> {
    let mut out = HashSet::new();
    let p = cfg.external_imports_path();
    if is_regular_non_symlink_file(&p)
        && let Ok(raw) = fs::read_to_string(&p)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(records) = val.get("records").and_then(Value::as_array)
    {
        for rec in records {
            if let Some(tid) = rec.get("imported_thread_id").and_then(Value::as_str)
                && !tid.trim().is_empty()
            {
                out.insert(tid.trim().to_string());
            }
        }
    }
    out
}

pub(crate) fn parse_subagent_source_field(
    source_raw: &str,
) -> (bool, Option<String>, Option<String>, Option<String>) {
    let trimmed = source_raw.trim();
    if !trimmed.starts_with('{') {
        return (false, None, None, None);
    }
    let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
        return (false, None, None, None);
    };
    parse_subagent_source_value(&v)
}

pub(crate) fn parse_subagent_source_value(
    v: &Value,
) -> (bool, Option<String>, Option<String>, Option<String>) {
    let Some(sa) = v.get("subagent") else {
        return (false, None, None, None);
    };
    if let Some(kind_str) = sa.as_str() {
        return (true, None, None, Some(kind_str.to_string()));
    }
    if let Some(ts) = sa.get("thread_spawn") {
        let parent = ts
            .get("parent_thread_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned);
        let nick = ts
            .get("agent_nickname")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned);
        let role = ts
            .get("agent_role")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned);
        return (true, parent, nick, role);
    }
    if let Some(other) = sa.get("other").and_then(Value::as_str) {
        return (true, None, None, Some(other.to_string()));
    }
    (true, None, None, None)
}

pub(crate) fn classify_codex_entrypoint(
    originator: Option<&str>,
    source: &str,
    first_user_prompt: &str,
) -> EntrypointKind {
    if originator.is_some_and(|o| o.trim().eq_ignore_ascii_case("t3 code"))
        || first_user_prompt
            .trim_start()
            .starts_with("[T3 Code: the agent in T3 thread \"")
    {
        return EntrypointKind::T3Code;
    }
    let orig_norm = originator.map(str::trim).filter(|s| !s.is_empty());
    match (orig_norm, source.trim()) {
        (Some("codex_cli_rs" | "codex-tui"), _) | (None, "cli") => EntrypointKind::Cli,
        (Some("codex_exec"), _) | (None, "exec") => EntrypointKind::SdkCli,
        (Some(other), _) => EntrypointKind::Other(other.to_ascii_lowercase().replace(' ', "-")),
        (None, s) if !s.is_empty() && !s.starts_with('{') => {
            EntrypointKind::Other(s.to_ascii_lowercase())
        }
        _ => EntrypointKind::Unknown,
    }
}

pub(crate) fn is_external_mirror_prompt(text: &str) -> bool {
    text.trim_start().starts_with("<EXTERNAL SESSION IMPORTED>")
}

pub(crate) fn ts_from_epoch_opt(sec: Option<i64>, ms: Option<i64>) -> Option<DateTime<Utc>> {
    if let Some(m) = ms
        && m > 0
        && let Some(dt) = Utc.timestamp_millis_opt(m).single()
    {
        return Some(dt);
    }
    if let Some(s) = sec
        && s > 0
    {
        if s > 10_000_000_000 {
            if let Some(dt) = Utc.timestamp_millis_opt(s).single() {
                return Some(dt);
            }
        } else if let Some(dt) = Utc.timestamp_opt(s, 0).single() {
            return Some(dt);
        }
    }
    None
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut out = HashSet::new();
    let sql = format!("PRAGMA table_info({table})");
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    for col in rows {
        out.insert(col?);
    }
    Ok(out)
}

/// Loads `state_*.sqlite` and `thread_history_*.sqlite` summary metadata.
/// Fails closed with an explicit error if a database file exists on disk (`state_*.sqlite` or
/// `thread_history_*.sqlite`) but is locked, unreadable, or corrupt (M6 / L17).
pub(crate) fn load_codex_state_index(cfg: &CodexSourceConfig) -> Result<CodexStateIndex> {
    let mut idx = CodexStateIndex {
        external_mirror_ids: load_external_mirror_ids(cfg),
        ..Default::default()
    };

    // 1. Load newest `state_*.sqlite` if present on disk.
    if let Some(state_path) = cfg.versioned_sqlite_paths("state").into_iter().next() {
        let conn = CodexSourceConfig::open_sqlite_ro_checked(&state_path)?;
        let cols = table_columns(&conn, "threads")
            .with_context(|| format!("reading schema of {}", state_path.display()))?;
        if cols.contains("id") && cols.contains("cwd") {
            let col_or_null = |name: &str| -> String {
                if cols.contains(name) {
                    name.to_string()
                } else {
                    format!("NULL AS {name}")
                }
            };
            let sql = format!(
                "SELECT id, {}, {}, {}, {}, {}, {}, cwd, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
                 FROM threads",
                col_or_null("rollout_path"),
                col_or_null("created_at"),
                col_or_null("updated_at"),
                col_or_null("created_at_ms"),
                col_or_null("updated_at_ms"),
                col_or_null("source"),
                col_or_null("title"),
                col_or_null("name"),
                col_or_null("sandbox_policy"),
                col_or_null("approval_mode"),
                col_or_null("git_branch"),
                col_or_null("first_user_message"),
                col_or_null("agent_nickname"),
                col_or_null("agent_role"),
                col_or_null("agent_path"),
                col_or_null("model"),
                col_or_null("reasoning_effort"),
                col_or_null("originator"),
                col_or_null("attached_thread_parent_id"),
            );

            let mut stmt = conn
                .prepare(&sql)
                .with_context(|| format!("preparing threads query on {}", state_path.display()))?;
            let rows = stmt
                .query_map([], decode_state_thread_row)
                .with_context(|| format!("querying threads on {}", state_path.display()))?;
            for row in rows {
                let meta = row
                    .with_context(|| format!("decoding thread row in {}", state_path.display()))?;
                if let Some(ref parent) = meta
                    .subagent_parent_from_source
                    .clone()
                    .or_else(|| meta.attached_thread_parent_id.clone())
                {
                    idx.all_child_ids.insert(meta.id.clone());
                    idx.parent_by_child.insert(meta.id.clone(), parent.clone());
                    let list = idx.children_by_parent.entry(parent.clone()).or_default();
                    if !list.contains(&meta.id) {
                        list.push(meta.id.clone());
                    }
                } else if meta.is_subagent {
                    idx.all_child_ids.insert(meta.id.clone());
                }
                if is_external_mirror_prompt(&meta.first_user_message) {
                    idx.external_mirror_ids.insert(meta.id.clone());
                }
                idx.threads.insert(meta.id.clone(), meta);
            }

            if !table_columns(&conn, "thread_spawn_edges")?.is_empty() {
                let mut stmt = conn
                    .prepare(
                        "SELECT parent_thread_id, child_thread_id
                         FROM thread_spawn_edges
                         ORDER BY rowid ASC",
                    )
                    .with_context(|| {
                        format!(
                            "preparing thread_spawn_edges query on {}",
                            state_path.display()
                        )
                    })?;
                let rows = stmt
                    .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                    .with_context(|| {
                        format!("querying thread_spawn_edges on {}", state_path.display())
                    })?;
                for row in rows {
                    let (parent_id, child_id) = row.with_context(|| {
                        format!(
                            "decoding thread_spawn_edges row in {}",
                            state_path.display()
                        )
                    })?;
                    idx.all_child_ids.insert(child_id.clone());
                    // `thread_spawn_edges` (`child_thread_id PRIMARY KEY`) is Codex's authoritative
                    // parent->child edge table.
                    idx.parent_by_child
                        .insert(child_id.clone(), parent_id.clone());
                    if let Some(m) = idx.threads.get_mut(&child_id) {
                        m.is_subagent = true;
                    }
                    let list = idx.children_by_parent.entry(parent_id).or_default();
                    if !list.contains(&child_id) {
                        list.push(child_id);
                    }
                }
            }
        }
    }

    for (tid, meta) in &idx.threads {
        if !meta.is_subagent && !idx.all_child_ids.contains(tid) {
            idx.top_level_thread_ids.insert(tid.clone());
        }
    }

    // 2. Summarize turn counts & external-mirror turn IDs from newest `thread_history_*.sqlite`.
    if let Some(th_path) = cfg
        .versioned_sqlite_paths("thread_history")
        .into_iter()
        .next()
    {
        let conn = CodexSourceConfig::open_sqlite_ro_checked(&th_path)?;
        if !table_columns(&conn, "thread_turns")?.is_empty() {
            let mut stmt = conn
                .prepare(
                    "SELECT thread_id,
                            COUNT(*),
                            SUM(CASE WHEN turn_id LIKE 'external-import-turn-%' THEN 1 ELSE 0 END)
                     FROM thread_turns
                     GROUP BY thread_id",
                )
                .with_context(|| {
                    format!("preparing thread_turns summary on {}", th_path.display())
                })?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?.max(0) as usize,
                        r.get::<_, i64>(2)?.max(0) > 0,
                    ))
                })
                .with_context(|| format!("querying thread_turns on {}", th_path.display()))?;
            for row in rows {
                let (tid, cnt, has_ext_turn) = row.with_context(|| {
                    format!("decoding thread_turns summary in {}", th_path.display())
                })?;
                if has_ext_turn {
                    idx.external_mirror_ids.insert(tid.clone());
                }
                idx.history_turn_counts.insert(tid, (cnt, has_ext_turn));
            }
        }
    }

    Ok(idx)
}

fn decode_state_thread_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<StateThreadMeta> {
    let id: String = r.get(0)?;
    let rollout_s: Option<String> = r.get(1)?;
    let created_s: Option<i64> = r.get(2)?;
    let updated_s: Option<i64> = r.get(3)?;
    let created_ms: Option<i64> = r.get(4)?;
    let updated_ms: Option<i64> = r.get(5)?;
    let source: String = r.get::<_, Option<String>>(6)?.unwrap_or_default();
    let cwd_s: String = r.get::<_, Option<String>>(7)?.unwrap_or_default();
    let auto_title: String = r.get::<_, Option<String>>(8)?.unwrap_or_default();
    let explicit_name: Option<String> = r
        .get::<_, Option<String>>(9)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let sandbox_policy: String = r.get::<_, Option<String>>(10)?.unwrap_or_default();
    let approval_mode: String = r.get::<_, Option<String>>(11)?.unwrap_or_default();
    let git_branch: Option<String> = r
        .get::<_, Option<String>>(12)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let first_user_message: String = r.get::<_, Option<String>>(13)?.unwrap_or_default();
    let agent_nickname: Option<String> = r
        .get::<_, Option<String>>(14)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let agent_role: Option<String> = r
        .get::<_, Option<String>>(15)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let agent_path: Option<String> = r
        .get::<_, Option<String>>(16)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let model: Option<String> = r
        .get::<_, Option<String>>(17)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let reasoning_effort: Option<String> = r
        .get::<_, Option<String>>(18)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let originator: Option<String> = r
        .get::<_, Option<String>>(19)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let attached_thread_parent_id: Option<String> = r
        .get::<_, Option<String>>(20)?
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let (is_sa_src, parent_from_src, nick_src, role_src) = parse_subagent_source_field(&source);
    let created_at =
        ts_from_epoch_opt(created_s, created_ms).unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    let updated_at = ts_from_epoch_opt(updated_s, updated_ms).unwrap_or(created_at);
    let rollout_path = rollout_s
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let is_subagent = is_sa_src || attached_thread_parent_id.is_some();

    Ok(StateThreadMeta {
        id,
        rollout_path,
        created_at,
        updated_at,
        source,
        cwd: PathBuf::from(cwd_s),
        auto_title,
        explicit_name,
        sandbox_policy,
        approval_mode,
        git_branch,
        first_user_message,
        agent_nickname: agent_nickname.or(nick_src),
        agent_role: agent_role.or(role_src),
        agent_path,
        model,
        reasoning_effort,
        originator,
        attached_thread_parent_id,
        subagent_parent_from_source: parent_from_src,
        is_subagent,
    })
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentSpawnRequest {
    pub child_id: String,
    pub tool_use_id: Option<String>,
    pub prompt_hint: Option<String>,
    pub model_hint: Option<String>,
    pub status_hint: ItemStatus,
    pub ts: DateTime<Utc>,
}

pub(crate) struct ItemConversionOutput {
    pub user_prompt: Option<(String, String, Vec<CanonicalAttachment>)>,
    pub items: Vec<PendingTurnItem>,
    pub referenced_paths: Vec<PathBuf>,
    pub pull_requests: Vec<PullRequestRef>,
    pub inferred_cwd: Option<PathBuf>,
    pub inferred_model: Option<String>,
}

#[derive(Clone)]
pub(crate) enum PendingTurnItem {
    Ready(CanonicalItem),
    SubagentSpawn(SubagentSpawnRequest),
}

impl PendingTurnItem {
    /// Returns `(id_key, semantic_content_signature)` where `semantic_content_signature` is
    /// strictly independent of `native_key` (and normalizes `FileChange` paths relative to `cwd`
    /// plus strips `@@ ... @@` hunk numbers) so hybrid merges between classic `.jsonl` (`call-1`,
    /// relative `apply_patch` with bare `@@`) and `thread_history_*.sqlite` (`item-2`, absolute
    /// path with numbered `@@ -1,3 +1,3 @@` hunks) never duplicate identical items!
    pub(crate) fn dedup_signature(&self, cwd: Option<&Path>) -> (String, String) {
        match self {
            Self::Ready(ci) => match ci {
                CanonicalItem::Reasoning {
                    native_key, text, ..
                } => (format!("rsn:{native_key}"), format!("rsn-sig:{text}")),
                CanonicalItem::AssistantMessage {
                    native_key, text, ..
                } => (format!("asst:{native_key}"), format!("asst-sig:{text}")),
                CanonicalItem::SteeringUserMessage {
                    native_key, text, ..
                } => (format!("steer:{native_key}"), format!("steer-sig:{text}")),
                CanonicalItem::CommandExecution {
                    native_key,
                    command,
                    ..
                } => (
                    format!("cmd:{native_key}"),
                    format!("cmd-sig:{}", command.trim()),
                ),
                CanonicalItem::FileChange {
                    native_key,
                    file_name,
                    operation,
                    diff_str,
                    ..
                } => {
                    let norm_path = normalize_file_change_path(file_name, cwd);
                    let norm_diff = normalize_diff_for_op(operation, diff_str);
                    (
                        format!("fc:{native_key}"),
                        format!("fc-sig:{operation}:{norm_path}:{norm_diff}"),
                    )
                }
                CanonicalItem::WebSearch {
                    native_key,
                    tool_name,
                    input,
                    ..
                } => (
                    format!("ws:{native_key}"),
                    format!(
                        "ws-sig:{tool_name}:{}",
                        serde_json::to_string(input).unwrap_or_default()
                    ),
                ),
                CanonicalItem::DynamicTool {
                    native_key,
                    tool_name,
                    input,
                    ..
                } => (
                    format!("dyn:{native_key}"),
                    format!(
                        "dyn-sig:{tool_name}:{}",
                        serde_json::to_string(input).unwrap_or_default()
                    ),
                ),
                CanonicalItem::TodoList {
                    native_key, steps, ..
                } => (
                    format!("todo:{native_key}"),
                    format!(
                        "todo-sig:{}",
                        serde_json::to_string(steps).unwrap_or_default()
                    ),
                ),
                CanonicalItem::ProposedPlan {
                    native_key,
                    markdown,
                    ..
                } => (format!("plan:{native_key}"), format!("plan-sig:{markdown}")),
                CanonicalItem::UserInputRequest {
                    native_key,
                    questions,
                    ..
                } => (
                    format!("uin:{native_key}"),
                    format!(
                        "uin-sig:{}",
                        serde_json::to_string(questions).unwrap_or_default()
                    ),
                ),
                CanonicalItem::Subagent(sa) => (
                    format!("sa:{}", sa.native_agent_id),
                    format!("sa-sig:{}", sa.native_agent_id),
                ),
                CanonicalItem::Compaction { native_key, .. } => {
                    (format!("cmp:{native_key}"), "cmp-sig".to_string())
                }
                CanonicalItem::Error {
                    native_key,
                    message,
                    ..
                } => (format!("err:{native_key}"), format!("err-sig:{message}")),
                CanonicalItem::SystemNotice {
                    native_key,
                    message,
                    ..
                } => (format!("sys:{native_key}"), format!("sys-sig:{message}")),
            },
            Self::SubagentSpawn(req) => (
                format!("sa:{}", req.child_id),
                format!("sa-sig:{}", req.child_id),
            ),
        }
    }
}

/// Shared structured item converter used for BOTH `thread_history_*.sqlite` (`thread_items.item_json`)
/// and rollout `.jsonl` (`event_msg.item_completed.item`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_structured_codex_item(
    cfg: &CodexSourceConfig,
    item_type_hint: &str,
    item_id_fallback: &str,
    val: &Value,
    started_at: DateTime<Utc>,
    completed_at: DateTime<Utc>,
    policy: &SubagentParentPolicy<'_>,
    already_claimed_children: &mut HashSet<String>,
    expected_uid: Option<u32>,
) -> ItemConversionOutput {
    let mut out = ItemConversionOutput {
        user_prompt: None,
        items: Vec::new(),
        referenced_paths: Vec::new(),
        pull_requests: Vec::new(),
        inferred_cwd: None,
        inferred_model: None,
    };

    let raw_type = val
        .get("type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(item_type_hint);
    let item_id = val
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(item_id_fallback);

    match raw_type {
        "userMessage" | "UserMessage" => {
            let mut text_parts: Vec<String> = Vec::new();
            let mut attachments: Vec<CanonicalAttachment> = Vec::new();
            if let Some(arr) = val.get("content").and_then(Value::as_array) {
                for (c_idx, part) in arr.iter().enumerate() {
                    let ptype = part
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    match ptype.as_str() {
                        "text" | "input_text" => {
                            if let Some(t) = part.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                text_parts.push(t.to_string());
                            }
                        }
                        "image" | "input_image" => {
                            let url = part
                                .get("url")
                                .or_else(|| part.get("image_url"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let slot_key = format!("user:{item_id}:img:{c_idx}");
                            if let Some(att) = decode_data_image_url(
                                slot_key,
                                url,
                                &format!("codex-image-{}", c_idx + 1),
                            ) {
                                attachments.push(att);
                            } else if !url.is_empty() {
                                text_parts.push(format!("[Image: {url}]"));
                            }
                        }
                        "localimage" | "local_image" => {
                            if let Some(p) = part.get("path").and_then(Value::as_str) {
                                let pb = PathBuf::from(p);
                                out.referenced_paths.push(pb);
                                let slot_key = format!("user:{item_id}:localimg:{c_idx}");
                                if let Some(att) =
                                    load_contained_local_image(cfg, slot_key, p, expected_uid)
                                {
                                    attachments.push(att);
                                } else {
                                    text_parts.push(format!("[Local image: {p}]"));
                                }
                            }
                        }
                        "mention" | "file" | "skill" => {
                            if let Some(p) = part
                                .get("path")
                                .or_else(|| part.get("name"))
                                .and_then(Value::as_str)
                            {
                                out.referenced_paths.push(PathBuf::from(p));
                            }
                        }
                        _ => {
                            if let Some(t) = part.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                text_parts.push(t.to_string());
                            }
                        }
                    }
                }
            } else if let Some(t) = val.get("text").and_then(Value::as_str) {
                text_parts.push(t.to_string());
            }

            let joined = text_parts.join("\n");
            collect_codex_attachment_paths_from_text(
                &joined,
                &cfg.codex_home,
                &mut out.referenced_paths,
            );
            out.user_prompt = Some((item_id.to_string(), joined, attachments));
        }
        "agentMessage" | "AgentMessage" => {
            let text = if let Some(t) = val.get("text").and_then(Value::as_str) {
                t.to_string()
            } else if let Some(arr) = val.get("content").and_then(Value::as_array) {
                arr.iter()
                    .filter_map(|c| c.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                String::new()
            };
            if !text.trim().is_empty() {
                extract_prs_from_text(&text, completed_at, &mut out.pull_requests);
                collect_codex_attachment_paths_from_text(
                    &text,
                    &cfg.codex_home,
                    &mut out.referenced_paths,
                );
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::AssistantMessage {
                        native_key: item_id.to_string(),
                        text,
                        attachments: Vec::new(),
                        started_at,
                        completed_at,
                    }));
            }
        }
        "commandExecution" | "CommandExecution" => {
            let command = extract_command_string(val.get("command"));
            let cwd_opt = val
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(c) = cwd_opt {
                out.inferred_cwd = Some(PathBuf::from(c));
            }
            let output = val
                .get("aggregatedOutput")
                .or_else(|| val.get("aggregated_output"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let exit_code = val
                .get("exitCode")
                .or_else(|| val.get("exit_code"))
                .and_then(Value::as_i64);
            let raw_status = val
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("completed");
            let status = match raw_status {
                "failed" => ItemStatus::Failed,
                "declined" | "interrupted" | "inProgress" | "in_progress" => {
                    ItemStatus::Interrupted
                }
                _ if exit_code.is_some_and(|c| c != 0) => ItemStatus::Failed,
                _ => ItemStatus::Completed,
            };
            if let Some(ref o) = output {
                extract_prs_from_text(o, completed_at, &mut out.pull_requests);
            }
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::CommandExecution {
                    native_key: item_id.to_string(),
                    command,
                    description: cwd_opt.map(|cwd| format!("cwd: {cwd}")),
                    output,
                    attachments: Vec::new(),
                    status,
                    started_at,
                    completed_at,
                }));
        }
        "reasoning" | "Reasoning" => {
            let mut parts: Vec<String> = Vec::new();
            for key in ["summary", "summary_text", "content", "raw_content"] {
                if let Some(arr) = val.get(key).and_then(Value::as_array) {
                    for el in arr {
                        if let Some(s) = el.as_str() {
                            if !s.trim().is_empty() {
                                parts.push(s.to_string());
                            }
                        } else if let Some(s) = el.get("text").and_then(Value::as_str)
                            && !s.trim().is_empty()
                        {
                            parts.push(s.to_string());
                        }
                    }
                } else if let Some(s) = val.get(key).and_then(Value::as_str)
                    && !s.trim().is_empty()
                {
                    parts.push(s.to_string());
                }
            }
            let text = parts.join("\n\n");
            if !text.trim().is_empty() {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::Reasoning {
                        native_key: item_id.to_string(),
                        text,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "fileChange" | "FileChange" => {
            let status = parse_item_status(val.get("status").and_then(Value::as_str));
            if let Some(arr) = val.get("changes").and_then(Value::as_array) {
                for (f_idx, ch) in arr.iter().enumerate() {
                    let raw_path = ch.get("path").and_then(Value::as_str).unwrap_or("unknown");
                    let path = extract_move_dest_path(ch).unwrap_or(raw_path).to_string();
                    let kind_raw = ch
                        .get("kind")
                        .and_then(|k| k.as_str().or_else(|| k.get("type").and_then(Value::as_str)))
                        .unwrap_or("update");
                    let operation = map_file_change_op(kind_raw);
                    let diff_str = ch
                        .get("diff")
                        .or_else(|| ch.get("unified_diff"))
                        .or_else(|| ch.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let key = if arr.len() == 1 {
                        item_id.to_string()
                    } else {
                        format!("{item_id}:file:{f_idx}")
                    };
                    out.items
                        .push(PendingTurnItem::Ready(CanonicalItem::FileChange {
                            native_key: key,
                            file_name: path,
                            operation,
                            diff_str,
                            status,
                            started_at,
                            completed_at,
                        }));
                }
            } else if let Some(map) = val.get("changes").and_then(Value::as_object) {
                let mut sorted: BTreeMap<&str, &Value> = BTreeMap::new();
                for (k, v) in map {
                    sorted.insert(k.as_str(), v);
                }
                let total = sorted.len();
                for (f_idx, (raw_path, ch)) in sorted.into_iter().enumerate() {
                    let path = extract_move_dest_path(ch).unwrap_or(raw_path).to_string();
                    let kind_raw = ch
                        .get("kind")
                        .and_then(|k| k.as_str().or_else(|| k.get("type").and_then(Value::as_str)))
                        .or_else(|| ch.get("type").and_then(Value::as_str))
                        .unwrap_or("update");
                    let operation = map_file_change_op(kind_raw);
                    let diff_str = ch
                        .get("unified_diff")
                        .or_else(|| ch.get("diff"))
                        .or_else(|| ch.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let key = if total == 1 {
                        item_id.to_string()
                    } else {
                        format!("{item_id}:file:{f_idx}")
                    };
                    out.items
                        .push(PendingTurnItem::Ready(CanonicalItem::FileChange {
                            native_key: key,
                            file_name: path,
                            operation,
                            diff_str,
                            status,
                            started_at,
                            completed_at,
                        }));
                }
            }
        }
        "mcpToolCall" | "McpToolCall" => {
            let server = val.get("server").and_then(Value::as_str).unwrap_or("mcp");
            let tool = val.get("tool").and_then(Value::as_str).unwrap_or("tool");
            let input = val.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let has_err = val.get("error").is_some_and(|e| !e.is_null());
            let mut status = parse_item_status(val.get("status").and_then(Value::as_str));
            if has_err {
                status = ItemStatus::Failed;
            }
            let output = if has_err {
                val.get("error").cloned()
            } else {
                val.get("result").cloned()
            };
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: item_id.to_string(),
                    tool_name: format!("mcp__{server}__{tool}"),
                    input,
                    output,
                    attachments: Vec::new(),
                    status,
                    started_at,
                    completed_at,
                }));
        }
        "webSearch" | "WebSearch" => {
            let query = val.get("query").and_then(Value::as_str).unwrap_or("");
            let input = json!({
                "query": query,
                "action": val.get("action").cloned().unwrap_or(Value::Null),
            });
            let output = val.get("results").cloned();
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::WebSearch {
                    native_key: item_id.to_string(),
                    tool_name: "web_search".to_string(),
                    input,
                    output,
                    attachments: Vec::new(),
                    status: ItemStatus::Completed,
                    started_at,
                    completed_at,
                }));
        }
        "plan" | "Plan" | "proposedPlan" | "ProposedPlan" => {
            let md = val
                .get("text")
                .or_else(|| val.get("markdown"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if !md.trim().is_empty() {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::ProposedPlan {
                        native_key: item_id.to_string(),
                        markdown: md,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "todoList" | "TodoList" | "planUpdate" | "PlanUpdate" => {
            let steps = extract_todo_steps(val);
            if !steps.is_empty() {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::TodoList {
                        native_key: item_id.to_string(),
                        steps,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "collabAgentToolCall" | "CollabAgentToolCall" => {
            let tool = val.get("tool").and_then(Value::as_str).unwrap_or("collab");
            let status = parse_item_status(val.get("status").and_then(Value::as_str));
            let prompt_hint = val
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned);
            let model_hint = val
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| is_real_codex_model(s))
                .map(|s| s.trim().to_string());
            if let Some(ref m) = model_hint {
                out.inferred_model = Some(m.clone());
            }

            let mut candidate_ids: Vec<String> = Vec::new();
            if let Some(arr) = val.get("receiverThreadIds").and_then(Value::as_array) {
                for id_v in arr.iter().filter_map(Value::as_str) {
                    if !id_v.is_empty() && !candidate_ids.contains(&id_v.to_string()) {
                        candidate_ids.push(id_v.to_string());
                    }
                }
            }
            if let Some(states) = val.get("agentsStates").and_then(Value::as_object) {
                for k in states.keys() {
                    if !k.is_empty() && !candidate_ids.contains(k) {
                        candidate_ids.push(k.clone());
                    }
                }
            }

            let is_spawn = tool == "spawnAgent" || tool == "spawn_agent";
            let mut spawned_any = false;
            if is_spawn {
                for cid in &candidate_ids {
                    if policy.can_claim_child(cid, true)
                        && already_claimed_children.insert(cid.clone())
                    {
                        spawned_any = true;
                        out.items
                            .push(PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                                child_id: cid.clone(),
                                tool_use_id: Some(item_id.to_string()),
                                prompt_hint: prompt_hint.clone(),
                                model_hint: model_hint.clone(),
                                status_hint: status,
                                ts: started_at,
                            }));
                    }
                }
                if !spawned_any
                    && let Some(next_unclaimed) = policy
                        .known_children_for_parent
                        .iter()
                        .find(|cid| {
                            !already_claimed_children.contains(*cid)
                                && policy.can_claim_child(cid, true)
                        })
                        .cloned()
                {
                    already_claimed_children.insert(next_unclaimed.clone());
                    spawned_any = true;
                    out.items
                        .push(PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                            child_id: next_unclaimed,
                            tool_use_id: Some(item_id.to_string()),
                            prompt_hint,
                            model_hint,
                            status_hint: status,
                            ts: started_at,
                        }));
                }
            }

            if !spawned_any {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: item_id.to_string(),
                        tool_name: format!("collab_{tool}"),
                        input: json!({
                            "receiverThreadIds": candidate_ids,
                            "prompt": val.get("prompt").cloned().unwrap_or(Value::Null),
                        }),
                        output: val.get("agentsStates").cloned(),
                        attachments: Vec::new(),
                        status,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "subAgentActivity" | "SubAgentActivity" => {
            let cid = val
                .get("agentThreadId")
                .or_else(|| val.get("agent_thread_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let kind = val.get("kind").and_then(Value::as_str).unwrap_or("started");
            let agent_path = val
                .get("agentPath")
                .or_else(|| val.get("agent_path"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let model_hint = val
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| is_real_codex_model(s))
                .map(|s| s.trim().to_string());
            if let Some(ref m) = model_hint {
                out.inferred_model = Some(m.clone());
            }
            let status_hint = if kind == "interrupted" || kind == "failed" {
                ItemStatus::Interrupted
            } else {
                ItemStatus::Completed
            };
            let is_explicit_spawn = kind == "started";
            if policy.can_claim_child(cid, is_explicit_spawn) {
                if already_claimed_children.insert(cid.to_string()) {
                    out.items
                        .push(PendingTurnItem::SubagentSpawn(SubagentSpawnRequest {
                            child_id: cid.to_string(),
                            tool_use_id: Some(item_id.to_string()),
                            prompt_hint: None,
                            model_hint,
                            status_hint,
                            ts: started_at,
                        }));
                }
            } else if !already_claimed_children.contains(cid) {
                // H1: Non-child activity (e.g. sibling / `/root` `interacted` ping or another
                // thread's agent) renders as a plain activity item instead of hijacking the thread!
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: item_id.to_string(),
                        tool_name: "subagent_activity".to_string(),
                        input: json!({
                            "kind": kind,
                            "agentThreadId": cid,
                            "agentPath": agent_path,
                        }),
                        output: None,
                        attachments: Vec::new(),
                        status: status_hint,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "imageView" | "ImageView" => {
            let path = val.get("path").and_then(Value::as_str).unwrap_or("");
            if !path.is_empty() {
                out.referenced_paths.push(PathBuf::from(path));
            }
            let mut atts = Vec::new();
            if !path.is_empty()
                && let Some(att) = load_contained_local_image(
                    cfg,
                    format!("imgview:{item_id}"),
                    path,
                    expected_uid,
                )
            {
                atts.push(att);
            }
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: item_id.to_string(),
                    tool_name: "view_image".to_string(),
                    input: json!({ "path": path }),
                    output: None,
                    attachments: atts,
                    status: ItemStatus::Completed,
                    started_at,
                    completed_at,
                }));
        }
        "dynamicToolCall" | "DynamicToolCall" => {
            let ns = val.get("namespace").and_then(Value::as_str).unwrap_or("");
            let tool = val.get("tool").and_then(Value::as_str).unwrap_or("tool");
            let args = val.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let mut status = parse_item_status(val.get("status").and_then(Value::as_str));
            if val.get("success").and_then(Value::as_bool) == Some(false) {
                status = ItemStatus::Failed;
            }
            let output = val.get("contentItems").cloned();
            if matches!(
                tool,
                "request_user_input" | "request_user_input_async" | "ask_user_question"
            ) {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::UserInputRequest {
                        native_key: item_id.to_string(),
                        questions: args
                            .get("questions")
                            .cloned()
                            .unwrap_or_else(|| args.clone()),
                        answer: output,
                        started_at,
                        completed_at,
                    }));
            } else {
                let full_name = if ns.is_empty() || ns == "functions" {
                    tool.to_string()
                } else {
                    format!("{ns}__{tool}")
                };
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: item_id.to_string(),
                        tool_name: full_name,
                        input: args,
                        output,
                        attachments: Vec::new(),
                        status,
                        started_at,
                        completed_at,
                    }));
            }
        }
        "contextCompaction" | "ContextCompaction" => {
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::Compaction {
                    native_key: item_id.to_string(),
                    before_tokens: val.get("beforeTokens").and_then(Value::as_u64),
                    after_tokens: val.get("afterTokens").and_then(Value::as_u64),
                    started_at,
                    completed_at,
                }));
        }
        "enteredReviewMode" | "EnteredReviewMode" => {
            let msg = val
                .get("review")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Entered code review mode.")
                .to_string();
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                    native_key: item_id.to_string(),
                    title: "Entered review mode".to_string(),
                    message: msg,
                    started_at,
                    completed_at,
                }));
        }
        "exitedReviewMode" | "ExitedReviewMode" => {
            let msg = val
                .get("review")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Exited code review mode.")
                .to_string();
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::SystemNotice {
                    native_key: item_id.to_string(),
                    title: "Code review".to_string(),
                    message: msg,
                    started_at,
                    completed_at,
                }));
        }
        "sleep" | "Sleep" => {
            let dur = val
                .get("durationMs")
                .or_else(|| val.get("duration_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: item_id.to_string(),
                    tool_name: "sleep".to_string(),
                    input: json!({ "durationMs": dur }),
                    output: None,
                    attachments: Vec::new(),
                    status: ItemStatus::Completed,
                    started_at,
                    completed_at,
                }));
        }
        "Extension" => {
            let ext_kind = val
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("extension");
            if ext_kind == "web.search" {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::WebSearch {
                        native_key: item_id.to_string(),
                        tool_name: "web_search".to_string(),
                        input: val.get("payload").cloned().unwrap_or_else(|| json!({})),
                        output: None,
                        attachments: Vec::new(),
                        status: ItemStatus::Completed,
                        started_at,
                        completed_at,
                    }));
            } else {
                out.items
                    .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                        native_key: item_id.to_string(),
                        tool_name: ext_kind.to_string(),
                        input: val.get("payload").cloned().unwrap_or_else(|| json!({})),
                        output: None,
                        attachments: Vec::new(),
                        status: ItemStatus::Completed,
                        started_at,
                        completed_at,
                    }));
            }
        }
        other if !other.is_empty() => {
            out.items
                .push(PendingTurnItem::Ready(CanonicalItem::DynamicTool {
                    native_key: item_id.to_string(),
                    tool_name: other.to_string(),
                    input: val.clone(),
                    output: None,
                    attachments: Vec::new(),
                    status: ItemStatus::Completed,
                    started_at,
                    completed_at,
                }));
        }
        _ => {}
    }

    out
}

#[derive(Clone)]
pub(crate) struct RawHistoryTurn {
    pub turn_id: String,
    pub rollout_ordinal: i64,
    pub started_at: DateTime<Utc>,
    pub completed_at: DateTime<Utc>,
    pub user_message_id_key: String,
    pub user_text: String,
    pub user_attachments: Vec<CanonicalAttachment>,
    pub pending_items: Vec<PendingTurnItem>,
}

pub(crate) struct LoadedThreadHistory {
    pub turns: Vec<RawHistoryTurn>,
    pub inferred_cwd: Option<PathBuf>,
    pub inferred_model: Option<String>,
    pub warnings: Vec<String>,
}

struct DbTurnRow {
    turn_id: String,
    rollout_ordinal: i64,
    status: String,
    error_json: Option<String>,
    started_at: Option<i64>,
    completed_at: Option<i64>,
    duration_ms: Option<i64>,
}

struct DbItemRow {
    item_id: String,
    item_type: String,
    item_json: String,
    created_at_ms: i64,
    started_at_ms: Option<i64>,
    completed_at_ms: Option<i64>,
}

/// Loads turns and items for `thread_id` from newest `thread_history_*.sqlite` if present.
/// Fails closed with `Err` if the database file exists on disk but is locked or corrupt (M6 / L17).
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_turns_from_thread_history(
    cfg: &CodexSourceConfig,
    thread_id: &str,
    fallback_ts: DateTime<Utc>,
    policy: &SubagentParentPolicy<'_>,
    already_claimed_children: &mut HashSet<String>,
    referenced_paths: &mut BTreeSet<PathBuf>,
    pull_requests: &mut Vec<PullRequestRef>,
    expected_uid: Option<u32>,
) -> Result<Option<LoadedThreadHistory>> {
    let Some(th_path) = cfg
        .versioned_sqlite_paths("thread_history")
        .into_iter()
        .next()
    else {
        return Ok(None);
    };
    let conn = CodexSourceConfig::open_sqlite_ro_checked(&th_path)?;
    if table_columns(&conn, "thread_turns")?.is_empty()
        || table_columns(&conn, "thread_items")?.is_empty()
    {
        return Ok(None);
    }

    let mut turn_stmt = conn
        .prepare(
            "SELECT turn_id, rollout_ordinal, status, error_json, started_at, completed_at, duration_ms
             FROM thread_turns
             WHERE thread_id = ?1
             ORDER BY rollout_ordinal ASC, COALESCE(started_at, 0) ASC, turn_id ASC",
        )
        .with_context(|| format!("preparing thread_turns query on {}", th_path.display()))?;
    let turn_rows_iter = turn_stmt
        .query_map([thread_id], |r| {
            Ok(DbTurnRow {
                turn_id: r.get(0)?,
                rollout_ordinal: r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                status: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                error_json: r.get(3)?,
                started_at: r.get(4)?,
                completed_at: r.get(5)?,
                duration_ms: r.get(6)?,
            })
        })
        .with_context(|| format!("querying thread_turns on {}", th_path.display()))?;

    let mut turn_rows = Vec::new();
    for tr in turn_rows_iter {
        turn_rows.push(
            tr.with_context(|| format!("decoding thread_turns row in {}", th_path.display()))?,
        );
    }
    if turn_rows.is_empty() {
        return Ok(None);
    }

    let mut items_by_turn: HashMap<String, Vec<DbItemRow>> = HashMap::new();
    let mut item_stmt = conn
        .prepare(
            "SELECT turn_id, item_id, item_type, item_json, created_at_ms, started_at_ms, completed_at_ms
             FROM thread_items
             WHERE thread_id = ?1
             ORDER BY rollout_ordinal ASC, updated_at_ordinal ASC, created_at_ms ASC, item_id ASC",
        )
        .with_context(|| format!("preparing thread_items query on {}", th_path.display()))?;
    let item_rows = item_stmt
        .query_map([thread_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                DbItemRow {
                    item_id: r.get(1)?,
                    item_type: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    item_json: r.get(3)?,
                    created_at_ms: r.get::<_, Option<i64>>(4)?.unwrap_or(0),
                    started_at_ms: r.get(5)?,
                    completed_at_ms: r.get(6)?,
                },
            ))
        })
        .with_context(|| format!("querying thread_items on {}", th_path.display()))?;
    for row in item_rows {
        let (tid, item_row) =
            row.with_context(|| format!("decoding thread_items row in {}", th_path.display()))?;
        items_by_turn.entry(tid).or_default().push(item_row);
    }

    let mut inferred_cwd: Option<PathBuf> = None;
    let mut inferred_model: Option<String> = None;
    let mut warnings: Vec<String> = Vec::new();
    let mut out_turns: Vec<RawHistoryTurn> = Vec::with_capacity(turn_rows.len());

    for tr in turn_rows {
        let turn_id = tr.turn_id;
        let rollout_ordinal = tr.rollout_ordinal;
        let turn_status = tr.status;
        let error_json = tr.error_json;
        let started_s = tr.started_at;
        let completed_s = tr.completed_at;
        let duration_ms = tr.duration_ms;
        let mut t_start = ts_from_epoch_opt(started_s, None).unwrap_or(fallback_ts);
        let mut t_end = ts_from_epoch_opt(completed_s, None).unwrap_or_else(|| {
            if let Some(d_ms) = duration_ms.filter(|&d| d > 0) {
                t_start + chrono::Duration::milliseconds(d_ms)
            } else {
                t_start
            }
        });

        let mut user_msg_key: Option<String> = None;
        let mut user_text = String::new();
        let mut user_attachments: Vec<CanonicalAttachment> = Vec::new();
        let mut pending_items: Vec<PendingTurnItem> = Vec::new();

        if let Some(raw_items) = items_by_turn.remove(&turn_id) {
            for (idx_item, ir) in raw_items.into_iter().enumerate() {
                let Ok(val) = serde_json::from_str::<Value>(&ir.item_json) else {
                    warnings.push(format!(
                        "skipped malformed item_json in thread `{thread_id}` turn `{turn_id}` item `{}`",
                        ir.item_id
                    ));
                    continue;
                };
                let i_start = ts_from_epoch_opt(None, ir.started_at_ms.or(Some(ir.created_at_ms)))
                    .unwrap_or(t_start);
                let i_end = ts_from_epoch_opt(None, ir.completed_at_ms.or(Some(ir.created_at_ms)))
                    .unwrap_or(i_start);
                if idx_item == 0 && started_s.is_none() {
                    t_start = i_start;
                }
                if i_end > t_end {
                    t_end = i_end;
                }

                let conv = convert_structured_codex_item(
                    cfg,
                    &ir.item_type,
                    &ir.item_id,
                    &val,
                    i_start,
                    i_end,
                    policy,
                    already_claimed_children,
                    expected_uid,
                );
                if inferred_cwd.is_none() && conv.inferred_cwd.is_some() {
                    inferred_cwd = conv.inferred_cwd;
                }
                if inferred_model.is_none() && conv.inferred_model.is_some() {
                    inferred_model = conv.inferred_model;
                }
                for p in conv.referenced_paths {
                    referenced_paths.insert(p);
                }
                merge_prs(pull_requests, conv.pull_requests);

                if let Some((uid, utext, uatts)) = conv.user_prompt {
                    if user_msg_key.is_none() {
                        user_msg_key = Some(uid);
                        user_text = utext;
                        user_attachments = uatts;
                    } else if !utext.trim().is_empty() || !uatts.is_empty() {
                        // M7: Mid-turn user messages become native user messages with intent `steer`.
                        pending_items.push(PendingTurnItem::Ready(
                            CanonicalItem::SteeringUserMessage {
                                native_key: uid,
                                text: utext,
                                attachments: uatts,
                                started_at: i_start,
                                completed_at: i_end,
                            },
                        ));
                    }
                }
                pending_items.extend(conv.items);
            }
        }

        if turn_status == "failed"
            && let Some(err_raw) = error_json
            && !err_raw.trim().is_empty()
        {
            let msg = extract_error_message_str(&err_raw);
            pending_items.push(PendingTurnItem::Ready(CanonicalItem::Error {
                native_key: format!("{turn_id}:turn-error"),
                title: "Turn failed".to_string(),
                message: msg,
                code: "codex_turn_error".to_string(),
                class: "provider".to_string(),
                retryable: false,
                started_at: t_end,
                completed_at: t_end,
            }));
        }

        if user_text.trim().is_empty() && user_attachments.is_empty() && pending_items.is_empty() {
            continue;
        }

        if t_end < t_start {
            t_end = t_start;
        }

        out_turns.push(RawHistoryTurn {
            user_message_id_key: user_msg_key.unwrap_or_else(|| format!("user:{turn_id}")),
            turn_id,
            rollout_ordinal,
            started_at: t_start,
            completed_at: t_end,
            user_text,
            user_attachments,
            pending_items,
        });
    }

    if out_turns.is_empty() {
        Ok(None)
    } else {
        Ok(Some(LoadedThreadHistory {
            turns: out_turns,
            inferred_cwd,
            inferred_model,
            warnings,
        }))
    }
}

pub(crate) fn extract_error_message_str(raw_or_json: &str) -> String {
    serde_json::from_str::<Value>(raw_or_json)
        .ok()
        .and_then(|v| {
            v.get("message")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| raw_or_json.to_string())
}

pub(crate) fn finalize_raw_turns<F>(
    raw_turns: Vec<RawHistoryTurn>,
    default_selection: &ModelSelection,
    turn_models: &HashMap<String, ModelSelection>,
    turn_usages: &HashMap<String, (crate::model::TokenUsage, crate::model::TokenUsage)>,
    unclaimed_children: Vec<String>,
    mut build_subagent: F,
) -> Vec<CanonicalTurn>
where
    F: FnMut(SubagentSpawnRequest) -> CanonicalSubagent,
{
    let mut turns: Vec<CanonicalTurn> = Vec::with_capacity(raw_turns.len());
    for (idx, rt) in raw_turns.into_iter().enumerate() {
        let ordinal = (idx + 1) as u32;
        let sel = turn_models
            .get(&rt.turn_id)
            .cloned()
            .unwrap_or_else(|| default_selection.clone());
        let (tok_usage, ctx_usage) = match turn_usages.get(&rt.turn_id) {
            Some((tu, cu)) => (Some(tu.clone()), Some(cu.clone())),
            None => (None, None),
        };
        let mut items: Vec<CanonicalItem> = Vec::with_capacity(rt.pending_items.len());
        let mut last_assistant_key: Option<String> = None;
        for pi in rt.pending_items {
            match pi {
                PendingTurnItem::Ready(ci) => {
                    if let CanonicalItem::AssistantMessage { ref native_key, .. } = ci {
                        last_assistant_key = Some(native_key.clone());
                    }
                    items.push(ci);
                }
                PendingTurnItem::SubagentSpawn(req) => {
                    items.push(CanonicalItem::Subagent(build_subagent(req)));
                }
            }
        }
        let is_compact_summary = items
            .iter()
            .any(|i| matches!(i, CanonicalItem::Compaction { .. }));
        turns.push(CanonicalTurn {
            ordinal,
            native_turn_key: rt.turn_id,
            native_last_assistant_uuid: last_assistant_key,
            user_message_id_key: rt.user_message_id_key,
            user_text: rt.user_text,
            user_attachments: rt.user_attachments,
            is_compact_summary,
            started_at: rt.started_at,
            completed_at: rt.completed_at,
            model_selection: sel,
            token_usage: tok_usage,
            last_context_usage: ctx_usage,
            items,
        });
    }

    if !unclaimed_children.is_empty()
        && let Some(last_turn) = turns.last_mut()
    {
        let ts = last_turn.completed_at;
        for cid in unclaimed_children {
            let sa = build_subagent(SubagentSpawnRequest {
                child_id: cid,
                tool_use_id: None,
                prompt_hint: None,
                model_hint: None,
                status_hint: ItemStatus::Completed,
                ts,
            });
            last_turn.items.push(CanonicalItem::Subagent(sa));
        }
    }

    turns
}

pub(crate) fn extract_command_string(cmd_val: Option<&Value>) -> String {
    match cmd_val {
        Some(Value::String(s)) => unwrap_shell_lc_string(s),
        Some(Value::Array(arr)) => {
            let parts: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
            if parts.len() == 3 && matches!(parts[1], "-lc" | "-c") {
                parts[2].to_string()
            } else {
                parts.join(" ")
            }
        }
        _ => String::new(),
    }
}

fn unwrap_shell_lc_string(s: &str) -> String {
    let trimmed = s.trim();
    for prefix in [
        "/bin/zsh -lc ",
        "/bin/bash -lc ",
        "/bin/sh -lc ",
        "/bin/sh -c ",
        "zsh -lc ",
        "bash -lc ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let r = rest.trim();
            if r.len() >= 2
                && ((r.starts_with('\'') && r.ends_with('\'') && !r[1..r.len() - 1].contains('\''))
                    || (r.starts_with('"') && r.ends_with('"') && !r[1..r.len() - 1].contains('"')))
            {
                return r[1..r.len() - 1].to_string();
            }
        }
    }
    s.to_string()
}

pub(crate) fn parse_item_status(raw: Option<&str>) -> ItemStatus {
    match raw.unwrap_or("completed") {
        "failed" | "error" => ItemStatus::Failed,
        "declined" | "interrupted" | "cancelled" | "canceled" | "inProgress" | "in_progress" => {
            ItemStatus::Interrupted
        }
        _ => ItemStatus::Completed,
    }
}

pub(crate) fn map_file_change_op(raw: &str) -> String {
    match raw.to_ascii_lowercase().as_str() {
        "add" | "added" | "create" | "created" => "create".to_string(),
        "delete" | "deleted" | "remove" | "removed" => "delete".to_string(),
        _ => "edit".to_string(),
    }
}

pub(crate) fn extract_todo_steps(val: &Value) -> Vec<TodoStep> {
    let arr_opt = val
        .get("plan")
        .or_else(|| val.get("steps"))
        .or_else(|| val.get("items"))
        .and_then(Value::as_array);
    let Some(arr) = arr_opt else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, step_val) in arr.iter().enumerate() {
        let text = step_val
            .get("step")
            .or_else(|| step_val.get("text"))
            .or_else(|| step_val.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            continue;
        }
        let raw_status = step_val
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("pending");
        let status = match raw_status {
            "completed" | "done" => "completed",
            "in_progress" | "inProgress" => "in_progress",
            _ => "pending",
        }
        .to_string();
        let id = step_val
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("step-{}", idx + 1));
        out.push(TodoStep { id, text, status });
    }
    out
}

pub(crate) fn collect_codex_attachment_paths_from_text(
    text: &str,
    codex_home: &Path,
    out: &mut Vec<PathBuf>,
) {
    let attachments_prefix = codex_home.join("attachments");
    let prefix_str = attachments_prefix.to_string_lossy();
    if !text.contains(prefix_str.as_ref()) && !text.contains("/.codex/attachments/") {
        return;
    }
    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | '`'
            )
    }) {
        let trimmed = token.trim_end_matches('.');
        if trimmed.starts_with(prefix_str.as_ref()) || trimmed.contains("/.codex/attachments/") {
            out.push(PathBuf::from(trimmed));
        }
    }
}

pub(crate) fn extract_prs_from_text(text: &str, ts: DateTime<Utc>, out: &mut Vec<PullRequestRef>) {
    if !text.contains("/pull/") {
        return;
    }
    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | '`'
            )
    }) {
        let trimmed = token.trim_end_matches(['.', ':', ')']);
        let Some(rest) = trimmed
            .strip_prefix("https://")
            .or_else(|| trimmed.strip_prefix("http://"))
        else {
            continue;
        };
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() >= 5 && parts[3] == "pull" {
            let host = parts[0];
            let owner = parts[1];
            let repo = parts[2];
            let num_str: String = parts[4]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !host.is_empty()
                && !owner.is_empty()
                && !repo.is_empty()
                && let Ok(number) = num_str.parse::<u64>()
                && number > 0
            {
                let clean_url = format!("https://{host}/{owner}/{repo}/pull/{number}");
                if !out.iter().any(|p| p.url == clean_url) {
                    out.push(PullRequestRef {
                        number,
                        url: clean_url,
                        repository: format!("{owner}/{repo}"),
                        linked_at: ts,
                    });
                }
            }
        }
    }
}

pub(crate) fn merge_prs(target: &mut Vec<PullRequestRef>, incoming: Vec<PullRequestRef>) {
    for pr in incoming {
        if !target.iter().any(|e| e.url == pr.url) {
            target.push(pr);
        }
    }
}

fn strip_macos_private_prefix(s: &str) -> &str {
    if s.starts_with("/private/var/") || s.starts_with("/private/tmp/") {
        return &s["/private".len()..];
    }
    s
}

fn normalize_file_change_path(file_name: &str, cwd: Option<&Path>) -> String {
    let clean_file = file_name.trim().replace('\\', "/");
    let p_norm = strip_macos_private_prefix(&clean_file);
    if let Some(base) = cwd {
        let base_str = base.to_string_lossy().replace('\\', "/");
        let base_norm = strip_macos_private_prefix(base_str.trim_end_matches('/'));
        if !base_norm.is_empty()
            && let Some(rest) = p_norm.strip_prefix(base_norm)
            && let Some(rel) = rest.strip_prefix('/')
        {
            return rel.strip_prefix("./").unwrap_or(rel).to_string();
        }
    }
    p_norm.strip_prefix("./").unwrap_or(p_norm).to_string()
}

fn extract_move_dest_path(ch: &Value) -> Option<&str> {
    ch.pointer("/kind/move_path")
        .or_else(|| ch.pointer("/kind/movePath"))
        .or_else(|| ch.get("move_path"))
        .or_else(|| ch.get("movePath"))
        .or_else(|| ch.get("new_path"))
        .or_else(|| ch.get("newPath"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn normalize_diff_for_op(operation: &str, diff_str: &str) -> String {
    match operation {
        // `apply_patch` `*** Delete File:` emits an empty diff body while `thread_history` stores
        // the deleted file's raw content (which can contain `-`/`+` lines). Deleting the same
        // normalized path in one turn is uniquely identified by `(delete, norm_path)`.
        "delete" => String::new(),
        // `apply_patch` `*** Add File:` prefixes every added line with `+` (never unified `---`/`+++`/`@@`
        // headers), whereas `thread_history` stores the added file's raw content without `+` (where `---`
        // may be literal YAML frontmatter or Markdown rules). Strip one leading `+` first without
        // dropping `---` lines so Markdown/frontmatter adds deduplicate 1:1.
        "create" => {
            let body: Vec<&str> = diff_str.lines().collect();
            let all_plus = body.iter().any(|l| !l.is_empty())
                && body
                    .iter()
                    .filter(|l| !l.is_empty())
                    .all(|l| l.starts_with('+'));
            let mut normalized: Vec<&str> = body
                .into_iter()
                .map(|l| {
                    let stripped = if all_plus {
                        l.strip_prefix('+').unwrap_or(l)
                    } else {
                        l
                    };
                    stripped.trim_end()
                })
                .collect();
            while normalized.last().is_some_and(|l| l.is_empty()) {
                normalized.pop();
            }
            normalized.join("\n")
        }
        _ => normalize_diff_changed_lines(diff_str),
    }
}

fn normalize_diff_changed_lines(diff_str: &str) -> String {
    let mut changed: Vec<&str> = Vec::new();
    for line in diff_str.lines() {
        if line.starts_with("+++") || line.starts_with("---") || line.starts_with("@@") {
            continue;
        }
        if line.starts_with('+') || line.starts_with('-') {
            changed.push(line.trim_end());
        }
    }
    changed.join("\n")
}
