use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{Connection, ErrorCode, OptionalExtension, params};
use serde_json::Value;
use uuid::Uuid;

use crate::id::{IMPORTER_PREFIX, event_id, is_importer_id};
use crate::model::{T3ProjectId, T3ThreadId};
use crate::t3::search::{compute_cjk_bigrams, compute_search_text};
use crate::t3::write::ApplyMetrics;
use crate::t3::{ApplyMode, check_schema_version_fast};

/// Chunk sizing for Online mode so no single `BEGIN IMMEDIATE` transaction approaches T3's 5 s `busy_timeout`.
pub const ONLINE_MAX_OPS_PER_CHUNK: usize = 80;
pub const ONLINE_MAX_BYTES_PER_CHUNK: usize = 1_000_000;
pub const ONLINE_INTER_CHUNK_YIELD_MS: u64 = 15;
pub const PRUNE_BATCH_SIZE: usize = 100;
pub const PRUNE_MESSAGE_BATCH_SIZE: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneTable {
    ProviderTurns,
    RunAttempts,
    Runs,
    TurnItemPositions,
    TurnItems,
    Messages,
    Plans,
    Subagents,
    Nodes,
}

impl PruneTable {
    fn table_and_pk(self) -> (&'static str, &'static str) {
        match self {
            Self::ProviderTurns => (
                "orchestration_v2_projection_provider_turns",
                "provider_turn_id",
            ),
            Self::RunAttempts => ("orchestration_v2_projection_run_attempts", "attempt_id"),
            Self::Runs => ("orchestration_v2_projection_runs", "run_id"),
            Self::TurnItemPositions => ("orchestration_v2_turn_item_positions", "turn_item_id"),
            Self::TurnItems => ("orchestration_v2_projection_turn_items", "turn_item_id"),
            Self::Messages => ("orchestration_v2_projection_messages", "message_id"),
            Self::Plans => ("orchestration_v2_projection_plans", "plan_id"),
            Self::Subagents => ("orchestration_v2_projection_subagents", "subagent_id"),
            Self::Nodes => ("orchestration_v2_projection_nodes", "node_id"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadSkipReason {
    Deleted,
    Continued,
    ActiveRun,
    T3Owned,
}

impl ThreadSkipReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::Deleted => "skipped_deleted",
            Self::Continued => "skipped_continued",
            Self::ActiveRun => "skipped_active_run",
            Self::T3Owned => "skipped_t3_owned",
        }
    }
}

/// Lock-free WAL snapshot of existing importer-owned rows for one thread, loaded OUTSIDE
/// `BEGIN IMMEDIATE` so unchanged rows are filtered out before acquiring any SQLite write lock.
#[derive(Debug, Default)]
pub struct ExistingThreadCache {
    pub thread_exists: bool,
    pub thread_deleted: bool,
    pub thread_payload_json: Option<String>,
    pub thread_updated_at: Option<String>,
    pub user_renamed_title: bool,
    pub user_unarchived: bool,
    pub provider_sessions: HashMap<String, String>,
    pub provider_bindings: HashSet<String>,
    pub provider_threads: HashMap<String, (String, Option<String>)>,
    pub runs: HashMap<String, (String, i64)>,
    pub attempts: HashMap<String, String>,
    pub provider_turns: HashMap<String, String>,
    pub nodes: HashMap<String, (String, Option<String>)>,
    pub messages: HashMap<String, String>,
    pub turn_items: HashMap<String, (String, i64, Option<String>)>,
    pub turn_item_positions: HashMap<String, i64>,
    pub plans: HashMap<String, (String, Option<String>, String)>,
    pub subagents: HashMap<String, (String, Option<String>, String)>,
}

impl ExistingThreadCache {
    pub fn load(conn: &Connection, tid: &str) -> Result<Self> {
        let mut cache = Self::default();
        let row: Option<(Option<String>, String, String, i64)> = conn
            .query_row(
                "SELECT deleted_at, payload_json, updated_at,
                        COALESCE(json_extract(payload_json, '$.titleRenamed'), 0)
                 FROM orchestration_v2_projection_threads
                 WHERE thread_id = ?1",
                [tid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((deleted_at, payload_json, updated_at, renamed)) = row else {
            return Ok(cache);
        };
        cache.thread_exists = true;
        cache.thread_deleted = deleted_at.is_some();
        cache.thread_payload_json = Some(payload_json);
        cache.thread_updated_at = Some(updated_at);
        cache.user_renamed_title = renamed != 0;
        if cache.thread_deleted {
            return Ok(cache);
        }
        cache.user_unarchived = conn
            .query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM orchestration_events
                     WHERE aggregate_kind = 'thread'
                       AND stream_id = ?1
                       AND event_type LIKE '%unarchive%'
                 )",
                [tid],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            != 0;

        {
            let mut stmt = conn.prepare(
                "SELECT provider_session_id, payload_json
                 FROM orchestration_v2_projection_provider_sessions
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (k, v) = r?;
                cache.provider_sessions.insert(k, v);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT provider_session_id
                 FROM orchestration_v2_projection_provider_session_bindings
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| r.get::<_, String>(0))? {
                cache.provider_bindings.insert(r?);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT provider_thread_id, payload_json, owner_node_id
                 FROM orchestration_v2_projection_provider_threads
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })? {
                let (k, p, o) = r?;
                cache.provider_threads.insert(k, (p, o));
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT run_id, payload_json, ordinal
                 FROM orchestration_v2_projection_runs
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })? {
                let (k, p, o) = r?;
                cache.runs.insert(k, (p, o));
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT attempt_id, payload_json
                 FROM orchestration_v2_projection_run_attempts
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (k, p) = r?;
                cache.attempts.insert(k, p);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT provider_turn_id, payload_json
                 FROM orchestration_v2_projection_provider_turns
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (k, p) = r?;
                cache.provider_turns.insert(k, p);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT node_id, payload_json, provider_turn_id
                 FROM orchestration_v2_projection_nodes
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })? {
                let (k, p, pt) = r?;
                cache.nodes.insert(k, (p, pt));
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT message_id, payload_json
                 FROM orchestration_v2_projection_messages
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (k, p) = r?;
                cache.messages.insert(k, p);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT turn_item_id, payload_json, ordinal, provider_turn_id
                 FROM orchestration_v2_projection_turn_items
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, Option<String>>(3)?,
                ))
            })? {
                let (k, p, o, pt) = r?;
                cache.turn_items.insert(k, (p, o, pt));
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT turn_item_id, ordinal
                 FROM orchestration_v2_turn_item_positions
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
                let (k, o) = r?;
                cache.turn_item_positions.insert(k, o);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT plan_id, payload_json, run_id, node_id
                 FROM orchestration_v2_projection_plans
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })? {
                let (k, p, rid, nid) = r?;
                cache.plans.insert(k, (p, rid, nid));
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT subagent_id, payload_json, run_id, parent_node_id
                 FROM orchestration_v2_projection_subagents
                 WHERE thread_id = ?1",
            )?;
            for r in stmt.query_map([tid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })? {
                let (k, p, rid, pnid) = r?;
                cache.subagents.insert(k, (p, rid, pnid));
            }
        }
        Ok(cache)
    }

    pub fn collect_stale_runs_and_turns(
        &self,
        desired_runs: &HashSet<String>,
        desired_attempts: &HashSet<String>,
        desired_pturns: &HashSet<String>,
    ) -> (Vec<String>, Vec<String>, Vec<String>) {
        let mut stale_pturns: Vec<String> = self
            .provider_turns
            .keys()
            .filter(|id| is_importer_id(id) && !desired_pturns.contains(*id))
            .cloned()
            .collect();
        let mut stale_attempts: Vec<String> = self
            .attempts
            .keys()
            .filter(|id| is_importer_id(id) && !desired_attempts.contains(*id))
            .cloned()
            .collect();
        let mut stale_runs: Vec<String> = self
            .runs
            .keys()
            .filter(|id| is_importer_id(id) && !desired_runs.contains(*id))
            .cloned()
            .collect();
        stale_pturns.sort();
        stale_attempts.sort();
        stale_runs.sort();
        (stale_pturns, stale_attempts, stale_runs)
    }

    pub fn collect_stale_remaining(
        &self,
        desired_items: &HashSet<String>,
        desired_messages: &HashSet<String>,
        desired_plans: &HashSet<String>,
        desired_subagents: &HashSet<String>,
        desired_nodes: &HashSet<String>,
    ) -> Vec<(PruneTable, Vec<String>)> {
        let collect = |keys: Vec<String>| -> Vec<String> {
            let mut v = keys;
            v.sort();
            v
        };
        vec![
            (
                PruneTable::TurnItemPositions,
                collect(
                    self.turn_item_positions
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_items.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
            (
                PruneTable::TurnItems,
                collect(
                    self.turn_items
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_items.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
            (
                PruneTable::Messages,
                collect(
                    self.messages
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_messages.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
            (
                PruneTable::Plans,
                collect(
                    self.plans
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_plans.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
            (
                PruneTable::Subagents,
                collect(
                    self.subagents
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_subagents.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
            (
                PruneTable::Nodes,
                collect(
                    self.nodes
                        .keys()
                        .filter(|id| is_importer_id(id) && !desired_nodes.contains(*id))
                        .cloned()
                        .collect(),
                ),
            ),
        ]
    }
}

/// Pre-serialized, diff-filtered SQLite write operation.
/// All JSON serialization, FTS5 text extraction, and diffing happen OUTSIDE `BEGIN IMMEDIATE`.
#[derive(Debug)]
pub enum PreparedOp {
    InsertNewThread {
        tid: String,
        project_id: String,
        title: String,
        driver: String,
        runtime_mode: String,
        interaction_mode: String,
        pt_id: String,
        created: String,
        updated: String,
        archived_at: Option<String>,
        payload_json: String,
        is_child: bool,
    },
    SyncExistingThread {
        tid: String,
        session_title: String,
        updated: String,
        git_branch: Option<String>,
        archived_at: Option<String>,
        incoming_prs: Value,
        desired_fork: Option<Value>,
        is_child: bool,
    },
    UpsertProviderSession {
        ps_id: String,
        tid: String,
        driver: String,
        model: String,
        updated: String,
        payload_json: String,
    },
    InsertProviderBinding {
        ps_id: String,
        tid: String,
    },
    UpsertProviderThread {
        pt_id: String,
        tid: String,
        ps_id: String,
        owner_node_id: Option<String>,
        driver: String,
        first_ord: Option<i64>,
        last_ord: Option<i64>,
        updated: String,
        payload_json: String,
    },
    DeleteRowsBatch {
        tid: String,
        table: PruneTable,
        ids: Vec<String>,
    },
    UpsertRun {
        r_id: String,
        tid: String,
        ordinal: i64,
        driver: String,
        pt_id: String,
        started: String,
        completed: String,
        payload_json: String,
        model_anchor: i64,
    },
    UpsertRunAttempt {
        att_id: String,
        tid: String,
        r_id: String,
        root_nid: String,
        driver: String,
        pt_id: String,
        pturn_id: String,
        payload_json: String,
    },
    UpsertProviderTurn {
        pturn_id: String,
        tid: String,
        pt_id: String,
        root_nid: String,
        att_id: String,
        ordinal: i64,
        started: String,
        completed: String,
        payload_json: String,
    },
    UpsertNode {
        nid: String,
        tid: String,
        r_id: String,
        parent_nid: Option<String>,
        root_nid: String,
        kind: String,
        status: String,
        pt_id: String,
        pturn_id: Option<String>,
        started: String,
        completed: String,
        payload_json: String,
    },
    UpsertMessage {
        mid: String,
        tid: String,
        r_id: String,
        nid: String,
        role: String,
        created: String,
        updated: String,
        payload_json: String,
        search_text: String,
        cjk_bigrams: Option<String>,
    },
    UpsertTurnItem {
        iid: String,
        tid: String,
        r_id: String,
        nid: String,
        pt_id: String,
        pturn_id: Option<String>,
        ordinal: i64,
        item_type: String,
        status: String,
        updated: String,
        payload_json: String,
    },
    UpsertPlan {
        pid: String,
        tid: String,
        r_id: String,
        nid: String,
        kind: String,
        status: String,
        payload_json: String,
    },
    UpsertSubagent {
        sa_id: String,
        tid: String,
        r_id: String,
        parent_nid: String,
        driver: String,
        child_pt_id: Option<String>,
        child_tid: Option<String>,
        status: String,
        started: String,
        completed: String,
        payload_json: String,
    },
}

impl PreparedOp {
    pub fn byte_cost(&self) -> usize {
        match self {
            Self::InsertNewThread { payload_json, .. } => payload_json.len(),
            Self::SyncExistingThread { .. } => 256,
            Self::UpsertProviderSession { payload_json, .. } => payload_json.len(),
            Self::InsertProviderBinding { .. } => 64,
            Self::UpsertProviderThread { payload_json, .. } => payload_json.len(),
            Self::DeleteRowsBatch { table, ids, .. } => {
                // Weight message deletes higher because FTS5 delete triggers run per deleted row.
                let per_row = match table {
                    PruneTable::Messages => 25_000,
                    _ => 8_000,
                };
                ids.len().saturating_mul(per_row)
            }
            Self::UpsertRun { payload_json, .. } => payload_json.len(),
            Self::UpsertRunAttempt { payload_json, .. } => payload_json.len(),
            Self::UpsertProviderTurn { payload_json, .. } => payload_json.len(),
            Self::UpsertNode { payload_json, .. } => payload_json.len(),
            Self::UpsertMessage {
                payload_json,
                search_text,
                cjk_bigrams,
                ..
            } => {
                // Messages trigger FTS5 indexing on `search_text` and `cjk_bigrams`, so weight their cost 3x.
                payload_json.len()
                    + (search_text.len() + cjk_bigrams.as_deref().map_or(0, str::len)) * 3
            }
            Self::UpsertTurnItem { payload_json, .. } => payload_json.len(),
            Self::UpsertPlan { payload_json, .. } => payload_json.len(),
            Self::UpsertSubagent { payload_json, .. } => payload_json.len(),
        }
    }

    pub fn thread_id(&self) -> &str {
        match self {
            Self::InsertNewThread { tid, .. }
            | Self::SyncExistingThread { tid, .. }
            | Self::UpsertProviderSession { tid, .. }
            | Self::InsertProviderBinding { tid, .. }
            | Self::UpsertProviderThread { tid, .. }
            | Self::DeleteRowsBatch { tid, .. }
            | Self::UpsertRun { tid, .. }
            | Self::UpsertRunAttempt { tid, .. }
            | Self::UpsertProviderTurn { tid, .. }
            | Self::UpsertNode { tid, .. }
            | Self::UpsertMessage { tid, .. }
            | Self::UpsertTurnItem { tid, .. }
            | Self::UpsertPlan { tid, .. }
            | Self::UpsertSubagent { tid, .. } => tid,
        }
    }

    pub fn tally_dry_run(&self, metrics: &mut ApplyMetrics) {
        match self {
            Self::InsertNewThread { is_child, .. } => {
                if *is_child {
                    metrics.child_threads_written += 1;
                } else {
                    metrics.thread_created = true;
                }
            }
            Self::SyncExistingThread { is_child, .. } => {
                if *is_child {
                    metrics.child_threads_written += 1;
                } else {
                    metrics.thread_updated = true;
                }
            }
            Self::UpsertProviderSession { .. }
            | Self::InsertProviderBinding { .. }
            | Self::UpsertProviderThread { .. } => {
                metrics.provider_rows_written += 1;
            }
            Self::DeleteRowsBatch { ids, .. } => {
                metrics.stale_rows_pruned += ids.len();
            }
            Self::UpsertRun { .. } => metrics.runs_written += 1,
            Self::UpsertRunAttempt { .. } => metrics.attempts_written += 1,
            Self::UpsertProviderTurn { .. } => metrics.provider_turns_written += 1,
            Self::UpsertNode { .. } => metrics.nodes_written += 1,
            Self::UpsertMessage { .. } => metrics.messages_written += 1,
            Self::UpsertTurnItem { .. } => metrics.turn_items_written += 1,
            Self::UpsertPlan { .. } => metrics.plans_written += 1,
            Self::UpsertSubagent { .. } => metrics.subagents_written += 1,
        }
    }
}

/// Collects ONLY dirty `PreparedOp`s by diffing against lock-free WAL snapshots of existing rows.
pub struct WriteCollector<'a> {
    pub read_conn: &'a Connection,
    pub caches: HashMap<String, ExistingThreadCache>,
    pub ops: Vec<PreparedOp>,
}

impl<'a> WriteCollector<'a> {
    pub fn new(read_conn: &'a Connection) -> Self {
        Self {
            read_conn,
            caches: HashMap::new(),
            ops: Vec::new(),
        }
    }

    pub fn push_delete_batches(&mut self, tid: &str, table: PruneTable, stale_ids: Vec<String>) {
        if stale_ids.is_empty() {
            return;
        }
        let batch_sz = match table {
            PruneTable::Messages => PRUNE_MESSAGE_BATCH_SIZE,
            _ => PRUNE_BATCH_SIZE,
        };
        for chunk in stale_ids.chunks(batch_sz) {
            self.ops.push(PreparedOp::DeleteRowsBatch {
                tid: tid.to_string(),
                table,
                ids: chunk.to_vec(),
            });
        }
    }

    pub fn cache_for(&mut self, tid: &str) -> Result<&ExistingThreadCache> {
        if !self.caches.contains_key(tid) {
            let loaded = ExistingThreadCache::load(self.read_conn, tid)?;
            self.caches.insert(tid.to_string(), loaded);
        }
        Ok(self.caches.get(tid).expect("cache inserted"))
    }

    pub fn push_provider_session(
        &mut self,
        ps_id: &str,
        tid: &str,
        driver: &str,
        model: &str,
        updated: &str,
        payload_json: String,
    ) {
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.provider_sessions.get(ps_id))
            .is_some_and(|old| old == &payload_json);
        if !unchanged {
            self.ops.push(PreparedOp::UpsertProviderSession {
                ps_id: ps_id.to_string(),
                tid: tid.to_string(),
                driver: driver.to_string(),
                model: model.to_string(),
                updated: updated.to_string(),
                payload_json,
            });
        }
    }

    pub fn push_provider_binding(&mut self, ps_id: &str, tid: &str) {
        let exists = self
            .caches
            .get(tid)
            .is_some_and(|c| c.provider_bindings.contains(ps_id));
        if !exists {
            self.ops.push(PreparedOp::InsertProviderBinding {
                ps_id: ps_id.to_string(),
                tid: tid.to_string(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_provider_thread(
        &mut self,
        pt_id: &str,
        tid: &str,
        ps_id: &str,
        owner_node_id: Option<&str>,
        driver: &str,
        first_ord: Option<i64>,
        last_ord: Option<i64>,
        updated: &str,
        payload_json: String,
    ) {
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.provider_threads.get(pt_id))
            .is_some_and(|(old_p, old_owner)| {
                old_p == &payload_json && old_owner.as_deref() == owner_node_id
            });
        if !unchanged {
            self.ops.push(PreparedOp::UpsertProviderThread {
                pt_id: pt_id.to_string(),
                tid: tid.to_string(),
                ps_id: ps_id.to_string(),
                owner_node_id: owner_node_id.map(ToOwned::to_owned),
                driver: driver.to_string(),
                first_ord,
                last_ord,
                updated: updated.to_string(),
                payload_json,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_run(
        &mut self,
        r_id: &str,
        tid: &str,
        ordinal: i64,
        driver: &str,
        pt_id: &str,
        started: &str,
        completed: &str,
        payload_json: String,
        model_anchor: i64,
    ) {
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.runs.get(r_id))
            .is_some_and(|(old_p, old_ord)| old_p == &payload_json && *old_ord == ordinal);
        if !unchanged {
            self.ops.push(PreparedOp::UpsertRun {
                r_id: r_id.to_string(),
                tid: tid.to_string(),
                ordinal,
                driver: driver.to_string(),
                pt_id: pt_id.to_string(),
                started: started.to_string(),
                completed: completed.to_string(),
                payload_json,
                model_anchor,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_run_attempt(
        &mut self,
        att_id: &str,
        tid: &str,
        r_id: &str,
        root_nid: &str,
        driver: &str,
        pt_id: &str,
        pturn_id: &str,
        payload_json: String,
    ) {
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.attempts.get(att_id))
            .is_some_and(|old_p| old_p == &payload_json);
        if !unchanged {
            self.ops.push(PreparedOp::UpsertRunAttempt {
                att_id: att_id.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                root_nid: root_nid.to_string(),
                driver: driver.to_string(),
                pt_id: pt_id.to_string(),
                pturn_id: pturn_id.to_string(),
                payload_json,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_provider_turn(
        &mut self,
        pturn_id: &str,
        tid: &str,
        pt_id: &str,
        root_nid: &str,
        att_id: &str,
        ordinal: i64,
        started: &str,
        completed: &str,
        payload_json: String,
    ) {
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.provider_turns.get(pturn_id))
            .is_some_and(|old_p| old_p == &payload_json);
        if !unchanged {
            self.ops.push(PreparedOp::UpsertProviderTurn {
                pturn_id: pturn_id.to_string(),
                tid: tid.to_string(),
                pt_id: pt_id.to_string(),
                root_nid: root_nid.to_string(),
                att_id: att_id.to_string(),
                ordinal,
                started: started.to_string(),
                completed: completed.to_string(),
                payload_json,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_node(
        &mut self,
        nid: &str,
        tid: &str,
        r_id: &str,
        parent_nid: Option<&str>,
        root_nid: &str,
        kind: &str,
        status: &str,
        pt_id: &str,
        pturn_id: Option<&str>,
        started: &str,
        completed: &str,
        payload: &Value,
    ) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.nodes.get(nid))
            .is_some_and(|(old_p, old_pt)| old_p == &payload_json && old_pt.as_deref() == pturn_id);
        if !unchanged {
            self.ops.push(PreparedOp::UpsertNode {
                nid: nid.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                parent_nid: parent_nid.map(ToOwned::to_owned),
                root_nid: root_nid.to_string(),
                kind: kind.to_string(),
                status: status.to_string(),
                pt_id: pt_id.to_string(),
                pturn_id: pturn_id.map(ToOwned::to_owned),
                started: started.to_string(),
                completed: completed.to_string(),
                payload_json,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_message(
        &mut self,
        mid: &str,
        tid: &str,
        r_id: &str,
        nid: &str,
        role: &str,
        created: &str,
        updated: &str,
        payload: &Value,
        plain_text: &str,
    ) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.messages.get(mid))
            .is_some_and(|old_p| old_p == &payload_json);
        if !unchanged {
            let search_text = compute_search_text(plain_text);
            let cjk_bigrams = compute_cjk_bigrams(&search_text);
            self.ops.push(PreparedOp::UpsertMessage {
                mid: mid.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                nid: nid.to_string(),
                role: role.to_string(),
                created: created.to_string(),
                updated: updated.to_string(),
                payload_json,
                search_text,
                cjk_bigrams,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_turn_item(
        &mut self,
        iid: &str,
        tid: &str,
        r_id: &str,
        nid: &str,
        pt_id: &str,
        pturn_id: Option<&str>,
        ordinal: i64,
        item_type: &str,
        status: &str,
        updated: &str,
        payload: &Value,
    ) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        let item_matches = self
            .caches
            .get(tid)
            .and_then(|c| c.turn_items.get(iid))
            .is_some_and(|(old_p, old_ord, old_pt)| {
                old_p == &payload_json && *old_ord == ordinal && old_pt.as_deref() == pturn_id
            });
        let pos_matches = self
            .caches
            .get(tid)
            .and_then(|c| c.turn_item_positions.get(iid))
            .is_some_and(|old_ord| *old_ord == ordinal);
        if !(item_matches && pos_matches) {
            self.ops.push(PreparedOp::UpsertTurnItem {
                iid: iid.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                nid: nid.to_string(),
                pt_id: pt_id.to_string(),
                pturn_id: pturn_id.map(ToOwned::to_owned),
                ordinal,
                item_type: item_type.to_string(),
                status: status.to_string(),
                updated: updated.to_string(),
                payload_json,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_plan(
        &mut self,
        pid: &str,
        tid: &str,
        r_id: &str,
        nid: &str,
        kind: &str,
        status: &str,
        payload: &Value,
    ) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.plans.get(pid))
            .is_some_and(|(old_p, old_rid, old_nid)| {
                old_p == &payload_json && old_rid.as_deref() == Some(r_id) && old_nid == nid
            });
        if !unchanged {
            self.ops.push(PreparedOp::UpsertPlan {
                pid: pid.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                nid: nid.to_string(),
                kind: kind.to_string(),
                status: status.to_string(),
                payload_json,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_subagent(
        &mut self,
        sa_id: &str,
        tid: &str,
        r_id: &str,
        parent_nid: &str,
        driver: &str,
        child_pt_id: Option<&str>,
        child_tid: Option<&str>,
        status: &str,
        started: &str,
        completed: &str,
        payload: &Value,
    ) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        let unchanged = self
            .caches
            .get(tid)
            .and_then(|c| c.subagents.get(sa_id))
            .is_some_and(|(old_p, old_rid, old_pnid)| {
                old_p == &payload_json && old_rid.as_deref() == Some(r_id) && old_pnid == parent_nid
            });
        if !unchanged {
            self.ops.push(PreparedOp::UpsertSubagent {
                sa_id: sa_id.to_string(),
                tid: tid.to_string(),
                r_id: r_id.to_string(),
                parent_nid: parent_nid.to_string(),
                driver: driver.to_string(),
                child_pt_id: child_pt_id.map(ToOwned::to_owned),
                child_tid: child_tid.map(ToOwned::to_owned),
                status: status.to_string(),
                started: started.to_string(),
                completed: completed.to_string(),
                payload_json,
            });
        }
        Ok(())
    }
}

pub fn is_sqlite_busy(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<rusqlite::Error>().is_some_and(|e| {
            matches!(
                e,
                rusqlite::Error::SqliteFailure(err, _)
                    if matches!(err.code, ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
            )
        })
    })
}

pub fn run_immediate_tx_with_retry<T, F>(conn: &mut Connection, mut f: F) -> Result<T>
where
    F: FnMut(&rusqlite::Transaction<'_>) -> Result<T>,
{
    const BACKOFF_MS: [u64; 5] = [100, 250, 500, 1000, 2000];
    let mut attempt = 0usize;
    loop {
        let res = (|| -> Result<T> {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let out = f(&tx)?;
            tx.commit()?;
            Ok(out)
        })();
        match res {
            Ok(val) => return Ok(val),
            Err(err) if is_sqlite_busy(&err) && attempt < BACKOFF_MS.len() => {
                std::thread::sleep(Duration::from_millis(BACKOFF_MS[attempt]));
                attempt += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Bounded rowid + timestamp window captured right BEFORE a lock-free `check_thread_write_guard`
/// so the subsequent in-transaction `BEGIN IMMEDIATE` guard only inspects rows inserted or updated
/// after the lock-free scan — avoiding multi-GB `json_extract` table scans under the write lock!
#[derive(Debug, Clone)]
pub struct T3OwnedRaceWindow {
    pub max_pt_rowid_before_precheck: i64,
    pub max_ra_rowid_before_precheck: i64,
    pub updated_since_iso: String,
}

impl T3OwnedRaceWindow {
    pub fn capture(conn: &Connection) -> Result<Self> {
        let max_pt: i64 = conn.query_row(
            "SELECT COALESCE(MAX(rowid), 0) FROM orchestration_v2_projection_provider_threads",
            [],
            |r| r.get(0),
        )?;
        let max_ra: i64 = conn.query_row(
            "SELECT COALESCE(MAX(rowid), 0) FROM orchestration_v2_projection_run_attempts",
            [],
            |r| r.get(0),
        )?;
        let cutoff = (Utc::now() - chrono::Duration::minutes(5))
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        Ok(Self {
            max_pt_rowid_before_precheck: max_pt,
            max_ra_rowid_before_precheck: max_ra,
            updated_since_iso: cutoff,
        })
    }
}

/// Checks `Deleted`, `T3Owned` (across ALL provider instances — custom Claude instances included!),
/// `Continued`, and `ActiveRun` guards on a connection or active transaction.
pub fn check_thread_write_guard(
    conn: &Connection,
    tid: &T3ThreadId,
    native_session_id: &str,
    check_native_ownership_if_new: bool,
) -> Result<Option<ThreadSkipReason>> {
    check_thread_write_guard_windowed(
        conn,
        tid,
        native_session_id,
        check_native_ownership_if_new,
        None,
    )
}

pub fn check_thread_write_guard_windowed(
    conn: &Connection,
    tid: &T3ThreadId,
    native_session_id: &str,
    check_native_ownership_if_new: bool,
    race_window: Option<&T3OwnedRaceWindow>,
) -> Result<Option<ThreadSkipReason>> {
    let existing_deleted: Option<Option<String>> = conn
        .query_row(
            "SELECT deleted_at FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
            [tid.as_str()],
            |r| r.get(0),
        )
        .optional()?;
    if matches!(existing_deleted, Some(Some(_))) {
        return Ok(Some(ThreadSkipReason::Deleted));
    }

    if existing_deleted.is_none() && check_native_ownership_if_new {
        // Scope to matching canonical `driver` (`claudeAgent` vs `codex`) so distinct sources
        // sharing a UUID never block each other, while deliberately NOT filtering on `provider`
        // (`providerInstanceId`, e.g. `claude_work`) so custom instances are still caught!
        let expected_driver = crate::id::importer_thread_driver(tid.as_str());
        let other_owner: Option<String> = if let Some(win) = race_window {
            conn.query_row(
                "SELECT t.thread_id
                 FROM orchestration_v2_projection_provider_threads pt
                 JOIN orchestration_v2_projection_threads t ON t.thread_id = pt.thread_id
                 WHERE pt.rowid > ?3
                   AND json_valid(pt.payload_json)
                   AND json_extract(pt.payload_json, '$.nativeThreadRef.nativeId') = ?1
                   AND pt.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND t.deleted_at IS NULL
                   AND (?6 IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) = ?6)
                 UNION
                 SELECT t.thread_id
                 FROM orchestration_v2_projection_threads t
                 JOIN orchestration_v2_projection_provider_threads pt ON pt.thread_id = t.thread_id
                 WHERE t.deleted_at IS NULL
                   AND (t.updated_at >= ?5 OR pt.updated_at >= ?5)
                   AND pt.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND json_valid(pt.payload_json)
                   AND json_extract(pt.payload_json, '$.nativeThreadRef.nativeId') = ?1
                   AND (?6 IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) = ?6)
                 UNION
                 SELECT t.thread_id
                 FROM orchestration_v2_projection_run_attempts ra
                 JOIN orchestration_v2_projection_threads t ON t.thread_id = ra.thread_id
                 LEFT JOIN orchestration_v2_projection_provider_threads pt_ra
                   ON pt_ra.provider_thread_id = ra.provider_thread_id
                 WHERE ra.rowid > ?4
                   AND json_valid(ra.payload_json)
                   AND json_extract(ra.payload_json, '$.nativeThreadId') = ?1
                   AND ra.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND t.deleted_at IS NULL
                   AND (?6 IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) = ?6)
                 UNION
                 SELECT t.thread_id
                 FROM orchestration_v2_projection_threads t
                 JOIN orchestration_v2_projection_run_attempts ra ON ra.thread_id = t.thread_id
                 LEFT JOIN orchestration_v2_projection_provider_threads pt_ra
                   ON pt_ra.provider_thread_id = ra.provider_thread_id
                 WHERE t.deleted_at IS NULL
                   AND t.updated_at >= ?5
                   AND ra.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND json_valid(ra.payload_json)
                   AND json_extract(ra.payload_json, '$.nativeThreadId') = ?1
                   AND (?6 IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) = ?6)
                 LIMIT 1",
                params![
                    native_session_id,
                    tid.as_str(),
                    win.max_pt_rowid_before_precheck,
                    win.max_ra_rowid_before_precheck,
                    win.updated_since_iso.as_str(),
                    expected_driver,
                ],
                |r| r.get(0),
            )
            .optional()?
        } else {
            conn.query_row(
                "SELECT t.thread_id
                 FROM orchestration_v2_projection_provider_threads pt
                 JOIN orchestration_v2_projection_threads t ON t.thread_id = pt.thread_id
                 WHERE json_valid(pt.payload_json)
                   AND json_extract(pt.payload_json, '$.nativeThreadRef.nativeId') = ?1
                   AND pt.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND t.deleted_at IS NULL
                   AND (?3 IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver')) = ?3)
                 UNION
                 SELECT t.thread_id
                 FROM orchestration_v2_projection_run_attempts ra
                 JOIN orchestration_v2_projection_threads t ON t.thread_id = ra.thread_id
                 LEFT JOIN orchestration_v2_projection_provider_threads pt_ra
                   ON pt_ra.provider_thread_id = ra.provider_thread_id
                 WHERE json_valid(ra.payload_json)
                   AND json_extract(ra.payload_json, '$.nativeThreadId') = ?1
                   AND ra.thread_id <> ?2
                   AND t.thread_id NOT LIKE 't3-importer:v1:%'
                   AND t.deleted_at IS NULL
                   AND (?3 IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) IS NULL
                        OR COALESCE(pt_ra.driver, json_extract(pt_ra.payload_json, '$.nativeThreadRef.driver')) = ?3)
                 LIMIT 1",
                params![native_session_id, tid.as_str(), expected_driver],
                |r| r.get(0),
            )
            .optional()?
        };
        if other_owner.is_some() {
            return Ok(Some(ThreadSkipReason::T3Owned));
        }
    }

    let native_t3_runs: i64 = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_runs
         WHERE thread_id = ?1 AND run_id NOT LIKE ?2",
        params![tid.as_str(), format!("{IMPORTER_PREFIX}%")],
        |r| r.get(0),
    )?;
    if native_t3_runs > 0 {
        return Ok(Some(ThreadSkipReason::Continued));
    }

    let active_runs: i64 = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_runs
         WHERE thread_id = ?1
           AND status NOT IN ('completed', 'failed', 'cancelled', 'interrupted')",
        [tid.as_str()],
        |r| r.get(0),
    )?;
    if active_runs > 0 {
        return Ok(Some(ThreadSkipReason::ActiveRun));
    }

    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub fn insert_event_if_absent(
    tx: &rusqlite::Transaction<'_>,
    ev_id: &str,
    aggregate_kind: &str,
    stream_id: &str,
    stream_version: i64,
    event_type: &str,
    occurred_at: &str,
    payload_str: &str,
) -> Result<Option<i64>> {
    let changed = tx.execute(
        "INSERT OR IGNORE INTO orchestration_events (
            event_id, aggregate_kind, stream_id, stream_version, event_type, occurred_at,
            command_id, causation_event_id, correlation_id, actor_kind, payload_json,
            metadata_json, application_event_version
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, NULL, NULL, 'server', ?7, '{}', 2)",
        params![
            ev_id,
            aggregate_kind,
            stream_id,
            stream_version,
            event_type,
            occurred_at,
            payload_str,
        ],
    )?;
    if changed > 0 {
        Ok(Some(tx.last_insert_rowid()))
    } else {
        Ok(None)
    }
}

/// Inserts a fresh `thread.created` anchor event at `MAX(stream_version) + 1` for an updated thread
/// so `subscribeThread`'s `getAgentReplayStats` sees `hasCreateEvent === true` and sends cached
/// clients a complete fresh thread snapshot from SQLite instead of stale incremental replay.
pub fn insert_thread_refresh_event(
    tx: &rusqlite::Transaction<'_>,
    tid: &str,
) -> Result<Option<i64>> {
    let payload_str: Option<String> = tx
        .query_row(
            "SELECT payload_json FROM orchestration_v2_projection_threads
             WHERE thread_id = ?1 AND deleted_at IS NULL",
            [tid],
            |r| r.get(0),
        )
        .optional()?;
    let Some(payload_str) = payload_str else {
        return Ok(None);
    };
    let ev_id = format!(
        "{IMPORTER_PREFIX}event:thread:{tid}:sync:{}",
        Uuid::new_v4()
    );
    let occurred_at = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let changed = tx.execute(
        "INSERT INTO orchestration_events (
            event_id, aggregate_kind, stream_id, stream_version, event_type, occurred_at,
            command_id, causation_event_id, correlation_id, actor_kind, payload_json,
            metadata_json, application_event_version
        )
        SELECT
            ?1,
            'thread',
            ?2,
            COALESCE(
                (SELECT MAX(stream_version) + 1
                 FROM orchestration_events
                 WHERE aggregate_kind = 'thread' AND stream_id = ?2),
                0
            ),
            'thread.created',
            ?3,
            NULL, NULL, NULL, 'server', ?4, '{}', 2",
        params![ev_id, tid, occurred_at, payload_str],
    )?;
    if changed > 0 {
        Ok(Some(tx.last_insert_rowid()))
    } else {
        Ok(None)
    }
}

pub fn bump_projection_watermark(
    tx: &rusqlite::Transaction<'_>,
    max_inserted_seq: i64,
    updated_at: &str,
) -> Result<()> {
    tx.execute(
        "INSERT INTO orchestration_v2_projection_metadata (
            projection_name, schema_version, last_sequence, updated_at
        ) VALUES ('thread-projections', 2, ?1, ?2)
        ON CONFLICT(projection_name) DO UPDATE SET
            last_sequence = MAX(orchestration_v2_projection_metadata.last_sequence, excluded.last_sequence),
            updated_at = excluded.updated_at
        WHERE excluded.last_sequence > orchestration_v2_projection_metadata.last_sequence",
        params![max_inserted_seq, updated_at],
    )?;
    Ok(())
}

fn execute_one_op(
    tx: &rusqlite::Transaction<'_>,
    op: &PreparedOp,
    effective_project_id: &T3ProjectId,
    metrics: &mut ApplyMetrics,
    inserted_thread_event_max_seq: &mut Option<i64>,
) -> Result<()> {
    match op {
        PreparedOp::InsertNewThread {
            tid,
            project_id,
            title,
            driver,
            runtime_mode,
            interaction_mode,
            pt_id,
            created,
            updated,
            archived_at,
            payload_json,
            is_child,
        } => {
            // If a concurrently created live project was adopted in Chunk 0, rewrite projectId.
            let (final_pid, final_payload) = if project_id != effective_project_id.as_str() {
                let mut v: Value = serde_json::from_str(payload_json)?;
                if let Some(obj) = v.as_object_mut() {
                    obj.insert(
                        "projectId".to_string(),
                        Value::String(effective_project_id.as_str().to_string()),
                    );
                }
                (effective_project_id.as_str(), serde_json::to_string(&v)?)
            } else {
                (project_id.as_str(), payload_json.clone())
            };

            let inserted = tx
                .execute(
                    "INSERT OR IGNORE INTO orchestration_v2_projection_threads (
                        thread_id, project_id, title, default_provider, runtime_mode, interaction_mode,
                        active_provider_thread_id, created_at, updated_at, archived_at, deleted_at,
                        payload_json, provider_instance_id, fork_run_ids_json
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL, ?11, ?12, NULL)",
                    params![
                        tid,
                        final_pid,
                        title,
                        driver,
                        runtime_mode,
                        interaction_mode,
                        pt_id,
                        created,
                        updated,
                        archived_at,
                        final_payload,
                        driver,
                    ],
                )
                .with_context(|| format!("inserting thread {tid}"))?;

            if let Some(seq) = insert_event_if_absent(
                tx,
                &event_id("thread", tid, "created"),
                "thread",
                tid,
                0,
                "thread.created",
                created,
                &final_payload,
            )? {
                *inserted_thread_event_max_seq =
                    Some(inserted_thread_event_max_seq.map_or(seq, |prev| prev.max(seq)));
            }

            if inserted > 0 {
                if *is_child {
                    metrics.child_threads_written += 1;
                } else {
                    metrics.thread_created = true;
                }
            }
        }
        PreparedOp::SyncExistingThread {
            tid,
            session_title,
            updated,
            git_branch,
            archived_at,
            incoming_prs,
            desired_fork,
            is_child,
        } => {
            // Always re-read live thread row inside TX so concurrent T3 renames / model switches /
            // PR links / unarchives are 100% preserved!
            let row: Option<(String, String, Option<String>, i64)> = tx
                .query_row(
                    "SELECT payload_json, updated_at, archived_at,
                            COALESCE(json_extract(payload_json, '$.titleRenamed'), 0)
                     FROM orchestration_v2_projection_threads
                     WHERE thread_id = ?1 AND deleted_at IS NULL",
                    [tid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .optional()?;
            let Some((existing_raw, existing_updated_at, existing_archived_col, renamed)) = row
            else {
                return Ok(());
            };
            let user_unarchived = tx
                .query_row(
                    "SELECT EXISTS(
                         SELECT 1 FROM orchestration_events
                         WHERE aggregate_kind = 'thread'
                           AND stream_id = ?1
                           AND event_type LIKE '%unarchive%'
                     )",
                    [tid],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(0)
                != 0;
            let mut effective_archived_col = existing_archived_col;
            let user_renamed_title = renamed != 0;
            let mut merged: Value = serde_json::from_str(&existing_raw)?;
            let mut changed = false;

            let existing_title = merged
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(session_title.as_str())
                .to_string();
            let effective_title = if user_renamed_title {
                existing_title
            } else {
                session_title.clone()
            };
            let monotonic_updated = if updated.as_str() > existing_updated_at.as_str() {
                updated.clone()
            } else {
                existing_updated_at
            };

            if let Some(obj) = merged.as_object_mut() {
                if !user_renamed_title
                    && obj.get("title").and_then(Value::as_str) != Some(effective_title.as_str())
                {
                    obj.insert("title".to_string(), Value::String(effective_title.clone()));
                    changed = true;
                }
                if obj.get("updatedAt").and_then(Value::as_str) != Some(monotonic_updated.as_str())
                {
                    obj.insert(
                        "updatedAt".to_string(),
                        Value::String(monotonic_updated.clone()),
                    );
                    changed = true;
                }
                if obj.get("branch").is_none_or(Value::is_null)
                    && let Some(b) = git_branch
                {
                    obj.insert("branch".to_string(), Value::String(b.clone()));
                    changed = true;
                }
                if !user_unarchived
                    && obj.get("archivedAt").is_none_or(Value::is_null)
                    && let Some(arch) = archived_at
                {
                    obj.insert("archivedAt".to_string(), Value::String(arch.clone()));
                    effective_archived_col = Some(arch.clone());
                    changed = true;
                }
                if let Some(fork_val) = desired_fork
                    && obj.get("forkedFrom") != Some(fork_val)
                {
                    obj.insert("forkedFrom".to_string(), fork_val.clone());
                    changed = true;
                }
                if let Some(inc_arr) = incoming_prs.as_array()
                    && !inc_arr.is_empty()
                {
                    let cur_prs = obj
                        .entry("pullRequests".to_string())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    if let Some(cur_arr) = cur_prs.as_array_mut() {
                        let existing_urls: HashSet<String> = cur_arr
                            .iter()
                            .filter_map(|p| {
                                p.get("url").and_then(Value::as_str).map(ToOwned::to_owned)
                            })
                            .collect();
                        for pr in inc_arr {
                            if let Some(u) = pr.get("url").and_then(Value::as_str)
                                && !existing_urls.contains(u)
                            {
                                cur_arr.push(pr.clone());
                                changed = true;
                            }
                        }
                    }
                }
            }
            if changed {
                let merged_str = serde_json::to_string(&merged)?;
                tx.execute(
                    "UPDATE orchestration_v2_projection_threads
                     SET title = ?1, updated_at = ?2, archived_at = ?3, payload_json = ?4
                     WHERE thread_id = ?5",
                    params![
                        effective_title,
                        monotonic_updated,
                        effective_archived_col,
                        merged_str,
                        tid
                    ],
                )?;
                if !*is_child {
                    metrics.thread_updated = true;
                }
            }
        }
        PreparedOp::UpsertProviderSession {
            ps_id,
            tid,
            driver,
            model,
            updated,
            payload_json,
        } => {
            metrics.provider_rows_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_provider_sessions (
                    provider_session_id, thread_id, provider, status, model, updated_at, payload_json, driver, provider_instance_id
                ) VALUES (?1, ?2, ?3, 'stopped', ?4, ?5, ?6, ?7, ?8)
                ON CONFLICT(provider_session_id) DO UPDATE SET
                    model = excluded.model,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_provider_sessions.payload_json <> excluded.payload_json",
                params![ps_id, tid, driver, model, updated, payload_json, driver, driver],
            )?;
        }
        PreparedOp::InsertProviderBinding { ps_id, tid } => {
            metrics.provider_rows_written += tx.execute(
                "INSERT OR IGNORE INTO orchestration_v2_projection_provider_session_bindings (
                    provider_session_id, thread_id
                ) VALUES (?1, ?2)",
                params![ps_id, tid],
            )?;
        }
        PreparedOp::UpsertProviderThread {
            pt_id,
            tid,
            ps_id,
            owner_node_id,
            driver,
            first_ord,
            last_ord,
            updated,
            payload_json,
        } => {
            metrics.provider_rows_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_provider_threads (
                    provider_thread_id, thread_id, owner_node_id, provider, provider_session_id,
                    status, first_run_ordinal, last_run_ordinal, updated_at, payload_json, driver, provider_instance_id
                ) VALUES (?1, ?2, ?3, ?4, ?5, 'idle', ?6, ?7, ?8, ?9, ?10, ?11)
                ON CONFLICT(provider_thread_id) DO UPDATE SET
                    owner_node_id = excluded.owner_node_id,
                    first_run_ordinal = excluded.first_run_ordinal,
                    last_run_ordinal = excluded.last_run_ordinal,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_provider_threads.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_provider_threads.owner_node_id IS NOT excluded.owner_node_id",
                params![
                    pt_id,
                    tid,
                    owner_node_id,
                    driver,
                    ps_id,
                    first_ord,
                    last_ord,
                    updated,
                    payload_json,
                    driver,
                    driver,
                ],
            )?;
        }
        PreparedOp::DeleteRowsBatch { tid, table, ids } => {
            if *table == PruneTable::Nodes {
                // Protect any node still referenced by a surviving (e.g. continued or disk-removed)
                // child thread so parent run shifts never leave child `owner_node_id` or
                // `forkedFrom.nodeId` dangling. Both queries start from indexed `n.thread_id = ?1`
                // and `orchestration_v2_projection_threads_root_thread_idx` / `subagents(thread_id)`
                // so no full-table JSON scan ever runs inside `BEGIN IMMEDIATE`.
                let mut protected: HashSet<String> = HashSet::new();
                {
                    let mut stmt = tx.prepare(
                        "SELECT DISTINCT n.node_id
                         FROM orchestration_v2_projection_nodes n
                         JOIN orchestration_v2_projection_provider_threads pt
                           ON pt.owner_node_id = n.node_id
                         JOIN orchestration_v2_projection_threads t
                           ON t.thread_id = pt.thread_id
                         WHERE n.thread_id = ?1
                           AND t.deleted_at IS NULL
                         UNION
                         SELECT DISTINCT json_extract(t.payload_json, '$.forkedFrom.nodeId')
                         FROM orchestration_v2_projection_threads t
                         WHERE (CASE WHEN json_valid(t.payload_json)
                                     THEN json_extract(t.payload_json, '$.lineage.rootThreadId') END) = ?1
                           AND t.deleted_at IS NULL
                           AND json_extract(t.payload_json, '$.forkedFrom.nodeId') IS NOT NULL
                           AND EXISTS (
                             SELECT 1 FROM orchestration_v2_projection_nodes n
                             WHERE n.thread_id = ?1
                               AND n.node_id = json_extract(t.payload_json, '$.forkedFrom.nodeId')
                           )
                         UNION
                         SELECT DISTINCT json_extract(t.payload_json, '$.forkedFrom.nodeId')
                         FROM orchestration_v2_projection_subagents s
                         JOIN orchestration_v2_projection_threads t
                           ON t.thread_id = s.child_thread_id
                         WHERE s.thread_id = ?1
                           AND t.deleted_at IS NULL
                           AND json_valid(t.payload_json)
                           AND json_extract(t.payload_json, '$.forkedFrom.nodeId') IS NOT NULL",
                    )?;
                    for row in stmt.query_map([tid], |r| r.get::<_, String>(0))? {
                        protected.insert(row?);
                    }
                }
                let (tbl, pk_col) = table.table_and_pk();
                let delete_sql =
                    format!("DELETE FROM {tbl} WHERE thread_id = ?1 AND {pk_col} = ?2");
                let mut del_stmt = tx.prepare(&delete_sql)?;
                let mut repoint_stmt = tx.prepare(
                    "UPDATE orchestration_v2_projection_nodes
                     SET provider_turn_id = CASE
                           WHEN provider_turn_id IS NOT NULL AND NOT EXISTS (
                             SELECT 1 FROM orchestration_v2_projection_provider_turns pt
                             WHERE pt.provider_turn_id = orchestration_v2_projection_nodes.provider_turn_id
                           ) THEN NULL ELSE provider_turn_id END,
                         run_id = CASE
                           WHEN run_id IS NOT NULL AND NOT EXISTS (
                             SELECT 1 FROM orchestration_v2_projection_runs r
                             WHERE r.run_id = orchestration_v2_projection_nodes.run_id
                           ) THEN NULL ELSE run_id END
                     WHERE thread_id = ?1 AND node_id = ?2",
                )?;
                for id in ids {
                    if protected.contains(id) {
                        repoint_stmt.execute(params![tid, id])?;
                    } else if is_importer_id(id) {
                        metrics.stale_rows_pruned += del_stmt.execute(params![tid, id])?;
                    }
                }
            } else {
                let (tbl, pk_col) = table.table_and_pk();
                let delete_sql =
                    format!("DELETE FROM {tbl} WHERE thread_id = ?1 AND {pk_col} = ?2");
                let mut del_stmt = tx.prepare(&delete_sql)?;
                for id in ids {
                    if is_importer_id(id) {
                        metrics.stale_rows_pruned += del_stmt.execute(params![tid, id])?;
                    }
                }
            }
        }
        PreparedOp::UpsertRun {
            r_id,
            tid,
            ordinal,
            driver,
            pt_id,
            started,
            completed,
            payload_json,
            model_anchor,
        } => {
            metrics.runs_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_runs (
                    run_id, thread_id, ordinal, provider, provider_thread_id, status,
                    requested_at, completed_at, payload_json, provider_instance_id, model_anchor
                ) VALUES (?1, ?2, ?3, ?4, ?5, 'completed', ?6, ?7, ?8, ?9, ?10)
                ON CONFLICT(run_id) DO UPDATE SET
                    ordinal = excluded.ordinal,
                    completed_at = excluded.completed_at,
                    payload_json = excluded.payload_json,
                    model_anchor = excluded.model_anchor
                WHERE orchestration_v2_projection_runs.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_runs.ordinal <> excluded.ordinal",
                params![
                    r_id,
                    tid,
                    ordinal,
                    driver,
                    pt_id,
                    started,
                    completed,
                    payload_json,
                    driver,
                    model_anchor,
                ],
            )?;
        }
        PreparedOp::UpsertRunAttempt {
            att_id,
            tid,
            r_id,
            root_nid,
            driver,
            pt_id,
            pturn_id,
            payload_json,
        } => {
            metrics.attempts_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_run_attempts (
                    attempt_id, thread_id, run_id, attempt_ordinal, root_node_id, provider,
                    provider_thread_id, provider_turn_id, status, payload_json, provider_instance_id
                ) VALUES (?1, ?2, ?3, 1, ?4, ?5, ?6, ?7, 'completed', ?8, ?9)
                ON CONFLICT(attempt_id) DO UPDATE SET
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_run_attempts.payload_json <> excluded.payload_json",
                params![
                    att_id,
                    tid,
                    r_id,
                    root_nid,
                    driver,
                    pt_id,
                    pturn_id,
                    payload_json,
                    driver,
                ],
            )?;
        }
        PreparedOp::UpsertProviderTurn {
            pturn_id,
            tid,
            pt_id,
            root_nid,
            att_id,
            ordinal,
            started,
            completed,
            payload_json,
        } => {
            metrics.provider_turns_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_provider_turns (
                    provider_turn_id, thread_id, provider_thread_id, node_id, run_attempt_id,
                    ordinal, status, started_at, completed_at, payload_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'completed', ?7, ?8, ?9)
                ON CONFLICT(provider_turn_id) DO UPDATE SET
                    completed_at = excluded.completed_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_provider_turns.payload_json <> excluded.payload_json",
                params![
                    pturn_id,
                    tid,
                    pt_id,
                    root_nid,
                    att_id,
                    ordinal,
                    started,
                    completed,
                    payload_json,
                ],
            )?;
        }
        PreparedOp::UpsertNode {
            nid,
            tid,
            r_id,
            parent_nid,
            root_nid,
            kind,
            status,
            pt_id,
            pturn_id,
            started,
            completed,
            payload_json,
        } => {
            metrics.nodes_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_nodes (
                    node_id, thread_id, run_id, parent_node_id, root_node_id, kind, status,
                    provider_thread_id, provider_turn_id, runtime_request_id, checkpoint_scope_id,
                    started_at, completed_at, payload_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, NULL, NULL, ?10, ?11, ?12)
                ON CONFLICT(node_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    provider_turn_id = excluded.provider_turn_id,
                    status = excluded.status,
                    completed_at = excluded.completed_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_nodes.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_nodes.provider_turn_id IS NOT excluded.provider_turn_id",
                params![
                    nid,
                    tid,
                    r_id,
                    parent_nid,
                    root_nid,
                    kind,
                    status,
                    pt_id,
                    pturn_id,
                    started,
                    completed,
                    payload_json,
                ],
            )?;
        }
        PreparedOp::UpsertMessage {
            mid,
            tid,
            r_id,
            nid,
            role,
            created,
            updated,
            payload_json,
            search_text,
            cjk_bigrams,
        } => {
            metrics.messages_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_messages (
                    message_id, thread_id, run_id, node_id, role, streaming,
                    created_at, updated_at, payload_json, search_text, cjk_bigrams
                ) VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?7, ?8, ?9, ?10)
                ON CONFLICT(message_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    node_id = excluded.node_id,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json,
                    search_text = excluded.search_text,
                    cjk_bigrams = excluded.cjk_bigrams
                WHERE orchestration_v2_projection_messages.payload_json <> excluded.payload_json",
                params![
                    mid,
                    tid,
                    r_id,
                    nid,
                    role,
                    created,
                    updated,
                    payload_json,
                    search_text,
                    cjk_bigrams,
                ],
            )?;
        }
        PreparedOp::UpsertTurnItem {
            iid,
            tid,
            r_id,
            nid,
            pt_id,
            pturn_id,
            ordinal,
            item_type,
            status,
            updated,
            payload_json,
        } => {
            metrics.turn_items_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_turn_items (
                    turn_item_id, thread_id, run_id, node_id, provider_thread_id, provider_turn_id,
                    parent_item_id, ordinal, type, status, updated_at, payload_json, inline_work_output
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8, ?9, ?10, ?11, 0)
                ON CONFLICT(turn_item_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    node_id = excluded.node_id,
                    provider_turn_id = excluded.provider_turn_id,
                    ordinal = excluded.ordinal,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_turn_items.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_turn_items.ordinal <> excluded.ordinal
                   OR orchestration_v2_projection_turn_items.provider_turn_id IS NOT excluded.provider_turn_id",
                params![
                    iid,
                    tid,
                    r_id,
                    nid,
                    pt_id,
                    pturn_id,
                    ordinal,
                    item_type,
                    status,
                    updated,
                    payload_json,
                ],
            )?;

            let existing_ord: Option<i64> = tx
                .query_row(
                    "SELECT ordinal FROM orchestration_v2_turn_item_positions
                     WHERE thread_id = ?1 AND turn_item_id = ?2",
                    params![tid, iid],
                    |r| r.get(0),
                )
                .optional()?;
            if existing_ord != Some(*ordinal) {
                tx.execute(
                    "DELETE FROM orchestration_v2_turn_item_positions
                     WHERE thread_id = ?1 AND ordinal = ?2 AND turn_item_id LIKE ?3",
                    params![tid, ordinal, format!("{IMPORTER_PREFIX}%")],
                )?;
                tx.execute(
                    "INSERT INTO orchestration_v2_turn_item_positions (thread_id, turn_item_id, ordinal)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(thread_id, turn_item_id) DO UPDATE SET ordinal = excluded.ordinal",
                    params![tid, iid, ordinal],
                )?;
            }
        }
        PreparedOp::UpsertPlan {
            pid,
            tid,
            r_id,
            nid,
            kind,
            status,
            payload_json,
        } => {
            metrics.plans_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_plans (
                    plan_id, thread_id, run_id, node_id, kind, status, payload_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                ON CONFLICT(plan_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    node_id = excluded.node_id,
                    status = excluded.status,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_plans.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_plans.run_id IS NOT excluded.run_id
                   OR orchestration_v2_projection_plans.node_id <> excluded.node_id",
                params![pid, tid, r_id, nid, kind, status, payload_json],
            )?;
        }
        PreparedOp::UpsertSubagent {
            sa_id,
            tid,
            r_id,
            parent_nid,
            driver,
            child_pt_id,
            child_tid,
            status,
            started,
            completed,
            payload_json,
        } => {
            metrics.subagents_written += tx.execute(
                "INSERT INTO orchestration_v2_projection_subagents (
                    subagent_id, thread_id, run_id, parent_node_id, provider,
                    provider_thread_id, child_thread_id, origin, status,
                    started_at, completed_at, updated_at, payload_json,
                    driver, provider_instance_id, completion_delivery_state
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'provider_native', ?8, ?9, ?10, ?11, ?12, ?13, ?14, NULL)
                ON CONFLICT(subagent_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    parent_node_id = excluded.parent_node_id,
                    status = excluded.status,
                    completed_at = excluded.completed_at,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                WHERE orchestration_v2_projection_subagents.payload_json <> excluded.payload_json
                   OR orchestration_v2_projection_subagents.run_id IS NOT excluded.run_id
                   OR orchestration_v2_projection_subagents.parent_node_id <> excluded.parent_node_id",
                params![
                    sa_id,
                    tid,
                    r_id,
                    parent_nid,
                    driver,
                    child_pt_id,
                    child_tid,
                    status,
                    started,
                    completed,
                    completed,
                    payload_json,
                    driver,
                    driver,
                ],
            )?;
        }
    }
    Ok(())
}

/// Partitions `ops` into bounded `(start, end)` ranges respecting `ONLINE_MAX_OPS_PER_CHUNK`
/// and `ONLINE_MAX_BYTES_PER_CHUNK` (or 1 single chunk in `ApplyMode::Offline`).
fn partition_chunks(ops: &[PreparedOp], mode: ApplyMode) -> Vec<(usize, usize)> {
    if ops.is_empty() {
        return Vec::new();
    }
    if mode == ApplyMode::Offline {
        return vec![(0, ops.len())];
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < ops.len() {
        let mut end = start;
        let mut bytes = 0usize;
        while end < ops.len() {
            let cost = ops[end].byte_cost();
            if end > start
                && (end - start >= ONLINE_MAX_OPS_PER_CHUNK
                    || bytes + cost > ONLINE_MAX_BYTES_PER_CHUNK)
            {
                break;
            }
            bytes += cost;
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

pub enum ChunkedExecOutcome {
    Applied {
        metrics: ApplyMetrics,
        effective_project_id: T3ProjectId,
        /// Every thread ID (top-level and child subagent threads) that had >= 1 DB mutation.
        mutated_threads: Vec<String>,
        chunk_count: usize,
    },
    Skipped {
        reason: ThreadSkipReason,
        /// Non-zero if an earlier chunk already committed before a guard tripped mid-batch.
        committed_before_skip: ApplyMetrics,
        effective_project_id: T3ProjectId,
    },
}

#[allow(clippy::too_many_arguments)]
pub fn execute_prepared_ops<F>(
    conn: &mut Connection,
    ops: &[PreparedOp],
    top_tid: &T3ThreadId,
    native_session_id: &str,
    was_new_thread: bool,
    race_window: Option<&T3OwnedRaceWindow>,
    initial_project_id: &T3ProjectId,
    ws_candidates: (&str, Option<&str>),
    mode: ApplyMode,
    expected_migration_id: Option<i64>,
    strict_schema: bool,
    allow_untested_schema: bool,
    updated_at_str: &str,
    mut ensure_project_fn: F,
) -> Result<ChunkedExecOutcome>
where
    F: FnMut(&rusqlite::Transaction<'_>, &T3ProjectId) -> Result<bool>,
{
    let chunks = partition_chunks(ops, mode);
    if chunks.is_empty() {
        return Ok(ChunkedExecOutcome::Applied {
            metrics: ApplyMetrics::default(),
            effective_project_id: initial_project_id.clone(),
            mutated_threads: Vec::new(),
            chunk_count: 0,
        });
    }

    let mut total_metrics = ApplyMetrics::default();
    let mut effective_project_id = initial_project_id.clone();
    let mut mutated_thread_set: HashSet<String> = HashSet::new();
    let mut mutated_threads: Vec<String> = Vec::new();

    for (chunk_idx, (start, end)) in chunks.iter().copied().enumerate() {
        if mode == ApplyMode::Online && chunk_idx > 0 {
            std::thread::sleep(Duration::from_millis(ONLINE_INTER_CHUNK_YIELD_MS));
        }

        let is_first = chunk_idx == 0;
        let is_last = chunk_idx + 1 == chunks.len();
        let slice = &ops[start..end];
        let mut chunk_project_id = effective_project_id.clone();

        let step = run_immediate_tx_with_retry(conn, |tx| {
            // Re-check schema migration inside every TX (comparing against start migration ID!).
            check_schema_version_fast(
                tx,
                expected_migration_id,
                strict_schema,
                allow_untested_schema,
            )?;

            // Re-verify top-level Deleted / T3Owned (all instances!) / Continued / ActiveRun guards.
            if let Some(reason) = check_thread_write_guard_windowed(
                tx,
                top_tid,
                native_session_id,
                is_first && was_new_thread,
                race_window,
            )? {
                return Ok(ChunkedExecOutcome::Skipped {
                    reason,
                    committed_before_skip: total_metrics.clone(),
                    effective_project_id: chunk_project_id.clone(),
                });
            }

            let mut chunk_metrics = ApplyMetrics::default();
            let mut max_thread_event_seq: Option<i64> = None;
            let mut chunk_mutated_tids: Vec<String> = Vec::new();

            if is_first {
                // Resolve project inside Chunk 0 using pre-canonicalized paths (ZERO fs syscalls in TX!).
                let existing_thread_project: Option<String> = tx
                    .query_row(
                        "SELECT project_id FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
                        [top_tid.as_str()],
                        |r| r.get(0),
                    )
                    .optional()?;

                if let Some(existing_pid) = existing_thread_project {
                    chunk_project_id = T3ProjectId::new(existing_pid)?;
                    if chunk_project_id == *initial_project_id {
                        chunk_metrics.project_created = ensure_project_fn(tx, &chunk_project_id)?;
                    }
                } else {
                    let live_pid: Option<String> = if let Some(cws) = ws_candidates.1 {
                        tx.query_row(
                            "SELECT project_id FROM projection_projects
                             WHERE deleted_at IS NULL AND (workspace_root = ?1 OR workspace_root = ?2)
                             ORDER BY created_at ASC, project_id ASC LIMIT 1",
                            params![ws_candidates.0, cws],
                            |r| r.get(0),
                        )
                        .optional()?
                    } else {
                        tx.query_row(
                            "SELECT project_id FROM projection_projects
                             WHERE deleted_at IS NULL AND workspace_root = ?1
                             ORDER BY created_at ASC, project_id ASC LIMIT 1",
                            [ws_candidates.0],
                            |r| r.get(0),
                        )
                        .optional()?
                    };
                    if let Some(pid) = live_pid {
                        chunk_project_id = T3ProjectId::new(pid)?;
                    } else {
                        chunk_project_id = initial_project_id.clone();
                        chunk_metrics.project_created = ensure_project_fn(tx, &chunk_project_id)?;
                    }
                }
            }

            // Track child threads skipped inside this chunk if any became deleted/continued/active.
            let mut skipped_child_tids: HashSet<String> = HashSet::new();
            let mut checked_child_tids: HashSet<String> = HashSet::new();

            for op in slice {
                let op_tid = op.thread_id();
                if op_tid != top_tid.as_str() {
                    if !checked_child_tids.contains(op_tid) {
                        checked_child_tids.insert(op_tid.to_string());
                        if let Ok(ctid) = T3ThreadId::new(op_tid.to_string())
                            && check_thread_write_guard(tx, &ctid, "", false)?.is_some()
                        {
                            skipped_child_tids.insert(op_tid.to_string());
                        }
                    }
                    if skipped_child_tids.contains(op_tid) {
                        continue;
                    }
                }
                let before_muts = chunk_metrics.total_mutations();
                execute_one_op(
                    tx,
                    op,
                    &chunk_project_id,
                    &mut chunk_metrics,
                    &mut max_thread_event_seq,
                )?;
                if chunk_metrics.total_mutations() > before_muts {
                    chunk_mutated_tids.push(op_tid.to_string());
                }
            }

            // In Offline mode, insert the refresh anchor here at the end of the single transaction
            // for every updated existing thread (in Online mode, anchors are written AFTER
            // `notify_thread_live` so their sequence is strictly higher than the live notify event!).
            if mode == ApplyMode::Offline && is_last {
                let mut offline_anchors: HashSet<String> = mutated_thread_set.clone();
                for t in &chunk_mutated_tids {
                    offline_anchors.insert(t.clone());
                }
                if was_new_thread {
                    offline_anchors.remove(top_tid.as_str());
                }
                for anchor_tid in offline_anchors {
                    if let Some(seq) = insert_thread_refresh_event(tx, &anchor_tid)? {
                        max_thread_event_seq =
                            Some(max_thread_event_seq.map_or(seq, |prev| prev.max(seq)));
                    }
                }
            }

            if let Some(max_seq) = max_thread_event_seq {
                bump_projection_watermark(tx, max_seq, updated_at_str)?;
            }

            Ok(ChunkedExecOutcome::Applied {
                metrics: chunk_metrics,
                effective_project_id: chunk_project_id.clone(),
                mutated_threads: chunk_mutated_tids,
                chunk_count: chunks.len(),
            })
        })?;

        match step {
            ChunkedExecOutcome::Skipped {
                reason,
                committed_before_skip,
                effective_project_id: pid,
            } => {
                return Ok(ChunkedExecOutcome::Skipped {
                    reason,
                    committed_before_skip,
                    effective_project_id: pid,
                });
            }
            ChunkedExecOutcome::Applied {
                metrics: cm,
                effective_project_id: pid,
                mutated_threads: cm_tids,
                ..
            } => {
                total_metrics.merge(&cm);
                effective_project_id = pid;
                for t in cm_tids {
                    if mutated_thread_set.insert(t.clone()) {
                        mutated_threads.push(t);
                    }
                }
            }
        }
    }

    Ok(ChunkedExecOutcome::Applied {
        metrics: total_metrics,
        effective_project_id,
        mutated_threads,
        chunk_count: chunks.len(),
    })
}

/// Writes `thread.created` refresh anchors for every mutated thread (top-level AND child subagent
/// threads, plus multi-chunk new threads) in a single tiny transaction AFTER `notify_thread_live`
/// has run, guaranteeing every anchor's sequence is strictly higher than the live notify event.
pub fn write_post_notify_refresh_anchors(
    conn: &mut Connection,
    thread_ids: &[String],
    expected_migration_id: Option<i64>,
    strict_schema: bool,
    allow_untested_schema: bool,
) -> Result<()> {
    if thread_ids.is_empty() {
        return Ok(());
    }
    let now_str = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    run_immediate_tx_with_retry(conn, |tx| {
        check_schema_version_fast(
            tx,
            expected_migration_id,
            strict_schema,
            allow_untested_schema,
        )?;
        let mut max_seq: Option<i64> = None;
        for tid in thread_ids {
            if let Some(seq) = insert_thread_refresh_event(tx, tid)? {
                max_seq = Some(max_seq.map_or(seq, |prev| prev.max(seq)));
            }
        }
        if let Some(s) = max_seq {
            bump_projection_watermark(tx, s, &now_str)?;
        }
        Ok(())
    })
}
