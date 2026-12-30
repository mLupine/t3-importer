use std::collections::{HashMap, HashSet};

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::claude::path_guard::canonicalize_clean;
use crate::id::{
    attempt_id, event_id, item_node_id, message_id, plan_id,
    project_id as deterministic_project_id, provider_session_id, provider_thread_id,
    provider_turn_id, root_node_id, run_id, run_item_ordinal, subagent_id,
    subagent_provider_thread_id, subagent_thread_id, turn_item_id,
};
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalItem, CanonicalSession, ModelSelection,
    T3ProjectId, T3ThreadId,
};
use crate::plan::{PlanOptions, SessionPlan};
use crate::t3::artifacts::{format_artifacts_notice, sync_sidecar_artifacts};
use crate::t3::attachments::materialize_attachment;
use crate::t3::chunked::{
    ChunkedExecOutcome, ExistingThreadCache, PreparedOp, PruneTable, T3OwnedRaceWindow,
    WriteCollector, check_thread_write_guard, execute_prepared_ops, insert_event_if_absent,
    run_immediate_tx_with_retry, write_post_notify_refresh_anchors,
};
use crate::t3::notify::{ensure_project_online, notify_project_live, notify_thread_live};
use crate::t3::settings::merge_project_settings;
use crate::t3::{ApplyMode, T3Paths, check_schema_version_fast, current_migration_id};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApplyMetrics {
    pub project_created: bool,
    pub thread_created: bool,
    pub thread_updated: bool,
    pub provider_rows_written: usize,
    pub runs_written: usize,
    pub attempts_written: usize,
    pub provider_turns_written: usize,
    pub nodes_written: usize,
    pub messages_written: usize,
    pub turn_items_written: usize,
    pub plans_written: usize,
    pub subagents_written: usize,
    pub child_threads_written: usize,
    pub stale_rows_pruned: usize,
    pub attachments_written: usize,
    pub artifacts_copied: usize,
    pub settings_updated: bool,
}

impl ApplyMetrics {
    pub fn total_mutations(&self) -> usize {
        usize::from(self.project_created)
            + usize::from(self.thread_created)
            + usize::from(self.thread_updated)
            + self.provider_rows_written
            + self.runs_written
            + self.attempts_written
            + self.provider_turns_written
            + self.nodes_written
            + self.messages_written
            + self.turn_items_written
            + self.plans_written
            + self.subagents_written
            + self.child_threads_written
            + self.stale_rows_pruned
            + self.attachments_written
            + self.artifacts_copied
            + usize::from(self.settings_updated)
    }

    pub fn merge(&mut self, other: &Self) {
        self.project_created |= other.project_created;
        self.thread_created |= other.thread_created;
        self.thread_updated |= other.thread_updated;
        self.provider_rows_written += other.provider_rows_written;
        self.runs_written += other.runs_written;
        self.attempts_written += other.attempts_written;
        self.provider_turns_written += other.provider_turns_written;
        self.nodes_written += other.nodes_written;
        self.messages_written += other.messages_written;
        self.turn_items_written += other.turn_items_written;
        self.plans_written += other.plans_written;
        self.subagents_written += other.subagents_written;
        self.child_threads_written += other.child_threads_written;
        self.stale_rows_pruned += other.stale_rows_pruned;
        self.attachments_written += other.attachments_written;
        self.artifacts_copied += other.artifacts_copied;
        self.settings_updated |= other.settings_updated;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplyResult {
    pub plan: SessionPlan,
    pub metrics: ApplyMetrics,
    pub effective_action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_notified: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Applies one planned session using offline single-transaction defaults (backwards-compatible helper).
pub fn apply_session(
    conn: &mut Connection,
    paths: &T3Paths,
    session: &CanonicalSession,
    plan: &SessionPlan,
    opts: &PlanOptions,
    dry_run: bool,
) -> Result<ApplyResult> {
    apply_session_with_policy(
        conn,
        paths,
        session,
        plan,
        opts,
        dry_run,
        ApplyMode::Offline,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn apply_session_with_mode(
    conn: &mut Connection,
    paths: &T3Paths,
    session: &CanonicalSession,
    plan: &SessionPlan,
    opts: &PlanOptions,
    dry_run: bool,
    mode: ApplyMode,
    strict_schema: bool,
) -> Result<ApplyResult> {
    apply_session_with_policy(
        conn,
        paths,
        session,
        plan,
        opts,
        dry_run,
        mode,
        strict_schema,
        false,
    )
}

/// Applies one planned session into `statev2.sqlite` + atomic attachments/artifacts/settings.
///
/// Online concurrency guarantees:
/// 1. All JSON serialization, FTS text extraction, path canonicalization, and existing-row diffing
///    run OUTSIDE `BEGIN IMMEDIATE` on lock-free WAL reads.
/// 2. Unchanged sessions take ZERO SQLite write lock (0.00 ms).
/// 3. Mutating sessions in `ApplyMode::Online` execute in bounded short `BEGIN IMMEDIATE` chunks
///    (~80 ops / ~1 MB per chunk, yielding between chunks) so T3 Code's 5 s `busy_timeout` is
///    never starved — even for 100+ MB sessions.
/// 4. Every chunk re-verifies schema compatibility and `Deleted`/`T3Owned` (all provider instances)/
///    `Continued`/`ActiveRun` guards inside `BEGIN IMMEDIATE`.
/// 5. In `ApplyMode::Online`, newly needed projects are created via `t3 project add` when on disk
///    and every created/updated thread is published through T3's live server (`t3 thread configure`)
///    so connected sidebars show changes immediately; a `thread.created` refresh anchor is then
///    written for every mutated thread (top-level and child subagent threads) AFTER live notify so
///    reconnecting/reopening an open thread tab loads a fresh full snapshot (unless a subsequent
///    live event on that thread moved the tab's cursor past the anchor).
#[allow(clippy::too_many_arguments)]
pub fn apply_session_with_policy(
    conn: &mut Connection,
    paths: &T3Paths,
    session: &CanonicalSession,
    plan: &SessionPlan,
    opts: &PlanOptions,
    dry_run: bool,
    mode: ApplyMode,
    strict_schema: bool,
    allow_untested_schema: bool,
) -> Result<ApplyResult> {
    let mut warnings = session.warnings.clone();

    if !plan.action.is_mutating() {
        return Ok(ApplyResult {
            effective_action: plan.action.label().to_string(),
            plan: plan.clone(),
            metrics: ApplyMetrics::default(),
            live_notified: None,
            warnings,
            error: None,
        });
    }

    // Capture rowid + timestamp race window BEFORE our lock-free pre-check so Chunk 0's
    // `BEGIN IMMEDIATE` guard only inspects rows inserted/updated since this point.
    let race_window = T3OwnedRaceWindow::capture(conn)?;

    // Fast lock-free pre-check of write guards BEFORE copying attachments/artifacts so a raced
    // thread doesn't even leave stray attachment files behind.
    if let Some(reason) = check_thread_write_guard(
        conn,
        &plan.target_thread_id,
        session.native_session_id.as_str(),
        true,
    )? {
        return Ok(ApplyResult {
            plan: plan.clone(),
            metrics: ApplyMetrics::default(),
            effective_action: reason.label().to_string(),
            live_notified: None,
            warnings,
            error: None,
        });
    }

    let mut pre_metrics = ApplyMetrics::default();

    // 1. Sync sidecar artifacts atomically before DB commit so notice links point to real files.
    let synced_artifacts = if opts.import_artifacts {
        let synced = sync_sidecar_artifacts(
            paths,
            session.source,
            &session.native_session_id,
            &session.sidecar_artifacts,
            dry_run,
        )?;
        pre_metrics.artifacts_copied = synced.iter().filter(|s| s.copied).count();
        synced
    } else {
        Vec::new()
    };
    let artifacts_notice = format_artifacts_notice(&synced_artifacts);

    // 2. Materialize all attachments atomically (content-addressed temp+rename).
    let mut attachment_refs: HashMap<String, AttachmentWireRef> = HashMap::new();
    materialize_session_attachments(
        paths,
        &plan.target_thread_id,
        session,
        dry_run,
        &mut attachment_refs,
        &mut pre_metrics,
    )?;

    let mut effective_plan = plan.clone();
    let mut metrics = pre_metrics;
    let mut live_notified = None;
    let mut post_notify_anchor_tids: Vec<String> = Vec::new();
    let expected_migration_id = if !dry_run {
        Some(current_migration_id(conn)?)
    } else {
        None
    };

    // 3a. Pre-canonicalize workspace root OUTSIDE any write lock!
    let ws = session.project_root.to_string_lossy().to_string();
    let canon_ws = canonicalize_clean(&session.project_root)
        .ok()
        .map(|p| p.to_string_lossy().to_string());

    // Resolve project read-only first; if missing and online (non-dry-run) on an existing directory,
    // ask the live T3 server to add the project natively so connected clients get `project.created` live.
    let mut resolved_project =
        find_live_project_readonly(conn, &plan.target_thread_id, &ws, canon_ws.as_deref())?;
    if !dry_run
        && resolved_project.is_none()
        && mode == ApplyMode::Online
        && session.project_root.is_dir()
        && ensure_project_online(paths, &session.project_root)
    {
        resolved_project =
            find_live_project_readonly(conn, &plan.target_thread_id, &ws, canon_ws.as_deref())?;
    }

    let (initial_project_id, project_needs_write) = match resolved_project {
        Some((pid, needs_undelete)) => (pid, needs_undelete),
        None => (deterministic_project_id(&ws), true),
    };
    effective_plan.target_project_id = initial_project_id.clone();

    // 3b. Prepare & diff ALL rows OUTSIDE `BEGIN IMMEDIATE` (lock-free WAL read snapshot!).
    //     Running the exact same `WriteCollector` in `--dry-run` ensures dry-run accurately reports
    //     `noop` vs `updated` vs `created` on content-only edits with zero heuristics!
    let was_new_thread;
    let ops = {
        let mut collector = WriteCollector::new(conn);
        let mut dummy_metrics = ApplyMetrics::default();
        was_new_thread = !collector
            .cache_for(plan.target_thread_id.as_str())?
            .thread_exists;
        prepare_thread_tree(
            &mut collector,
            session,
            &initial_project_id,
            &plan.target_thread_id,
            None,
            artifacts_notice.as_deref(),
            &attachment_refs,
            &mut dummy_metrics,
        )?;
        collector.ops
    };

    if !dry_run {
        // 3c. Zero-lock fast path: if nothing in DB needs writing, NEVER take `BEGIN IMMEDIATE`!
        let updated_str = ts_str(session.updated_at);
        if !ops.is_empty() {
            let exec_outcome = execute_prepared_ops(
                conn,
                &ops,
                &plan.target_thread_id,
                session.native_session_id.as_str(),
                was_new_thread,
                Some(&race_window),
                &initial_project_id,
                (ws.as_str(), canon_ws.as_deref()),
                mode,
                expected_migration_id,
                strict_schema,
                allow_untested_schema,
                &updated_str,
                |tx, pid| ensure_project_row(tx, pid, session),
            )?;
            match exec_outcome {
                ChunkedExecOutcome::Skipped {
                    reason,
                    committed_before_skip,
                    effective_project_id,
                } => {
                    effective_plan.target_project_id = effective_project_id;
                    if committed_before_skip.total_mutations() > 0 {
                        metrics.merge(&committed_before_skip);
                        warnings.push(format!(
                            "thread guard `{}` tripped mid-import after earlier chunk(s) already committed",
                            reason.label()
                        ));
                        return Ok(ApplyResult {
                            plan: effective_plan,
                            metrics,
                            effective_action: format!("partial_{}", reason.label()),
                            live_notified: None,
                            warnings,
                            error: None,
                        });
                    }
                    return Ok(ApplyResult {
                        plan: effective_plan,
                        metrics: ApplyMetrics::default(),
                        effective_action: reason.label().to_string(),
                        live_notified: None,
                        warnings,
                        error: None,
                    });
                }
                ChunkedExecOutcome::Applied {
                    metrics: tx_metrics,
                    effective_project_id,
                    mutated_threads,
                    chunk_count,
                } => {
                    metrics.merge(&tx_metrics);
                    effective_plan.target_project_id = effective_project_id;
                    if mode == ApplyMode::Online {
                        for t in mutated_threads {
                            let needs_anchor = !was_new_thread
                                || chunk_count > 1
                                || t != plan.target_thread_id.as_str();
                            if needs_anchor {
                                post_notify_anchor_tids.push(t);
                            }
                        }
                    }
                }
            }
        } else if project_needs_write {
            let proj_created = run_immediate_tx_with_retry(conn, |tx| {
                check_schema_version_fast(
                    tx,
                    expected_migration_id,
                    strict_schema,
                    allow_untested_schema,
                )?;
                ensure_project_row(tx, &initial_project_id, session)
            })?;
            metrics.project_created = proj_created;
        }
    } else {
        metrics.project_created = project_needs_write;
        for op in &ops {
            op.tally_dry_run(&mut metrics);
        }
    }

    // 4. Non-destructively merge per-project settings into settings.json.
    if opts.import_settings
        && let Some(proj_settings) = &session.project_settings
    {
        match merge_project_settings(
            paths,
            &effective_plan.target_project_id,
            proj_settings,
            dry_run,
        ) {
            Ok(outcome) => {
                metrics.settings_updated = outcome.changed;
            }
            Err(err) if !dry_run && metrics.total_mutations() > 0 => {
                warnings.push(format!(
                    "settings.json merge skipped after DB commit: {err:#}"
                ));
            }
            Err(err) => return Err(err),
        }
    }

    // 5. In Online mode, publish created/updated threads through T3's live server FIRST,
    //    then write post-notify `thread.created` refresh anchors for every mutated thread
    //    (top-level AND child subagent threads) so each anchor's sequence is strictly higher
    //    than the live `thread.model-selection-updated` event!
    if !dry_run && mode == ApplyMode::Online && metrics.total_mutations() > 0 {
        if metrics.project_created {
            let _ = notify_project_live(
                paths,
                &effective_plan.target_project_id,
                &session.project_title,
            );
        }
        match notify_thread_live(paths, conn, &plan.target_thread_id) {
            Ok(()) => live_notified = Some(true),
            Err(msg) => {
                live_notified = Some(false);
                warnings.push(format!("live T3 server notification failed: {msg}"));
            }
        }
        if !post_notify_anchor_tids.is_empty()
            && let Err(err) = write_post_notify_refresh_anchors(
                conn,
                &post_notify_anchor_tids,
                expected_migration_id,
                strict_schema,
                allow_untested_schema,
            )
        {
            warnings.push(format!("post-notify refresh anchor failed: {err:#}"));
        }
    }

    let effective_action = if metrics.total_mutations() == 0 {
        "noop".to_string()
    } else if metrics.thread_created {
        "created".to_string()
    } else {
        "updated".to_string()
    };

    Ok(ApplyResult {
        plan: effective_plan,
        metrics,
        effective_action,
        live_notified,
        warnings,
        error: None,
    })
}

/// Lock-free WAL lookup of the project to target before entering `BEGIN IMMEDIATE`.
/// Returns `Some((project_id, needs_undelete))` or `None` if a new project must be created.
fn find_live_project_readonly(
    conn: &Connection,
    tid: &T3ThreadId,
    ws: &str,
    canon_ws: Option<&str>,
) -> Result<Option<(T3ProjectId, bool)>> {
    let existing_thread_pid: Option<String> = conn
        .query_row(
            "SELECT project_id FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
            [tid.as_str()],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(pid_s) = existing_thread_pid {
        let deleted: Option<Option<String>> = conn
            .query_row(
                "SELECT deleted_at FROM projection_projects WHERE project_id = ?1",
                [pid_s.as_str()],
                |r| r.get(0),
            )
            .optional()?;
        let needs_undelete = matches!(deleted, None | Some(Some(_)));
        return Ok(Some((T3ProjectId::new(pid_s)?, needs_undelete)));
    }

    let mut stmt = conn.prepare(
        "SELECT project_id, workspace_root FROM projection_projects
         WHERE deleted_at IS NULL
         ORDER BY created_at ASC, project_id ASC",
    )?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
    for row in rows {
        let (pid, row_ws) = row?;
        if row_ws == ws || canon_ws == Some(row_ws.as_str()) {
            return Ok(Some((T3ProjectId::new(pid)?, false)));
        }
        if let Some(cws) = canon_ws
            && canonicalize_clean(std::path::Path::new(&row_ws))
                .ok()
                .is_some_and(|p| p.to_string_lossy() == cws)
        {
            return Ok(Some((T3ProjectId::new(pid)?, false)));
        }
    }
    Ok(None)
}

#[derive(Debug, Clone)]
struct AttachmentWireRef {
    attachment_id: String,
    kind: AttachmentKind,
    name: String,
    mime_type: String,
    size_bytes: usize,
}

fn materialize_one_attachment(
    paths: &T3Paths,
    tid: &T3ThreadId,
    att: &CanonicalAttachment,
    dry_run: bool,
    out: &mut HashMap<String, AttachmentWireRef>,
    metrics: &mut ApplyMetrics,
) -> Result<()> {
    let mat = materialize_attachment(paths, tid, att, dry_run)?;
    if mat.written {
        metrics.attachments_written += 1;
    }
    out.insert(
        att.slot_key.clone(),
        AttachmentWireRef {
            attachment_id: mat.attachment_id.into_inner(),
            kind: att.kind,
            name: att.name.clone(),
            mime_type: att.mime_type.clone(),
            size_bytes: att.bytes.len(),
        },
    );
    Ok(())
}

fn materialize_session_attachments(
    paths: &T3Paths,
    tid: &T3ThreadId,
    session: &CanonicalSession,
    dry_run: bool,
    out: &mut HashMap<String, AttachmentWireRef>,
    metrics: &mut ApplyMetrics,
) -> Result<()> {
    for turn in &session.turns {
        for att in &turn.user_attachments {
            materialize_one_attachment(paths, tid, att, dry_run, out, metrics)?;
        }
        for item in &turn.items {
            match item {
                CanonicalItem::AssistantMessage { attachments, .. }
                | CanonicalItem::SteeringUserMessage { attachments, .. }
                | CanonicalItem::CommandExecution { attachments, .. }
                | CanonicalItem::WebSearch { attachments, .. }
                | CanonicalItem::DynamicTool { attachments, .. } => {
                    for att in attachments {
                        materialize_one_attachment(paths, tid, att, dry_run, out, metrics)?;
                    }
                }
                CanonicalItem::Subagent(sa) => {
                    for att in &sa.attachments {
                        materialize_one_attachment(paths, tid, att, dry_run, out, metrics)?;
                    }
                    if let Some(child) = &sa.child_session {
                        let child_tid = subagent_thread_id(
                            session.source,
                            &session.native_session_id,
                            &sa.native_agent_id,
                        );
                        materialize_session_attachments(
                            paths, &child_tid, child, dry_run, out, metrics,
                        )?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn ensure_project_row(
    tx: &rusqlite::Transaction<'_>,
    project_id: &T3ProjectId,
    session: &CanonicalSession,
) -> Result<bool> {
    let existing: Option<Option<String>> = tx
        .query_row(
            "SELECT deleted_at FROM projection_projects WHERE project_id = ?1",
            [project_id.as_str()],
            |r| r.get(0),
        )
        .optional()?;

    let ws = session.project_root.to_string_lossy().to_string();
    let created = ts_str(session.created_at);
    let updated = ts_str(session.updated_at);

    match existing {
        Some(None) => return Ok(false),
        Some(Some(_deleted_at)) => {
            // Un-delete soft-deleted deterministic importer project row so newly imported threads are visible.
            tx.execute(
                "UPDATE projection_projects
                 SET deleted_at = NULL, updated_at = ?1
                 WHERE project_id = ?2",
                params![updated, project_id.as_str()],
            )?;
            return Ok(true);
        }
        None => {}
    }

    tx.execute(
        "INSERT INTO projection_projects (
            project_id, title, workspace_root, scripts_json, created_at, updated_at, deleted_at,
            auto_pull, has_custom_title, tracked_folders_json
        ) VALUES (?1, ?2, ?3, '[]', ?4, ?5, NULL, 0, 0, '[]')
        ON CONFLICT(project_id) DO NOTHING",
        params![
            project_id.as_str(),
            session.project_title,
            ws,
            created,
            updated
        ],
    )?;

    let ev_payload = json!({
        "projectId": project_id.as_str(),
        "title": session.project_title,
        "workspaceRoot": ws,
        "scripts": [],
        "createdAt": created,
        "updatedAt": updated,
    });
    let ev_payload_str = serde_json::to_string(&ev_payload)?;
    insert_event_if_absent(
        tx,
        &event_id("project", project_id.as_str(), "created"),
        "project",
        project_id.as_str(),
        0,
        "project.created",
        &created,
        &ev_payload_str,
    )?;

    Ok(true)
}

fn thread_meta_differs(
    cache: &ExistingThreadCache,
    session_title: &str,
    updated: &str,
    git_branch: Option<&str>,
    archived_at: Option<&str>,
    incoming_prs: &Value,
    desired_fork: Option<&Value>,
) -> bool {
    let Some(existing_raw) = cache.thread_payload_json.as_deref() else {
        return true;
    };
    let existing_updated_at = cache.thread_updated_at.as_deref().unwrap_or("");
    let Ok(existing_val) = serde_json::from_str::<Value>(existing_raw) else {
        return true;
    };
    let Some(obj) = existing_val.as_object() else {
        return true;
    };
    if !cache.user_renamed_title && obj.get("title").and_then(Value::as_str) != Some(session_title)
    {
        return true;
    }
    let monotonic_updated = if updated > existing_updated_at {
        updated
    } else {
        existing_updated_at
    };
    if obj.get("updatedAt").and_then(Value::as_str) != Some(monotonic_updated) {
        return true;
    }
    if obj.get("branch").is_none_or(Value::is_null) && git_branch.is_some() {
        return true;
    }
    if !cache.user_unarchived
        && obj.get("archivedAt").is_none_or(Value::is_null)
        && archived_at.is_some()
    {
        return true;
    }
    if let Some(fork_val) = desired_fork
        && obj.get("forkedFrom") != Some(fork_val)
    {
        return true;
    }
    if let Some(inc_arr) = incoming_prs.as_array()
        && !inc_arr.is_empty()
    {
        let existing_urls: HashSet<&str> = obj
            .get("pullRequests")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|p| p.get("url").and_then(Value::as_str))
            .collect();
        if inc_arr.iter().any(|pr| {
            pr.get("url")
                .and_then(Value::as_str)
                .is_some_and(|u| !existing_urls.contains(u))
        }) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct ParentLineage<'a> {
    parent_thread_id: &'a T3ThreadId,
    root_thread_id: &'a T3ThreadId,
    parent_node_id: &'a str,
}

/// Builds and diffs all target SQLite operations for a thread tree completely OUTSIDE
/// `BEGIN IMMEDIATE` (on a lock-free WAL snapshot). Unchanged rows are skipped before any
/// write lock is acquired.
#[allow(clippy::too_many_arguments)]
fn prepare_thread_tree(
    tx: &mut WriteCollector<'_>,
    session: &CanonicalSession,
    project_id: &T3ProjectId,
    tid: &T3ThreadId,
    parent_lineage: Option<ParentLineage<'_>>,
    artifacts_notice: Option<&str>,
    attachment_refs: &HashMap<String, AttachmentWireRef>,
    metrics: &mut ApplyMetrics,
) -> Result<()> {
    // Enforce Deleted, Continued, and ActiveRun guards on BOTH top-level and child subagent threads!
    if check_thread_write_guard(tx.read_conn, tid, session.native_session_id.as_str(), false)?
        .is_some()
    {
        return Ok(());
    }

    let driver = session.source.t3_driver();
    let created = ts_str(session.created_at);
    let updated = ts_str(session.updated_at);
    let archived = session.archived_at.map(ts_str);
    let ps_id = provider_session_id(session.source, tid);
    let pt_id = if matches!(
        session.source,
        crate::model::SourceKind::Codex
            | crate::model::SourceKind::OpenCode
            | crate::model::SourceKind::Antigravity
            | crate::model::SourceKind::GrokBuild
            | crate::model::SourceKind::Cursor
    ) && parent_lineage.is_some()
    {
        subagent_provider_thread_id(session.source, tid)
    } else {
        provider_thread_id(session.source, &session.native_session_id)
    };

    let is_new_thread = !tx.cache_for(tid.as_str())?.thread_exists;

    // 1. Insert or carefully merge thread row BEFORE messages (required by T3's FTS5 triggers!).
    let thread_payload = build_thread_payload(
        session,
        project_id,
        tid,
        &pt_id,
        parent_lineage.as_ref(),
        &created,
        &updated,
    );
    let thread_payload_json = serde_json::to_string(&thread_payload)?;

    if is_new_thread {
        tx.ops.push(PreparedOp::InsertNewThread {
            tid: tid.as_str().to_string(),
            project_id: project_id.as_str().to_string(),
            title: session.title.clone(),
            driver: driver.to_string(),
            runtime_mode: session.runtime_mode.as_t3_str().to_string(),
            interaction_mode: session.interaction_mode.as_t3_str().to_string(),
            pt_id: pt_id.as_str().to_string(),
            created: created.clone(),
            updated: updated.clone(),
            archived_at: archived.clone(),
            payload_json: thread_payload_json,
            is_child: parent_lineage.is_some(),
        });
    } else {
        let incoming_prs = pull_requests_json(session);
        let desired_fork = parent_lineage
            .as_ref()
            .map(|pl| json!({ "type": "node", "nodeId": pl.parent_node_id }));
        let needs_sync = {
            let cache = tx.cache_for(tid.as_str())?;
            thread_meta_differs(
                cache,
                &session.title,
                &updated,
                session.git_branch.as_deref(),
                archived.as_deref(),
                &incoming_prs,
                desired_fork.as_ref(),
            )
        };
        if needs_sync {
            tx.ops.push(PreparedOp::SyncExistingThread {
                tid: tid.as_str().to_string(),
                session_title: session.title.clone(),
                updated: updated.clone(),
                git_branch: session.git_branch.clone(),
                archived_at: archived,
                incoming_prs,
                desired_fork,
                is_child: parent_lineage.is_some(),
            });
        }
    }

    // 2. Upsert provider_session, provider_session_binding, provider_thread (exact T3 Effect Schema).
    let cwd_str = session
        .worktree_path
        .as_ref()
        .unwrap_or(&session.project_root)
        .to_string_lossy()
        .to_string();
    let mut ps_obj = serde_json::Map::new();
    ps_obj.insert("id".into(), json!(ps_id.as_str()));
    ps_obj.insert("driver".into(), json!(driver));
    ps_obj.insert("providerInstanceId".into(), json!(driver));
    ps_obj.insert("status".into(), json!("stopped"));
    ps_obj.insert("cwd".into(), json!(cwd_str));
    ps_obj.insert("model".into(), json!(session.model_selection.model));
    ps_obj.insert(
        "capabilities".into(),
        driver_capabilities_json(session.source),
    );
    ps_obj.insert("lastError".into(), Value::Null);
    if matches!(
        session.source,
        crate::model::SourceKind::ClaudeCode | crate::model::SourceKind::Cursor
    ) {
        ps_obj.insert("extensionStatuses".into(), json!([]));
    }
    ps_obj.insert("createdAt".into(), json!(created));
    ps_obj.insert("updatedAt".into(), json!(updated));
    let ps_payload = Value::Object(ps_obj);
    let ps_json = serde_json::to_string(&ps_payload)?;
    tx.push_provider_session(
        ps_id.as_str(),
        tid.as_str(),
        driver,
        &session.model_selection.model,
        &updated,
        ps_json,
    );
    tx.push_provider_binding(ps_id.as_str(), tid.as_str());

    let first_ord = session.turns.first().map(|t| t.ordinal as i64);
    let last_ord = session.turns.last().map(|t| t.ordinal as i64);
    let context_usage_val = session
        .latest_context_usage
        .as_ref()
        .map(|u| {
            json!({
                "usedTokens": u.used_context_tokens(),
                "maxTokens": u.max_context_tokens,
            })
        })
        .unwrap_or(Value::Null);
    let pt_payload = json!({
        "id": pt_id.as_str(),
        "driver": driver,
        "providerInstanceId": driver,
        "providerSessionId": ps_id.as_str(),
        "appThreadId": tid.as_str(),
        "ownerNodeId": parent_lineage.as_ref().map(|p| p.parent_node_id),
        "nativeThreadRef": {
            "driver": driver,
            "nativeId": session.native_session_id.as_str(),
            "strength": "strong"
        },
        "nativeConversationHeadRef": null,
        "status": "idle",
        "firstRunOrdinal": first_ord,
        "lastRunOrdinal": last_ord,
        "handoffIds": [],
        "forkedFrom": null,
        "pendingBackgroundTasks": [],
        "contextUsage": context_usage_val,
        "nativeMetadata": {
            "title": session.title
        },
        "goal": null,
        "createdAt": created,
        "updatedAt": updated,
    });
    let pt_json = serde_json::to_string(&pt_payload)?;
    tx.push_provider_thread(
        pt_id.as_str(),
        tid.as_str(),
        ps_id.as_str(),
        parent_lineage.as_ref().map(|p| p.parent_node_id),
        driver,
        first_ord,
        last_ord,
        &updated,
        pt_json,
    );

    // Pre-compute desired run/provider_turn IDs and schedule pre-prune ONLY if stale runs/turns exist
    // so a rewound/edited session NEVER collides with UNIQUE(thread_id, ordinal)!
    let desired_runs: HashSet<String> = session
        .turns
        .iter()
        .map(|t| run_id(tid, t.ordinal, &t.native_turn_key).into_inner())
        .collect();
    let desired_attempts: HashSet<String> = session
        .turns
        .iter()
        .map(|t| attempt_id(&run_id(tid, t.ordinal, &t.native_turn_key)).into_inner())
        .collect();
    let desired_pturns: HashSet<String> = session
        .turns
        .iter()
        .map(|t| provider_turn_id(&run_id(tid, t.ordinal, &t.native_turn_key)).into_inner())
        .collect();

    if !is_new_thread {
        let (stale_pturns, stale_attempts, stale_runs) = tx
            .cache_for(tid.as_str())?
            .collect_stale_runs_and_turns(&desired_runs, &desired_attempts, &desired_pturns);
        tx.push_delete_batches(tid.as_str(), PruneTable::ProviderTurns, stale_pturns);
        tx.push_delete_batches(tid.as_str(), PruneTable::RunAttempts, stale_attempts);
        tx.push_delete_batches(tid.as_str(), PruneTable::Runs, stale_runs);
    }

    let mut desired_nodes: HashSet<String> = HashSet::new();
    let mut desired_messages: HashSet<String> = HashSet::new();
    let mut desired_items: HashSet<String> = HashSet::new();
    let mut desired_plans: HashSet<String> = HashSet::new();
    let mut desired_subagents: HashSet<String> = HashSet::new();

    let total_turns = session.turns.len();
    for (turn_idx, turn) in session.turns.iter().enumerate() {
        let r_id = run_id(tid, turn.ordinal, &turn.native_turn_key);
        let a_id = attempt_id(&r_id);
        let pturn_id = provider_turn_id(&r_id);
        let root_nid = root_node_id(&r_id);
        let u_msg_id = message_id(tid, "user", &turn.user_message_id_key);
        let t_start = ts_str(turn.started_at);
        let t_end = ts_str(turn.completed_at);

        desired_nodes.insert(root_nid.as_str().to_string());

        let has_user_anchor =
            !turn.user_text.trim().is_empty() || !turn.user_attachments.is_empty();
        let run_payload = json!({
            "id": r_id.as_str(),
            "threadId": tid.as_str(),
            "ordinal": turn.ordinal,
            "providerInstanceId": driver,
            "modelSelection": model_selection_json(&turn.model_selection),
            "providerThreadId": pt_id.as_str(),
            "userMessageId": u_msg_id.as_str(),
            "rootNodeId": root_nid.as_str(),
            "activeAttemptId": a_id.as_str(),
            "status": "completed",
            "queuePosition": null,
            "requestedAt": t_start,
            "startedAt": t_start,
            "completedAt": t_end,
            "checkpointId": null,
            "contextHandoffId": null,
            "workStartedAt": t_start,
        });
        let run_json = serde_json::to_string(&run_payload)?;
        tx.push_run(
            r_id.as_str(),
            tid.as_str(),
            turn.ordinal as i64,
            driver,
            pt_id.as_str(),
            &t_start,
            &t_end,
            run_json,
            i64::from(has_user_anchor),
        );

        let att_payload = json!({
            "id": a_id.as_str(),
            "nativeThreadId": session.native_session_id.as_str(),
            "runId": r_id.as_str(),
            "attemptOrdinal": 1,
            "rootNodeId": root_nid.as_str(),
            "providerInstanceId": driver,
            "providerThreadId": pt_id.as_str(),
            "providerTurnId": pturn_id.as_str(),
            "reason": "initial",
            "status": "completed",
            "startedAt": t_start,
            "completedAt": t_end,
            "startedModes": {
                "runtimeMode": session.runtime_mode.as_t3_str(),
                "interactionMode": session.interaction_mode.as_t3_str(),
            },
        });
        let att_json = serde_json::to_string(&att_payload)?;
        tx.push_run_attempt(
            a_id.as_str(),
            tid.as_str(),
            r_id.as_str(),
            root_nid.as_str(),
            driver,
            pt_id.as_str(),
            pturn_id.as_str(),
            att_json,
        );

        let pturn_payload = build_provider_turn_payload(
            &pturn_id, &pt_id, &root_nid, &a_id, driver, turn, &t_start, &t_end,
        );
        let pturn_json = serde_json::to_string(&pturn_payload)?;
        tx.push_provider_turn(
            pturn_id.as_str(),
            tid.as_str(),
            pt_id.as_str(),
            root_nid.as_str(),
            a_id.as_str(),
            turn.ordinal as i64,
            &t_start,
            &t_end,
            pturn_json,
        );

        let root_node_payload = json!({
            "id": root_nid.as_str(),
            "threadId": tid.as_str(),
            "runId": r_id.as_str(),
            "parentNodeId": null,
            "rootNodeId": root_nid.as_str(),
            "kind": "root_turn",
            "status": "completed",
            "countsForRun": true,
            "providerThreadId": pt_id.as_str(),
            "providerTurnId": pturn_id.as_str(),
            "nativeItemRef": null,
            "runtimeRequestId": null,
            "checkpointScopeId": null,
            "startedAt": t_start,
            "completedAt": t_end,
        });
        metrics.nodes_written += upsert_node(
            tx,
            root_nid.as_str(),
            tid.as_str(),
            r_id.as_str(),
            None,
            root_nid.as_str(),
            "root_turn",
            "completed",
            pt_id.as_str(),
            Some(pturn_id.as_str()),
            &t_start,
            &t_end,
            &root_node_payload,
        )?;

        let mut seq_within_run: u32 = 0;

        if has_user_anchor {
            seq_within_run += 1;
            let ord = run_item_ordinal(turn.ordinal, seq_within_run);
            let (rendered_text, attachments_val, context_val) =
                build_message_attachments(&turn.user_text, &turn.user_attachments, attachment_refs);

            let mut msg_obj = serde_json::Map::new();
            msg_obj.insert("createdBy".into(), json!("user"));
            msg_obj.insert("creationSource".into(), json!("provider"));
            msg_obj.insert("id".into(), json!(u_msg_id.as_str()));
            msg_obj.insert("threadId".into(), json!(tid.as_str()));
            msg_obj.insert("runId".into(), json!(r_id.as_str()));
            msg_obj.insert("nodeId".into(), json!(root_nid.as_str()));
            msg_obj.insert("role".into(), json!("user"));
            msg_obj.insert("text".into(), json!(rendered_text));
            if let Some(ctx) = &context_val {
                msg_obj.insert("context".into(), ctx.clone());
            }
            msg_obj.insert("attachments".into(), attachments_val.clone());
            msg_obj.insert("streaming".into(), json!(false));
            msg_obj.insert("createdAt".into(), json!(t_start));
            msg_obj.insert("updatedAt".into(), json!(t_start));

            desired_messages.insert(u_msg_id.as_str().to_string());
            metrics.messages_written += upsert_message(
                tx,
                u_msg_id.as_str(),
                tid.as_str(),
                r_id.as_str(),
                root_nid.as_str(),
                "user",
                &t_start,
                &t_start,
                &Value::Object(msg_obj),
                &rendered_text,
            )?;

            let item_id = turn_item_id(tid, &format!("user:{}", turn.user_message_id_key));
            let mut item_obj = serde_json::Map::new();
            item_obj.insert("id".into(), json!(item_id.as_str()));
            item_obj.insert("threadId".into(), json!(tid.as_str()));
            item_obj.insert("runId".into(), json!(r_id.as_str()));
            item_obj.insert("nodeId".into(), json!(root_nid.as_str()));
            item_obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
            item_obj.insert("providerTurnId".into(), Value::Null);
            item_obj.insert("nativeItemRef".into(), Value::Null);
            item_obj.insert("parentItemId".into(), Value::Null);
            item_obj.insert("ordinal".into(), json!(ord));
            item_obj.insert("status".into(), json!("completed"));
            item_obj.insert("title".into(), Value::Null);
            item_obj.insert("startedAt".into(), json!(t_start));
            item_obj.insert("completedAt".into(), json!(t_start));
            item_obj.insert("updatedAt".into(), json!(t_start));
            item_obj.insert("createdBy".into(), json!("user"));
            item_obj.insert("creationSource".into(), json!("provider"));
            item_obj.insert("type".into(), json!("user_message"));
            item_obj.insert("messageId".into(), json!(u_msg_id.as_str()));
            item_obj.insert("inputIntent".into(), json!("turn_start"));
            item_obj.insert("text".into(), json!(rendered_text));
            if let Some(ctx) = context_val {
                item_obj.insert("context".into(), ctx);
            }
            item_obj.insert("attachments".into(), attachments_val);

            desired_items.insert(item_id.as_str().to_string());
            metrics.turn_items_written += upsert_turn_item(
                tx,
                item_id.as_str(),
                tid.as_str(),
                r_id.as_str(),
                root_nid.as_str(),
                pt_id.as_str(),
                None,
                ord,
                "user_message",
                "completed",
                &t_start,
                &Value::Object(item_obj),
            )?;
        }

        for item in &turn.items {
            seq_within_run += 1;
            let ord = run_item_ordinal(turn.ordinal, seq_within_run);

            match item {
                CanonicalItem::SteeringUserMessage {
                    native_key,
                    text,
                    attachments,
                    started_at,
                    completed_at,
                } => {
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let steer_msg_id = message_id(tid, "user", &format!("steer:{native_key}"));
                    let (rendered_text, attachments_val, context_val) =
                        build_message_attachments(text, attachments, attachment_refs);

                    let mut msg_obj = serde_json::Map::new();
                    msg_obj.insert("createdBy".into(), json!("user"));
                    msg_obj.insert("creationSource".into(), json!("provider"));
                    msg_obj.insert("id".into(), json!(steer_msg_id.as_str()));
                    msg_obj.insert("threadId".into(), json!(tid.as_str()));
                    msg_obj.insert("runId".into(), json!(r_id.as_str()));
                    msg_obj.insert("nodeId".into(), json!(root_nid.as_str()));
                    msg_obj.insert("role".into(), json!("user"));
                    msg_obj.insert("text".into(), json!(rendered_text));
                    if let Some(ctx) = &context_val {
                        msg_obj.insert("context".into(), ctx.clone());
                    }
                    msg_obj.insert("attachments".into(), attachments_val.clone());
                    msg_obj.insert("streaming".into(), json!(false));
                    msg_obj.insert("createdAt".into(), json!(s));
                    msg_obj.insert("updatedAt".into(), json!(e));

                    desired_messages.insert(steer_msg_id.as_str().to_string());
                    metrics.messages_written += upsert_message(
                        tx,
                        steer_msg_id.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "user",
                        &s,
                        &e,
                        &Value::Object(msg_obj),
                        &rendered_text,
                    )?;

                    let iid = turn_item_id(tid, &format!("steer-user:{native_key}"));
                    let mut item_obj = serde_json::Map::new();
                    item_obj.insert("id".into(), json!(iid.as_str()));
                    item_obj.insert("threadId".into(), json!(tid.as_str()));
                    item_obj.insert("runId".into(), json!(r_id.as_str()));
                    item_obj.insert("nodeId".into(), json!(root_nid.as_str()));
                    item_obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    item_obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    item_obj.insert("nativeItemRef".into(), Value::Null);
                    item_obj.insert("parentItemId".into(), Value::Null);
                    item_obj.insert("ordinal".into(), json!(ord));
                    item_obj.insert("status".into(), json!("completed"));
                    item_obj.insert("title".into(), Value::Null);
                    item_obj.insert("startedAt".into(), json!(s));
                    item_obj.insert("completedAt".into(), json!(e));
                    item_obj.insert("updatedAt".into(), json!(e));
                    item_obj.insert("createdBy".into(), json!("user"));
                    item_obj.insert("creationSource".into(), json!("provider"));
                    item_obj.insert("type".into(), json!("user_message"));
                    item_obj.insert("messageId".into(), json!(steer_msg_id.as_str()));
                    item_obj.insert("inputIntent".into(), json!("steer"));
                    item_obj.insert("text".into(), json!(rendered_text));
                    if let Some(ctx) = context_val {
                        item_obj.insert("context".into(), ctx);
                    }
                    item_obj.insert("attachments".into(), attachments_val);

                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "user_message",
                        "completed",
                        &e,
                        &Value::Object(item_obj),
                    )?;
                }
                CanonicalItem::Reasoning {
                    native_key,
                    text,
                    started_at,
                    completed_at,
                } => {
                    let iid = turn_item_id(tid, &format!("reasoning:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": root_nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": "Thinking",
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "reasoning",
                        "text": text,
                        "streaming": false,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "reasoning",
                        "completed",
                        &e,
                        &payload,
                    )?;
                }
                CanonicalItem::AssistantMessage {
                    native_key,
                    text,
                    attachments,
                    started_at,
                    completed_at,
                } => {
                    let mid = message_id(tid, "assistant", native_key);
                    let nid = item_node_id(&r_id, &format!("asst:{native_key}"));
                    let iid = turn_item_id(tid, &format!("asst:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let (rendered_text, att_val, ctx_val) =
                        build_message_attachments(text, attachments, attachment_refs);

                    desired_nodes.insert(nid.as_str().to_string());
                    let node_payload = json!({
                        "id": nid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "parentNodeId": root_nid.as_str(),
                        "rootNodeId": root_nid.as_str(),
                        "kind": "assistant_message",
                        "status": "completed",
                        "countsForRun": false,
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "runtimeRequestId": null,
                        "checkpointScopeId": null,
                        "startedAt": s,
                        "completedAt": e,
                    });
                    metrics.nodes_written += upsert_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        Some(root_nid.as_str()),
                        root_nid.as_str(),
                        "assistant_message",
                        "completed",
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        &s,
                        &e,
                        &node_payload,
                    )?;

                    let mut msg_obj = serde_json::Map::new();
                    msg_obj.insert("createdBy".into(), json!("agent"));
                    msg_obj.insert("creationSource".into(), json!("provider"));
                    msg_obj.insert("id".into(), json!(mid.as_str()));
                    msg_obj.insert("threadId".into(), json!(tid.as_str()));
                    msg_obj.insert("runId".into(), json!(r_id.as_str()));
                    msg_obj.insert("nodeId".into(), json!(nid.as_str()));
                    msg_obj.insert("role".into(), json!("assistant"));
                    msg_obj.insert("text".into(), json!(rendered_text));
                    if let Some(ctx) = ctx_val {
                        msg_obj.insert("context".into(), ctx);
                    }
                    msg_obj.insert("attachments".into(), att_val);
                    msg_obj.insert("streaming".into(), json!(false));
                    msg_obj.insert("createdAt".into(), json!(s));
                    msg_obj.insert("updatedAt".into(), json!(e));

                    desired_messages.insert(mid.as_str().to_string());
                    metrics.messages_written += upsert_message(
                        tx,
                        mid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        "assistant",
                        &s,
                        &e,
                        &Value::Object(msg_obj),
                        &rendered_text,
                    )?;

                    let item_payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": null,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "assistant_message",
                        "messageId": mid.as_str(),
                        "text": rendered_text,
                        "streaming": false,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "assistant_message",
                        "completed",
                        &e,
                        &item_payload,
                    )?;
                }
                CanonicalItem::CommandExecution {
                    native_key,
                    command,
                    description,
                    output,
                    attachments,
                    status,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("cmd:{native_key}"));
                    let iid = turn_item_id(tid, &format!("cmd:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let st = status.as_t3_str();

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        st,
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let mut obj = serde_json::Map::new();
                    obj.insert("id".into(), json!(iid.as_str()));
                    obj.insert("threadId".into(), json!(tid.as_str()));
                    obj.insert("runId".into(), json!(r_id.as_str()));
                    obj.insert("nodeId".into(), json!(nid.as_str()));
                    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    obj.insert(
                        "nativeItemRef".into(),
                        json!({"driver": driver, "nativeId": native_key, "strength": "strong"}),
                    );
                    obj.insert("parentItemId".into(), Value::Null);
                    obj.insert("ordinal".into(), json!(ord));
                    obj.insert("status".into(), json!(st));
                    obj.insert("title".into(), Value::Null);
                    obj.insert("startedAt".into(), json!(s));
                    obj.insert("completedAt".into(), json!(e));
                    obj.insert("updatedAt".into(), json!(e));
                    obj.insert("type".into(), json!("command_execution"));
                    obj.insert("input".into(), json!(command));
                    if let Some(d) = description {
                        obj.insert("description".into(), json!(d));
                    }
                    let rendered_output =
                        append_attachment_summary(output.as_deref(), attachments, attachment_refs);
                    if let Some(o) = rendered_output {
                        obj.insert("output".into(), json!(o));
                    }

                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "command_execution",
                        st,
                        &e,
                        &Value::Object(obj),
                    )?;
                }
                CanonicalItem::FileChange {
                    native_key,
                    file_name,
                    operation,
                    diff_str,
                    status,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("fc:{native_key}"));
                    let iid = turn_item_id(tid, &format!("fc:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let st = status.as_t3_str();

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        st,
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": st,
                        "title": null,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "file_change",
                        "fileName": file_name,
                        "diffStr": diff_str,
                        "operation": operation,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "file_change",
                        st,
                        &e,
                        &payload,
                    )?;
                }
                CanonicalItem::WebSearch {
                    native_key,
                    tool_name,
                    input,
                    output,
                    attachments,
                    status,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("web:{native_key}"));
                    let iid = turn_item_id(tid, &format!("web:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let st = status.as_t3_str();

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        st,
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let effective_output =
                        wrap_tool_output_with_attachments(output, attachments, attachment_refs);
                    let mut obj = serde_json::Map::new();
                    obj.insert("id".into(), json!(iid.as_str()));
                    obj.insert("threadId".into(), json!(tid.as_str()));
                    obj.insert("runId".into(), json!(r_id.as_str()));
                    obj.insert("nodeId".into(), json!(nid.as_str()));
                    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    obj.insert(
                        "nativeItemRef".into(),
                        json!({"driver": driver, "nativeId": native_key, "strength": "strong"}),
                    );
                    obj.insert("parentItemId".into(), Value::Null);
                    obj.insert("ordinal".into(), json!(ord));
                    obj.insert("status".into(), json!(st));
                    obj.insert("title".into(), Value::Null);
                    obj.insert("startedAt".into(), json!(s));
                    obj.insert("completedAt".into(), json!(e));
                    obj.insert("updatedAt".into(), json!(e));
                    obj.insert("type".into(), json!("dynamic_tool"));
                    obj.insert("toolName".into(), json!(tool_name));
                    obj.insert("input".into(), input.clone());
                    if let Some(o) = effective_output {
                        obj.insert("output".into(), o);
                    }

                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "dynamic_tool",
                        st,
                        &e,
                        &Value::Object(obj),
                    )?;
                }
                CanonicalItem::DynamicTool {
                    native_key,
                    tool_name,
                    input,
                    output,
                    attachments,
                    status,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("tool:{native_key}"));
                    let iid = turn_item_id(tid, &format!("tool:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let st = status.as_t3_str();

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        st,
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let effective_output =
                        wrap_tool_output_with_attachments(output, attachments, attachment_refs);

                    let mut obj = serde_json::Map::new();
                    obj.insert("id".into(), json!(iid.as_str()));
                    obj.insert("threadId".into(), json!(tid.as_str()));
                    obj.insert("runId".into(), json!(r_id.as_str()));
                    obj.insert("nodeId".into(), json!(nid.as_str()));
                    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    obj.insert(
                        "nativeItemRef".into(),
                        json!({"driver": driver, "nativeId": native_key, "strength": "strong"}),
                    );
                    obj.insert("parentItemId".into(), Value::Null);
                    obj.insert("ordinal".into(), json!(ord));
                    obj.insert("status".into(), json!(st));
                    obj.insert("title".into(), Value::Null);
                    obj.insert("startedAt".into(), json!(s));
                    obj.insert("completedAt".into(), json!(e));
                    obj.insert("updatedAt".into(), json!(e));
                    obj.insert("type".into(), json!("dynamic_tool"));
                    obj.insert("toolName".into(), json!(tool_name));
                    obj.insert("input".into(), input.clone());
                    if let Some(o) = effective_output {
                        obj.insert("output".into(), o);
                    }

                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "dynamic_tool",
                        st,
                        &e,
                        &Value::Object(obj),
                    )?;
                }
                CanonicalItem::TodoList {
                    native_key,
                    steps,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("todo:{native_key}"));
                    let pid = plan_id(tid, &format!("todo:{native_key}"));
                    let iid = turn_item_id(tid, &format!("todo:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "todo_list",
                        "completed",
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let map_step_status = |raw: &str| match raw {
                        "completed" | "done" => "completed",
                        "in_progress" | "running" | "active" => "running",
                        _ => "pending",
                    };
                    let plan_status = if !steps.is_empty()
                        && steps
                            .iter()
                            .all(|st| map_step_status(&st.status) == "completed")
                    {
                        "completed"
                    } else {
                        "active"
                    };
                    let steps_json: Vec<Value> = steps
                        .iter()
                        .map(|st| {
                            json!({
                                "id": st.id,
                                "text": st.text,
                                "status": map_step_status(&st.status),
                            })
                        })
                        .collect();

                    let plan_payload = json!({
                        "id": pid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "kind": "todo_list",
                        "status": plan_status,
                        "steps": steps_json,
                    });
                    desired_plans.insert(pid.as_str().to_string());
                    metrics.plans_written += upsert_plan(
                        tx,
                        pid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        "todo_list",
                        plan_status,
                        &plan_payload,
                    )?;

                    let item_payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": null,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "todo_list",
                        "planId": pid.as_str(),
                        "steps": steps_json,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "todo_list",
                        "completed",
                        &e,
                        &item_payload,
                    )?;
                }
                CanonicalItem::ProposedPlan {
                    native_key,
                    markdown,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("plan:{native_key}"));
                    let pid = plan_id(tid, &format!("plan:{native_key}"));
                    let iid = turn_item_id(tid, &format!("plan:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        "completed",
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let plan_payload = json!({
                        "id": pid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "kind": "proposed_plan",
                        "status": "active",
                        "markdown": markdown,
                    });
                    desired_plans.insert(pid.as_str().to_string());
                    metrics.plans_written += upsert_plan(
                        tx,
                        pid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        "proposed_plan",
                        "active",
                        &plan_payload,
                    )?;

                    let item_payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": "Proposed plan",
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "system_notice",
                        "message": markdown,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "system_notice",
                        "completed",
                        &e,
                        &item_payload,
                    )?;
                }
                CanonicalItem::UserInputRequest {
                    native_key,
                    questions,
                    answer,
                    started_at,
                    completed_at,
                } => {
                    let nid = item_node_id(&r_id, &format!("ask:{native_key}"));
                    let iid = turn_item_id(tid, &format!("ask:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "tool_call",
                        "completed",
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        native_key,
                        &s,
                        &e,
                    )?;

                    let mut obj = serde_json::Map::new();
                    obj.insert("id".into(), json!(iid.as_str()));
                    obj.insert("threadId".into(), json!(tid.as_str()));
                    obj.insert("runId".into(), json!(r_id.as_str()));
                    obj.insert("nodeId".into(), json!(nid.as_str()));
                    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    obj.insert(
                        "nativeItemRef".into(),
                        json!({"driver": driver, "nativeId": native_key, "strength": "strong"}),
                    );
                    obj.insert("parentItemId".into(), Value::Null);
                    obj.insert("ordinal".into(), json!(ord));
                    obj.insert("status".into(), json!("completed"));
                    obj.insert("title".into(), Value::Null);
                    obj.insert("startedAt".into(), json!(s));
                    obj.insert("completedAt".into(), json!(e));
                    obj.insert("updatedAt".into(), json!(e));
                    obj.insert("type".into(), json!("dynamic_tool"));
                    obj.insert("toolName".into(), json!("AskUserQuestion"));
                    obj.insert("input".into(), json!({ "questions": questions }));
                    if let Some(ans) = answer {
                        obj.insert("output".into(), ans.clone());
                    }

                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "dynamic_tool",
                        "completed",
                        &e,
                        &Value::Object(obj),
                    )?;
                }
                CanonicalItem::Subagent(sa) => {
                    let sa_id = subagent_id(tid, &sa.native_agent_id);
                    let nid = item_node_id(&r_id, &format!("subagent:{}", sa.native_agent_id));
                    let iid = turn_item_id(tid, &format!("subagent:{}", sa.native_agent_id));
                    let s = ts_str(sa.started_at);
                    let e = ts_str(sa.completed_at);
                    let st = sa.status.as_t3_str();

                    desired_nodes.insert(nid.as_str().to_string());
                    metrics.nodes_written += upsert_tool_node(
                        tx,
                        nid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        "subagent",
                        st,
                        pt_id.as_str(),
                        pturn_id.as_str(),
                        driver,
                        &sa.native_agent_id,
                        &s,
                        &e,
                    )?;

                    let child_tid = if let Some(child_session) = &sa.child_session {
                        let ctid = subagent_thread_id(
                            session.source,
                            &session.native_session_id,
                            &sa.native_agent_id,
                        );
                        let root_tid = parent_lineage
                            .as_ref()
                            .map(|p| p.root_thread_id)
                            .unwrap_or(tid);
                        prepare_thread_tree(
                            tx,
                            child_session,
                            project_id,
                            &ctid,
                            Some(ParentLineage {
                                parent_thread_id: tid,
                                root_thread_id: root_tid,
                                parent_node_id: nid.as_str(),
                            }),
                            None,
                            attachment_refs,
                            metrics,
                        )?;
                        Some(ctid)
                    } else {
                        None
                    };

                    let child_pt_id = match (&sa.child_session, &child_tid) {
                        (Some(_), Some(ctid))
                            if matches!(
                                session.source,
                                crate::model::SourceKind::Codex
                                    | crate::model::SourceKind::OpenCode
                                    | crate::model::SourceKind::Antigravity
                                    | crate::model::SourceKind::GrokBuild
                                    | crate::model::SourceKind::Cursor
                            ) =>
                        {
                            Some(subagent_provider_thread_id(session.source, ctid).into_inner())
                        }
                        (Some(cs), _) => Some(
                            provider_thread_id(session.source, &cs.native_session_id).into_inner(),
                        ),
                        _ => None,
                    };
                    let sa_model = sa
                        .model
                        .clone()
                        .unwrap_or_else(|| session.model_selection.model.clone());
                    let sa_result = append_attachment_summary(
                        sa.result.as_deref(),
                        &sa.attachments,
                        attachment_refs,
                    );
                    let sa_payload = json!({
                        "id": sa_id.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "parentNodeId": root_nid.as_str(),
                        "origin": "provider_native",
                        "createdBy": "agent",
                        "driver": driver,
                        "providerInstanceId": driver,
                        "providerThreadId": child_pt_id,
                        "childThreadId": child_tid.as_ref().map(|c| c.as_str()),
                        "nativeTaskRef": {"driver": driver, "nativeId": sa.native_agent_id, "strength": "strong"},
                        "prompt": sa.prompt,
                        "title": sa.title,
                        "model": sa_model,
                        "modelSelection": {"instanceId": driver, "model": sa_model, "options": []},
                        "status": st,
                        "result": sa_result,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                    });
                    desired_subagents.insert(sa_id.as_str().to_string());
                    tx.push_subagent(
                        sa_id.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        driver,
                        child_pt_id.as_deref(),
                        child_tid.as_ref().map(|c| c.as_str()),
                        st,
                        &s,
                        &e,
                        &sa_payload,
                    )?;

                    let item_payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": sa.native_agent_id, "strength": "strong"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": st,
                        "title": sa.title,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "subagent",
                        "subagentId": sa_id.as_str(),
                        "origin": "provider_native",
                        "driver": driver,
                        "providerInstanceId": driver,
                        "childThreadId": child_tid.as_ref().map(|c| c.as_str()),
                        "prompt": sa.prompt,
                        "result": sa.result,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "subagent",
                        st,
                        &e,
                        &item_payload,
                    )?;
                }
                CanonicalItem::Compaction {
                    native_key,
                    before_tokens,
                    after_tokens,
                    started_at,
                    completed_at,
                } => {
                    let iid = turn_item_id(tid, &format!("compact:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let mut obj = serde_json::Map::new();
                    obj.insert("id".into(), json!(iid.as_str()));
                    obj.insert("threadId".into(), json!(tid.as_str()));
                    obj.insert("runId".into(), json!(r_id.as_str()));
                    obj.insert("nodeId".into(), json!(root_nid.as_str()));
                    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
                    obj.insert("providerTurnId".into(), json!(pturn_id.as_str()));
                    obj.insert(
                        "nativeItemRef".into(),
                        json!({"driver": driver, "nativeId": native_key, "strength": "strong"}),
                    );
                    obj.insert("parentItemId".into(), Value::Null);
                    obj.insert("ordinal".into(), json!(ord));
                    obj.insert("status".into(), json!("completed"));
                    obj.insert("title".into(), json!("Context compacted"));
                    obj.insert("startedAt".into(), json!(s));
                    obj.insert("completedAt".into(), json!(e));
                    obj.insert("updatedAt".into(), json!(e));
                    obj.insert("type".into(), json!("compaction"));
                    obj.insert("driver".into(), json!(driver));
                    if let Some(b) = before_tokens {
                        obj.insert("beforeTokenCount".into(), json!(b));
                    }
                    if let Some(a) = after_tokens {
                        obj.insert("afterTokenCount".into(), json!(a));
                    }
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "compaction",
                        "completed",
                        &e,
                        &Value::Object(obj),
                    )?;
                }
                CanonicalItem::Error {
                    native_key,
                    title,
                    message,
                    code,
                    class,
                    retryable,
                    started_at,
                    completed_at,
                } => {
                    let iid = turn_item_id(tid, &format!("err:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": root_nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": null,
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": title,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "error",
                        "failure": {
                            "class": class,
                            "message": message,
                            "code": code,
                            "retryable": retryable,
                        },
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "error",
                        "completed",
                        &e,
                        &payload,
                    )?;
                }
                CanonicalItem::SystemNotice {
                    native_key,
                    title,
                    message,
                    started_at,
                    completed_at,
                } => {
                    let iid = turn_item_id(tid, &format!("notice:{native_key}"));
                    let s = ts_str(*started_at);
                    let e = ts_str(*completed_at);
                    let payload = json!({
                        "id": iid.as_str(),
                        "threadId": tid.as_str(),
                        "runId": r_id.as_str(),
                        "nodeId": root_nid.as_str(),
                        "providerThreadId": pt_id.as_str(),
                        "providerTurnId": pturn_id.as_str(),
                        "nativeItemRef": {"driver": driver, "nativeId": native_key, "strength": "weak"},
                        "parentItemId": null,
                        "ordinal": ord,
                        "status": "completed",
                        "title": title,
                        "startedAt": s,
                        "completedAt": e,
                        "updatedAt": e,
                        "type": "system_notice",
                        "message": message,
                    });
                    desired_items.insert(iid.as_str().to_string());
                    metrics.turn_items_written += upsert_turn_item(
                        tx,
                        iid.as_str(),
                        tid.as_str(),
                        r_id.as_str(),
                        root_nid.as_str(),
                        pt_id.as_str(),
                        Some(pturn_id.as_str()),
                        ord,
                        "system_notice",
                        "completed",
                        &e,
                        &payload,
                    )?;
                }
            }
        }

        if parent_lineage.is_none()
            && turn_idx + 1 == total_turns
            && let Some(notice_msg) = artifacts_notice
        {
            seq_within_run += 1;
            let ord = run_item_ordinal(turn.ordinal, seq_within_run);
            let iid = turn_item_id(tid, "imported-artifacts-summary");
            let payload = json!({
                "id": iid.as_str(),
                "threadId": tid.as_str(),
                "runId": r_id.as_str(),
                "nodeId": root_nid.as_str(),
                "providerThreadId": pt_id.as_str(),
                "providerTurnId": pturn_id.as_str(),
                "nativeItemRef": null,
                "parentItemId": null,
                "ordinal": ord,
                "status": "completed",
                "title": "Imported session artifacts",
                "startedAt": t_end,
                "completedAt": t_end,
                "updatedAt": t_end,
                "type": "system_notice",
                "message": notice_msg,
            });
            desired_items.insert(iid.as_str().to_string());
            metrics.turn_items_written += upsert_turn_item(
                tx,
                iid.as_str(),
                tid.as_str(),
                r_id.as_str(),
                root_nid.as_str(),
                pt_id.as_str(),
                Some(pturn_id.as_str()),
                ord,
                "system_notice",
                "completed",
                &t_end,
                &payload,
            )?;
        }
    }

    // Schedule chunked pruning of remaining stale importer-owned items/messages/plans/subagents/nodes
    // computed outside the write lock so even large rewinds never hold BEGIN IMMEDIATE > 5 s.
    if !is_new_thread {
        let stale_batches = tx.cache_for(tid.as_str())?.collect_stale_remaining(
            &desired_items,
            &desired_messages,
            &desired_plans,
            &desired_subagents,
            &desired_nodes,
        );
        for (table, stale_ids) in stale_batches {
            tx.push_delete_batches(tid.as_str(), table, stale_ids);
        }
    }

    Ok(())
}

fn build_thread_payload(
    session: &CanonicalSession,
    project_id: &T3ProjectId,
    tid: &T3ThreadId,
    pt_id: &crate::model::T3ProviderThreadId,
    parent_lineage: Option<&ParentLineage<'_>>,
    created: &str,
    updated: &str,
) -> Value {
    let driver = session.source.t3_driver();
    let lineage = match parent_lineage {
        Some(pl) => json!({
            "parentThreadId": pl.parent_thread_id.as_str(),
            "relationshipToParent": "subagent",
            "rootThreadId": pl.root_thread_id.as_str(),
        }),
        None => json!({
            "parentThreadId": null,
            "relationshipToParent": null,
            "rootThreadId": tid.as_str(),
        }),
    };
    let forked_from = match parent_lineage {
        Some(pl) => json!({
            "type": "node",
            "nodeId": pl.parent_node_id,
        }),
        None => Value::Null,
    };
    json!({
        "createdBy": if parent_lineage.is_some() { "agent" } else { "user" },
        "creationSource": if parent_lineage.is_some() { "provider" } else { "server" },
        "id": tid.as_str(),
        "projectId": project_id.as_str(),
        "title": session.title,
        "providerInstanceId": driver,
        "modelSelection": model_selection_json(&session.model_selection),
        "runtimeMode": session.runtime_mode.as_t3_str(),
        "interactionMode": session.interaction_mode.as_t3_str(),
        "branch": session.git_branch,
        "worktreePath": session.worktree_path.as_ref().map(|p| p.to_string_lossy().to_string()),
        "pullRequests": pull_requests_json(session),
        "activeProviderThreadId": pt_id.as_str(),
        "lineage": lineage,
        "forkedFrom": forked_from,
        "createdAt": created,
        "updatedAt": updated,
        "archivedAt": session.archived_at.map(ts_str),
        "settledOverride": null,
        "settledAt": null,
        "unsettledAt": null,
        "snoozedUntil": null,
        "snoozedAt": null,
        "pinnedAt": null,
        "pinOrderKey": null,
        "activeOrderKey": null,
        "activeOrderAt": null,
        "lastVisitedAt": null,
        "titleRegeneration": null,
        // Leave `titleRenamed` false so Claude title updates continue to sync until the user renames in T3.
        "titleRenamed": false,
        "deletedAt": null,
    })
}

fn pull_requests_json(session: &CanonicalSession) -> Value {
    let items: Vec<Value> = session
        .pull_requests
        .iter()
        .map(|pr| {
            let host = extract_url_host(&pr.url).unwrap_or("github.com");
            let repo = if pr.repository.is_empty() {
                extract_repo_from_pr_url(&pr.url).unwrap_or_else(|| "unknown/unknown".to_string())
            } else {
                pr.repository.clone()
            };
            json!({
                "host": host,
                "repository": repo,
                "number": pr.number,
                "url": pr.url,
                "source": "agent",
                "linkedAt": ts_str(pr.linked_at),
                "snapshot": null,
                "stack": null,
            })
        })
        .collect();
    Value::Array(items)
}

fn extract_url_host(url: &str) -> Option<&str> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let host = rest.split('/').next()?;
    if host.is_empty() { None } else { Some(host) }
}

fn extract_repo_from_pr_url(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let mut parts = rest.split('/');
    let _host = parts.next()?;
    let owner = parts.next()?;
    let repo = parts.next()?;
    if owner.is_empty() || repo.is_empty() {
        None
    } else {
        Some(format!("{owner}/{repo}"))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_provider_turn_payload(
    pturn_id: &crate::model::T3ProviderTurnId,
    pt_id: &crate::model::T3ProviderThreadId,
    root_nid: &crate::model::T3NodeId,
    a_id: &crate::model::T3AttemptId,
    driver: &str,
    turn: &crate::model::CanonicalTurn,
    t_start: &str,
    t_end: &str,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(pturn_id.as_str()));
    obj.insert("providerThreadId".into(), json!(pt_id.as_str()));
    obj.insert("nodeId".into(), json!(root_nid.as_str()));
    obj.insert("runAttemptId".into(), json!(a_id.as_str()));
    let native_turn_ref = if driver == "codex" {
        let is_synthetic = turn.native_turn_key.starts_with("codex-turn-")
            || turn.native_turn_key.starts_with("external-import-turn-")
            || turn.native_turn_key.starts_with("synthetic-turn-");
        json!({
            "driver": driver,
            "nativeId": turn.native_turn_key,
            "strength": if is_synthetic { "weak" } else { "strong" },
        })
    } else {
        match &turn.native_last_assistant_uuid {
            Some(u) => json!({"driver": driver, "nativeId": u, "strength": "weak"}),
            None => json!({"driver": driver, "nativeId": turn.native_turn_key, "strength": "weak"}),
        }
    };
    obj.insert("nativeTurnRef".into(), native_turn_ref);
    obj.insert("ordinal".into(), json!(turn.ordinal));
    obj.insert("status".into(), json!("completed"));
    obj.insert("startedAt".into(), json!(t_start));
    obj.insert("completedAt".into(), json!(t_end));
    if driver == "codex" {
        obj.insert("model".into(), json!(turn.model_selection.model));
    }

    // `tokenUsage` is the single-call context window snapshot (from `last_context_usage`),
    // while `turnTokenUsage` is the deduplicated cumulative turn billing total (`token_usage`).
    if let Some(ctx) = &turn.last_context_usage {
        obj.insert(
            "tokenUsage".into(),
            json!({
                "usedTokens": ctx.used_context_tokens(),
                "maxTokens": ctx.max_context_tokens,
                "inputTokens": ctx.input_tokens.saturating_add(ctx.cached_input_tokens).saturating_add(ctx.cache_creation_tokens),
                "cachedInputTokens": ctx.cached_input_tokens,
                "outputTokens": ctx.output_tokens,
                "reasoningOutputTokens": ctx.reasoning_tokens,
                "updatedAt": t_end,
            }),
        );
    }

    if let Some(u) = &turn.token_usage {
        obj.insert(
            "turnTokenUsage".into(),
            json!({
                "usageScope": "main_agent",
                "inputTokens": u.input_tokens.saturating_add(u.cached_input_tokens).saturating_add(u.cache_creation_tokens),
                "outputTokens": u.output_tokens,
                "cachedInputTokens": u.cached_input_tokens,
                "cacheCreationTokens": u.cache_creation_tokens,
                "reasoningTokens": u.reasoning_tokens,
                "hasSubagents": turn.items.iter().any(|i| matches!(i, CanonicalItem::Subagent(_))),
                "models": u.models,
                "usageStatus": "complete",
            }),
        );
    } else {
        obj.insert(
            "turnTokenUsage".into(),
            json!({
                "usageScope": "main_agent",
                "hasSubagents": turn.items.iter().any(|i| matches!(i, CanonicalItem::Subagent(_))),
                "usageStatus": "unavailable",
            }),
        );
    }

    Value::Object(obj)
}

fn wrap_tool_output_with_attachments(
    output: &Option<Value>,
    attachments: &[CanonicalAttachment],
    attachment_refs: &HashMap<String, AttachmentWireRef>,
) -> Option<Value> {
    if attachments.is_empty() {
        return output.clone();
    }
    let att_paths: Vec<Value> = attachments
        .iter()
        .filter_map(|a| attachment_refs.get(&a.slot_key))
        .map(|r| {
            json!({
                "attachmentId": r.attachment_id,
                "name": r.name,
                "mimeType": r.mime_type,
                "sizeBytes": r.size_bytes,
            })
        })
        .collect();
    match output {
        Some(Value::String(s_out)) => Some(json!({
            "text": s_out,
            "importedAttachments": att_paths,
        })),
        Some(other) => Some(json!({
            "result": other,
            "importedAttachments": att_paths,
        })),
        None => Some(json!({ "importedAttachments": att_paths })),
    }
}

fn append_attachment_summary(
    base: Option<&str>,
    attachments: &[CanonicalAttachment],
    attachment_refs: &HashMap<String, AttachmentWireRef>,
) -> Option<String> {
    if attachments.is_empty() {
        return base.map(ToOwned::to_owned);
    }
    let mut out = base.unwrap_or("").to_string();
    for att in attachments {
        if let Some(r) = attachment_refs.get(&att.slot_key) {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!(
                "[Imported attachment: {} ({}, {} bytes, id={})]",
                r.name, r.mime_type, r.size_bytes, r.attachment_id
            ));
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn build_message_attachments(
    base_text: &str,
    attachments: &[CanonicalAttachment],
    refs: &HashMap<String, AttachmentWireRef>,
) -> (String, Value, Option<Value>) {
    if attachments.is_empty() {
        return (base_text.to_string(), json!([]), None);
    }

    let mut text = base_text.to_string();
    let mut wire_atts = Vec::new();
    let mut ctx_records = Vec::new();

    for att in attachments {
        let Some(r) = refs.get(&att.slot_key) else {
            continue;
        };
        let kind_str = match r.kind {
            AttachmentKind::Image => "image",
            AttachmentKind::File => "file",
        };
        wire_atts.push(json!({
            "type": kind_str,
            "id": r.attachment_id,
            "name": r.name,
            "mimeType": r.mime_type,
            "sizeBytes": r.size_bytes,
        }));

        if r.kind == AttachmentKind::Image {
            let ctx_id = format!("image_{}", r.attachment_id);
            ctx_records.push(json!({
                "version": 1,
                "contextId": ctx_id,
                "label": r.name,
                "kind": "image",
                "attachmentId": r.attachment_id,
                "name": r.name,
                "mimeType": r.mime_type,
                "sizeBytes": r.size_bytes,
            }));
            let marker = format!("![{}](t3-context://v1/image/{})", r.name, ctx_id);
            if !text.contains(&marker) {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&marker);
            }
        }
    }

    let context_val = if ctx_records.is_empty() {
        None
    } else {
        Some(json!({
            "version": 1,
            "records": ctx_records,
        }))
    };
    (text, Value::Array(wire_atts), context_val)
}

#[allow(clippy::too_many_arguments)]
fn upsert_node(
    tx: &mut WriteCollector<'_>,
    node_id: &str,
    tid: &str,
    run_id: &str,
    parent_node_id: Option<&str>,
    root_node_id: &str,
    kind: &str,
    status: &str,
    pt_id: &str,
    pturn_id: Option<&str>,
    started_at: &str,
    completed_at: &str,
    payload: &Value,
) -> Result<usize> {
    tx.push_node(
        node_id,
        tid,
        run_id,
        parent_node_id,
        root_node_id,
        kind,
        status,
        pt_id,
        pturn_id,
        started_at,
        completed_at,
        payload,
    )?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn upsert_tool_node(
    tx: &mut WriteCollector<'_>,
    node_id: &str,
    tid: &str,
    run_id: &str,
    root_node_id: &str,
    kind: &str,
    status: &str,
    pt_id: &str,
    pturn_id: &str,
    driver: &str,
    native_id: &str,
    started_at: &str,
    completed_at: &str,
) -> Result<usize> {
    let payload = json!({
        "id": node_id,
        "threadId": tid,
        "runId": run_id,
        "parentNodeId": root_node_id,
        "rootNodeId": root_node_id,
        "kind": kind,
        "status": status,
        "countsForRun": false,
        "providerThreadId": pt_id,
        "providerTurnId": pturn_id,
        "nativeItemRef": {"driver": driver, "nativeId": native_id, "strength": "strong"},
        "runtimeRequestId": null,
        "checkpointScopeId": null,
        "startedAt": started_at,
        "completedAt": completed_at,
    });
    upsert_node(
        tx,
        node_id,
        tid,
        run_id,
        Some(root_node_id),
        root_node_id,
        kind,
        status,
        pt_id,
        Some(pturn_id),
        started_at,
        completed_at,
        &payload,
    )
}

#[allow(clippy::too_many_arguments)]
fn upsert_message(
    tx: &mut WriteCollector<'_>,
    msg_id: &str,
    tid: &str,
    run_id: &str,
    node_id: &str,
    role: &str,
    created_at: &str,
    updated_at: &str,
    payload: &Value,
    plain_text: &str,
) -> Result<usize> {
    tx.push_message(
        msg_id, tid, run_id, node_id, role, created_at, updated_at, payload, plain_text,
    )?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn upsert_turn_item(
    tx: &mut WriteCollector<'_>,
    item_id: &str,
    tid: &str,
    run_id: &str,
    node_id: &str,
    pt_id: &str,
    pturn_id: Option<&str>,
    ordinal: i64,
    item_type: &str,
    status: &str,
    updated_at: &str,
    payload: &Value,
) -> Result<usize> {
    tx.push_turn_item(
        item_id, tid, run_id, node_id, pt_id, pturn_id, ordinal, item_type, status, updated_at,
        payload,
    )?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn upsert_plan(
    tx: &mut WriteCollector<'_>,
    pid: &str,
    tid: &str,
    run_id: &str,
    node_id: &str,
    kind: &str,
    status: &str,
    payload: &Value,
) -> Result<usize> {
    tx.push_plan(pid, tid, run_id, node_id, kind, status, payload)?;
    Ok(0)
}

fn model_selection_json(sel: &ModelSelection) -> Value {
    let opts: Vec<Value> = sel
        .options
        .iter()
        .map(|o| json!({"id": o.id, "value": o.value}))
        .collect();
    json!({
        "instanceId": sel.instance_id,
        "model": sel.model,
        "options": opts,
    })
}

fn ts_str(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn driver_capabilities_json(source: crate::model::SourceKind) -> Value {
    match source {
        crate::model::SourceKind::Codex => codex_capabilities_json(),
        crate::model::SourceKind::OpenCode => opencode_capabilities_json(),
        crate::model::SourceKind::Antigravity => antigravity_capabilities_json(),
        crate::model::SourceKind::GrokBuild => grok_capabilities_json(),
        crate::model::SourceKind::Cursor => cursor_capabilities_json(),
        _ => claude_agent_capabilities_json(),
    }
}

fn cursor_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": false,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": false,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": true,
            "canRollbackThread": true,
            "canForkThread": false,
            "canForkFromTurn": false,
            "canForkFromSubagentThread": false,
            "exposesNativeThreadId": true
        },
        "turns": {
            "exposesNativeTurnId": true,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsNativeResume": true,
            "supportsActiveSteering": true,
            "activeSteeringInterruptsTools": true,
            "activeSteeringAcceptsAttachments": false,
            "supportsSteeringByInterruptRestart": true,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": true,
            "streamsPlanText": true,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": true,
            "supportsDynamicToolCallbacks": false,
            "supportsBackgroundWait": true
        },
        "approvals": {
            "supportsCommandApproval": false,
            "supportsFileReadApproval": false,
            "supportsFileChangeApproval": false,
            "supportsApplyPatchApproval": false,
            "approvalsHaveNativeRequestIds": false,
            "approvalCallbacksAreLiveOnly": false,
            "approvalsCanOriginateFromSubagents": false
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": true,
            "supportsStructuredQuestions": false,
            "planDeltasHaveItemIds": true
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": false,
            "emitsSubagentLifecycle": true,
            "canWaitForSubagents": true,
            "canCloseSubagents": false,
            "canForkSubagentThread": false
        },
        "context": {
            "acceptsSystemContext": false,
            "acceptsDeveloperContext": false,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": true,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": true,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": true
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "strong",
            "nativeItemIds": "weak",
            "nativeRequestIds": "none"
        },
        "runtimePolicy": {
            "enforcement": "native"
        }
    })
}

fn grok_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": false,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": false,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": true,
            "canRollbackThread": true,
            "canForkThread": false,
            "canForkFromTurn": false,
            "canForkFromSubagentThread": false,
            "exposesNativeThreadId": true
        },
        "turns": {
            "exposesNativeTurnId": false,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsNativeResume": false,
            "supportsActiveSteering": true,
            "activeSteeringInterruptsTools": false,
            "supportsSteeringByInterruptRestart": false,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": true,
            "streamsPlanText": false,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": true,
            "supportsDynamicToolCallbacks": false
        },
        "approvals": {
            "supportsCommandApproval": true,
            "supportsFileReadApproval": true,
            "supportsFileChangeApproval": true,
            "supportsApplyPatchApproval": false,
            "approvalsHaveNativeRequestIds": false,
            "approvalCallbacksAreLiveOnly": true,
            "approvalsCanOriginateFromSubagents": false
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": false,
            "supportsStructuredQuestions": true,
            "planDeltasHaveItemIds": false
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": true,
            "emitsSubagentLifecycle": true,
            "canWaitForSubagents": false,
            "canCloseSubagents": false,
            "canForkSubagentThread": false
        },
        "context": {
            "acceptsSystemContext": false,
            "acceptsDeveloperContext": false,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": true,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": false,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": true
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "weak",
            "nativeItemIds": "weak",
            "nativeRequestIds": "weak"
        },
        "runtimePolicy": {
            "enforcement": "client-boundary"
        }
    })
}

fn antigravity_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": false,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": true,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": true,
            "canRollbackThread": true,
            "canForkThread": true,
            "canForkFromTurn": false,
            "canForkFromSubagentThread": false,
            "exposesNativeThreadId": true
        },
        "turns": {
            "supportsNativeGoals": true,
            "exposesNativeTurnId": false,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsNativeResume": false,
            "supportsActiveSteering": true,
            "supportsSteeringByInterruptRestart": true,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": true,
            "streamsPlanText": false,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": true,
            "supportsDynamicToolCallbacks": false,
            "supportsBackgroundWait": true
        },
        "approvals": {
            "supportsCommandApproval": true,
            "supportsFileReadApproval": true,
            "supportsFileChangeApproval": true,
            "supportsApplyPatchApproval": false,
            "approvalsHaveNativeRequestIds": false,
            "approvalCallbacksAreLiveOnly": true,
            "approvalsCanOriginateFromSubagents": false
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": false,
            "supportsStructuredQuestions": true,
            "planDeltasHaveItemIds": false
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": false,
            "emitsSubagentLifecycle": false,
            "canWaitForSubagents": false,
            "canCloseSubagents": false,
            "canForkSubagentThread": false
        },
        "context": {
            "acceptsSystemContext": false,
            "acceptsDeveloperContext": false,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": true,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": false,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": true
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "weak",
            "nativeItemIds": "weak",
            "nativeRequestIds": "weak"
        },
        "runtimePolicy": {
            "enforcement": "client-boundary"
        }
    })
}

fn opencode_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": true,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": true,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": true,
            "canRollbackThread": true,
            "canForkThread": true,
            "canForkFromTurn": true,
            "canForkFromSubagentThread": false,
            "exposesNativeThreadId": true
        },
        "turns": {
            "supportsNativeGoals": true,
            "exposesNativeTurnId": false,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsNativeResume": true,
            "supportsActiveSteering": true,
            "supportsSteeringByInterruptRestart": true,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": false,
            "streamsPlanText": false,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": false,
            "supportsDynamicToolCallbacks": false,
            "supportsBackgroundWait": true
        },
        "approvals": {
            "supportsCommandApproval": true,
            "supportsFileReadApproval": true,
            "supportsFileChangeApproval": true,
            "supportsApplyPatchApproval": true,
            "approvalsHaveNativeRequestIds": true,
            "approvalCallbacksAreLiveOnly": true,
            "approvalsCanOriginateFromSubagents": true
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": false,
            "supportsStructuredQuestions": true,
            "planDeltasHaveItemIds": false
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": true,
            "emitsSubagentLifecycle": true,
            "canWaitForSubagents": true,
            "canCloseSubagents": false,
            "canForkSubagentThread": false
        },
        "context": {
            "acceptsSystemContext": false,
            "acceptsDeveloperContext": false,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": false,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": true,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": true
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "weak",
            "nativeItemIds": "strong",
            "nativeRequestIds": "strong"
        },
        "runtimePolicy": {
            "enforcement": "native"
        }
    })
}

fn codex_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": true,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": true,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": true,
            "canRollbackThread": true,
            "canForkThread": true,
            "canForkFromTurn": true,
            "canForkWhileSourceRunning": true,
            "canForkFromSubagentThread": true,
            "exposesNativeThreadId": true
        },
        "turns": {
            "exposesNativeTurnId": true,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsNativeResume": true,
            "supportsActiveSteering": true,
            "activeSteeringDuringCompaction": true,
            "supportsSteeringByInterruptRestart": true,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": true,
            "streamsPlanText": true,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": true,
            "supportsDynamicToolCallbacks": true
        },
        "approvals": {
            "supportsCommandApproval": true,
            "supportsFileReadApproval": true,
            "supportsFileChangeApproval": true,
            "supportsApplyPatchApproval": true,
            "approvalsHaveNativeRequestIds": true,
            "approvalCallbacksAreLiveOnly": true,
            "approvalsCanOriginateFromSubagents": true
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": true,
            "supportsStructuredQuestions": true,
            "planDeltasHaveItemIds": true
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": true,
            "emitsSubagentLifecycle": true,
            "canWaitForSubagents": true,
            "canCloseSubagents": true,
            "canForkSubagentThread": true
        },
        "context": {
            "acceptsSystemContext": true,
            "acceptsDeveloperContext": true,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": true,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": true,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": true
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "strong",
            "nativeItemIds": "strong",
            "nativeRequestIds": "strong"
        },
        "runtimePolicy": {
            "enforcement": "native"
        }
    })
}

fn claude_agent_capabilities_json() -> Value {
    json!({
        "sessions": {
            "supportsMultipleProviderThreadsPerSession": false,
            "supportsModelSwitchInSession": true,
            "supportsProviderSwitchingViaHandoff": true,
            "supportsRuntimeModeSwitchInSession": false,
            "pendingRequestsSurviveRestart": false
        },
        "threads": {
            "canCreateEmptyThread": true,
            "canReadThreadSnapshot": false,
            "canRollbackThread": true,
            "canForkThread": true,
            "canForkFromTurn": true,
            "canForkFromSubagentThread": false,
            "exposesNativeThreadId": true
        },
        "turns": {
            "exposesNativeTurnId": false,
            "emitsTurnStarted": true,
            "emitsTurnCompleted": true,
            "supportsInterrupt": true,
            "supportsActiveSteering": true,
            "activeSteeringInterruptsTools": true,
            "supportsSteeringByInterruptRestart": false,
            "supportsQueuedMessages": true,
            "terminalStatusQuality": "strong"
        },
        "streaming": {
            "streamsAssistantText": true,
            "streamsReasoning": true,
            "streamsToolOutput": false,
            "streamsPlanText": false,
            "emitsMessageCompleted": true
        },
        "tools": {
            "exposesToolItemIds": true,
            "emitsToolStarted": true,
            "emitsToolCompleted": true,
            "emitsToolOutput": true,
            "supportsMcpTools": true,
            "supportsDynamicToolCallbacks": true
        },
        "approvals": {
            "supportsCommandApproval": true,
            "supportsFileReadApproval": true,
            "supportsFileChangeApproval": true,
            "supportsApplyPatchApproval": false,
            "approvalsHaveNativeRequestIds": true,
            "approvalCallbacksAreLiveOnly": true,
            "approvalsCanOriginateFromSubagents": false
        },
        "planning": {
            "emitsPlanUpdated": true,
            "emitsTodoList": true,
            "emitsProposedPlan": true,
            "supportsStructuredQuestions": true,
            "planDeltasHaveItemIds": false
        },
        "subagents": {
            "supportsSubagents": true,
            "exposesSubagentThreadIds": false,
            "emitsSubagentLifecycle": true,
            "canWaitForSubagents": false,
            "canCloseSubagents": false,
            "canForkSubagentThread": false
        },
        "context": {
            "acceptsSystemContext": true,
            "acceptsDeveloperContext": true,
            "acceptsSyntheticUserContext": true,
            "canGenerateSummaries": true,
            "canConsumeHandoffSummaries": true,
            "supportsDeltaHandoff": true,
            "supportsFullThreadHandoff": true,
            "maxRecommendedHandoffChars": null
        },
        "checkpointing": {
            "appCanCheckpointFilesystem": true,
            "supportsNestedCheckpointScopes": true,
            "providerCanRollbackConversation": true,
            "providerRollbackReturnsSnapshot": true,
            "providerCanReadConversationSnapshot": false
        },
        "identity": {
            "nativeThreadIds": "strong",
            "nativeTurnIds": "weak",
            "nativeItemIds": "strong",
            "nativeRequestIds": "strong"
        },
        "runtimePolicy": {
            "enforcement": "native"
        }
    })
}
