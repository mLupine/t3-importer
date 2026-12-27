use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::id::{IMPORTER_PREFIX, attachment_disk_filename};
use crate::model::{AttachmentKind, T3AttachmentId};
use crate::t3::T3Paths;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyIssue {
    pub severity: String,
    pub scope: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub imported_projects: usize,
    pub imported_threads: usize,
    pub imported_subagent_threads: usize,
    pub imported_runs: usize,
    pub imported_messages: usize,
    pub imported_turn_items: usize,
    pub checked_attachments: usize,
    pub fts5_ok: bool,
    pub issues: Vec<VerifyIssue>,
}

impl VerifyReport {
    pub fn is_clean(&self) -> bool {
        self.issues.iter().all(|i| i.severity != "error")
    }
}

pub fn verify_imported_state(conn: &Connection, paths: &T3Paths) -> Result<VerifyReport> {
    let like_pat = format!("{IMPORTER_PREFIX}%");
    let sub_pat = format!("{IMPORTER_PREFIX}subagent-thread:%");

    let imported_projects: usize = conn.query_row(
        "SELECT COUNT(*) FROM projection_projects WHERE project_id LIKE ?1 AND deleted_at IS NULL",
        [&like_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let imported_threads: usize = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_threads
         WHERE thread_id LIKE ?1 AND thread_id NOT LIKE ?2 AND deleted_at IS NULL",
        [&like_pat, &sub_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let imported_subagent_threads: usize = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_threads
         WHERE thread_id LIKE ?1 AND deleted_at IS NULL",
        [&sub_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let imported_runs: usize = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_runs WHERE thread_id LIKE ?1",
        [&like_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let imported_messages: usize = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_messages WHERE thread_id LIKE ?1",
        [&like_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let imported_turn_items: usize = conn.query_row(
        "SELECT COUNT(*) FROM orchestration_v2_projection_turn_items WHERE thread_id LIKE ?1",
        [&like_pat],
        |r| r.get::<_, i64>(0),
    )? as usize;

    let mut issues = Vec::new();

    // 1. Verify turn_items <-> turn_item_positions 1:1 parity & ordinal match.
    {
        let mut stmt = conn.prepare(
            "SELECT ti.thread_id, ti.turn_item_id, ti.ordinal, p.ordinal
             FROM orchestration_v2_projection_turn_items ti
             LEFT JOIN orchestration_v2_turn_item_positions p
               ON p.thread_id = ti.thread_id AND p.turn_item_id = ti.turn_item_id
             WHERE ti.thread_id LIKE ?1
               AND (p.ordinal IS NULL OR p.ordinal <> ti.ordinal)",
        )?;
        for row in stmt.query_map([&like_pat], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, Option<i64>>(3)?,
            ))
        })? {
            let (tid, iid, ti_ord, p_ord) = row?;
            issues.push(VerifyIssue {
                severity: "error".into(),
                scope: tid,
                message: format!(
                    "position mismatch for turn_item {iid}: item ordinal={ti_ord}, position ordinal={p_ord:?}"
                ),
            });
        }
    }

    // 2. Verify thread item count trigger table matches actual row count.
    {
        let mut stmt = conn.prepare(
            "SELECT t.thread_id,
                    (SELECT COUNT(*) FROM orchestration_v2_projection_turn_items ti WHERE ti.thread_id = t.thread_id) AS actual,
                    COALESCE(c.item_count, 0) AS cached
             FROM orchestration_v2_projection_threads t
             LEFT JOIN orchestration_v2_projection_thread_item_counts c ON c.thread_id = t.thread_id
             WHERE t.thread_id LIKE ?1 AND t.deleted_at IS NULL",
        )?;
        for row in stmt.query_map([&like_pat], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })? {
            let (tid, actual, cached) = row?;
            if actual != cached {
                issues.push(VerifyIssue {
                    severity: "error".into(),
                    scope: tid,
                    message: format!(
                        "thread_item_counts mismatch: actual={actual}, cached={cached}"
                    ),
                });
            }
        }
    }

    // 3. Verify every imported thread has a `thread.created` event and watermark >= max sequence.
    {
        let mut stmt = conn.prepare(
            "SELECT t.thread_id
             FROM orchestration_v2_projection_threads t
             WHERE t.thread_id LIKE ?1
               AND NOT EXISTS (
                 SELECT 1 FROM orchestration_events e
                 WHERE e.aggregate_kind = 'thread'
                   AND e.stream_id = t.thread_id
                   AND e.event_type = 'thread.created'
               )",
        )?;
        for row in stmt.query_map([&like_pat], |r| r.get::<_, String>(0))? {
            let tid = row?;
            issues.push(VerifyIssue {
                severity: "error".into(),
                scope: tid,
                message: "missing `thread.created` anchor row in orchestration_events".into(),
            });
        }
    }

    let max_seq: i64 = conn.query_row(
        "SELECT COALESCE(MAX(sequence), 0) FROM orchestration_events WHERE aggregate_kind = 'thread'",
        [],
        |r| r.get(0),
    )?;
    let last_seq: i64 = conn
        .query_row(
            "SELECT COALESCE(last_sequence, 0) FROM orchestration_v2_projection_metadata
             WHERE projection_name = 'thread-projections'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if max_seq > last_seq {
        issues.push(VerifyIssue {
            severity: "error".into(),
            scope: "orchestration_v2_projection_metadata".into(),
            message: format!(
                "thread-projections last_sequence ({last_seq}) lags behind orchestration_events MAX(sequence) ({max_seq})"
            ),
        });
    }

    // 4. Verify every referenced attachment on imported messages exists on disk.
    let mut checked_attachments = 0usize;
    {
        let mut stmt = conn.prepare(
            "SELECT thread_id, payload_json FROM orchestration_v2_projection_messages
             WHERE thread_id LIKE ?1",
        )?;
        for row in stmt.query_map([&like_pat], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })? {
            let (tid, raw) = row?;
            let val: Value = match serde_json::from_str(&raw) {
                Ok(v) => v,
                Err(e) => {
                    issues.push(VerifyIssue {
                        severity: "error".into(),
                        scope: tid,
                        message: format!("invalid JSON in message payload: {e}"),
                    });
                    continue;
                }
            };
            if let Some(atts) = val.get("attachments").and_then(Value::as_array) {
                for a in atts {
                    let Some(id_str) = a.get("id").and_then(Value::as_str) else {
                        continue;
                    };
                    let Ok(att_id) = T3AttachmentId::new(id_str) else {
                        continue;
                    };
                    let kind = match a.get("type").and_then(Value::as_str) {
                        Some("image") => AttachmentKind::Image,
                        _ => AttachmentKind::File,
                    };
                    let mime = a.get("mimeType").and_then(Value::as_str).unwrap_or("");
                    let name = a.get("name").and_then(Value::as_str).unwrap_or("");
                    let fname = attachment_disk_filename(&att_id, kind, mime, name);
                    let fpath = paths.attachments_dir.join(&fname);
                    checked_attachments += 1;
                    if !fpath.is_file() {
                        issues.push(VerifyIssue {
                            severity: "error".into(),
                            scope: tid.clone(),
                            message: format!(
                                "missing attachment file on disk: {}",
                                fpath.display()
                            ),
                        });
                    }
                }
            }
        }
    }

    // 5. Verify referential integrity for importer-owned rows (no dangling node/run/provider_turn refs).
    for (label, sql) in [
        (
            "dangling provider_threads.owner_node_id",
            "SELECT pt.thread_id, pt.provider_thread_id, pt.owner_node_id
             FROM orchestration_v2_projection_provider_threads pt
             JOIN orchestration_v2_projection_threads t ON t.thread_id = pt.thread_id
             WHERE pt.thread_id LIKE ?1
               AND t.deleted_at IS NULL
               AND pt.owner_node_id IS NOT NULL
               AND NOT EXISTS (
                 SELECT 1 FROM orchestration_v2_projection_nodes n
                 WHERE n.node_id = pt.owner_node_id
               )",
        ),
        (
            "dangling child thread forkedFrom.nodeId",
            "SELECT t.thread_id, t.thread_id, json_extract(t.payload_json, '$.forkedFrom.nodeId')
             FROM orchestration_v2_projection_threads t
             WHERE t.thread_id LIKE ?1
               AND t.deleted_at IS NULL
               AND json_extract(t.payload_json, '$.forkedFrom.nodeId') IS NOT NULL
               AND NOT EXISTS (
                 SELECT 1 FROM orchestration_v2_projection_nodes n
                 WHERE n.node_id = json_extract(t.payload_json, '$.forkedFrom.nodeId')
               )",
        ),
        (
            "dangling plans.run_id or plans.node_id",
            "SELECT p.thread_id, p.plan_id, COALESCE(p.run_id, '') || ':' || p.node_id
             FROM orchestration_v2_projection_plans p
             WHERE p.thread_id LIKE ?1
               AND (
                 (p.run_id IS NOT NULL AND NOT EXISTS (
                   SELECT 1 FROM orchestration_v2_projection_runs r WHERE r.run_id = p.run_id
                 ))
                 OR NOT EXISTS (
                   SELECT 1 FROM orchestration_v2_projection_nodes n WHERE n.node_id = p.node_id
                 )
               )",
        ),
        (
            "dangling turn_items.provider_turn_id",
            "SELECT ti.thread_id, ti.turn_item_id, ti.provider_turn_id
             FROM orchestration_v2_projection_turn_items ti
             WHERE ti.thread_id LIKE ?1
               AND ti.provider_turn_id IS NOT NULL
               AND NOT EXISTS (
                 SELECT 1 FROM orchestration_v2_projection_provider_turns pt
                 WHERE pt.provider_turn_id = ti.provider_turn_id
               )",
        ),
        (
            "dangling nodes.provider_turn_id",
            "SELECT n.thread_id, n.node_id, n.provider_turn_id
             FROM orchestration_v2_projection_nodes n
             WHERE n.thread_id LIKE ?1
               AND n.provider_turn_id IS NOT NULL
               AND NOT EXISTS (
                 SELECT 1 FROM orchestration_v2_projection_provider_turns pt
                 WHERE pt.provider_turn_id = n.provider_turn_id
               )",
        ),
    ] {
        let mut stmt = conn.prepare(sql)?;
        for row in stmt.query_map([&like_pat], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })? {
            let (tid, row_id, bad_ref) = row?;
            issues.push(VerifyIssue {
                severity: "error".into(),
                scope: tid,
                message: format!("{label} on {row_id}: missing target `{bad_ref}`"),
            });
        }
    }

    // 6. Verify FTS5 tables are queryable & non-corrupt.
    let fts5_ok = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_message_search",
            [],
            |r| r.get::<_, i64>(0),
        )
        .is_ok()
        && conn
            .query_row(
                "SELECT COUNT(*) FROM orchestration_v2_message_cjk_search",
                [],
                |r| r.get::<_, i64>(0),
            )
            .is_ok();
    if !fts5_ok {
        issues.push(VerifyIssue {
            severity: "error".into(),
            scope: "fts5".into(),
            message: "FTS5 message search tables failed query check".into(),
        });
    }

    Ok(VerifyReport {
        imported_projects,
        imported_threads,
        imported_subagent_threads,
        imported_runs,
        imported_messages,
        imported_turn_items,
        checked_attachments,
        fts5_ok,
        issues,
    })
}
