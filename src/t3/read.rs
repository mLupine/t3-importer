use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};

use crate::claude::path_guard::canonicalize_clean;
use crate::id::{importer_thread_driver, is_importer_id, thread_id};
use crate::model::{NativeSessionId, SourceKind, T3ProjectId, T3RunId, T3ThreadId, ThreadState};

#[derive(Debug, Clone)]
pub struct ExistingProject {
    pub project_id: T3ProjectId,
    pub title: String,
    pub workspace_root: String,
}

#[derive(Debug, Clone)]
pub struct NativeOwnerRecord {
    pub thread_id: T3ThreadId,
    pub driver: Option<String>,
    pub deleted: bool,
    pub is_importer_owned: bool,
}

#[derive(Debug, Default)]
pub struct ExistingT3State {
    pub projects_by_root: HashMap<String, ExistingProject>,
    /// Dedup union across `orchestration_v2_projection_provider_threads` AND `orchestration_v2_projection_run_attempts`.
    pub native_owners_by_id: HashMap<String, Vec<NativeOwnerRecord>>,
    pub thread_meta_by_id: HashMap<String, ThreadRowSummary>,
    pub runs_by_thread: HashMap<String, Vec<String>>,
    pub item_counts_by_thread: HashMap<String, usize>,
}

#[derive(Debug, Clone)]
pub struct ThreadRowSummary {
    pub thread_id: T3ThreadId,
    pub project_id: T3ProjectId,
    pub title: String,
    pub deleted: bool,
    pub user_renamed_title: bool,
}

impl ExistingT3State {
    pub fn load_summary(conn: &Connection) -> Result<Self> {
        let mut state = Self::default();

        // 1. Active projects indexed by both stored workspace_root and canonicalized path.
        {
            let mut stmt = conn.prepare(
                "SELECT project_id, title, workspace_root
                 FROM projection_projects
                 WHERE deleted_at IS NULL",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (pid, title, ws) = row?;
                if let Ok(project_id) = T3ProjectId::new(pid) {
                    let proj = ExistingProject {
                        project_id,
                        title,
                        workspace_root: ws.clone(),
                    };
                    state.projects_by_root.insert(ws.clone(), proj.clone());
                    if let Ok(canon) = canonicalize_clean(Path::new(&ws)) {
                        state
                            .projects_by_root
                            .entry(canon.to_string_lossy().to_string())
                            .or_insert(proj);
                    }
                }
            }
        }

        // 2. All thread summaries (including tombstones so we respect Deleted).
        {
            let mut stmt = conn.prepare(
                "SELECT thread_id, project_id, title, deleted_at IS NOT NULL,
                        COALESCE(json_extract(payload_json, '$.titleRenamed'), 0)
                 FROM orchestration_v2_projection_threads",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)? != 0,
                    r.get::<_, i64>(4)? != 0,
                ))
            })?;
            for row in rows {
                let (tid_s, pid_s, title, deleted, user_renamed_title) = row?;
                if let (Ok(tid), Ok(pid)) =
                    (T3ThreadId::new(tid_s.clone()), T3ProjectId::new(pid_s))
                {
                    state.thread_meta_by_id.insert(
                        tid_s,
                        ThreadRowSummary {
                            thread_id: tid,
                            project_id: pid,
                            title,
                            deleted,
                            user_renamed_title,
                        },
                    );
                }
            }
        }

        // 3. Dedup union: nativeThreadRef.nativeId from provider_threads + nativeThreadId from run_attempts,
        //    carrying the canonical driver (`claudeAgent`, `codex`, ...) so distinct sources sharing a UUID
        //    never shadow or tombstone each other while custom instances (`claude_work`) remain deduped.
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
        {
            let mut stmt = conn.prepare(
                "SELECT thread_id,
                        json_extract(payload_json, '$.nativeThreadRef.nativeId'),
                        COALESCE(driver, json_extract(payload_json, '$.nativeThreadRef.driver'))
                 FROM orchestration_v2_projection_provider_threads
                 WHERE thread_id IS NOT NULL
                   AND json_valid(payload_json)
                   AND json_extract(payload_json, '$.nativeThreadRef.nativeId') IS NOT NULL",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })?;
            for row in rows {
                let (tid_s, native_id, pt_driver) = row?;
                if seen_pairs.insert((native_id.clone(), tid_s.clone()))
                    && let Some(meta) = state.thread_meta_by_id.get(&tid_s)
                {
                    let resolved_driver = pt_driver
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| importer_thread_driver(&tid_s).map(ToOwned::to_owned));
                    state
                        .native_owners_by_id
                        .entry(native_id)
                        .or_default()
                        .push(NativeOwnerRecord {
                            thread_id: meta.thread_id.clone(),
                            driver: resolved_driver,
                            deleted: meta.deleted,
                            is_importer_owned: is_importer_id(&tid_s),
                        });
                }
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT ra.thread_id,
                        json_extract(ra.payload_json, '$.nativeThreadId'),
                        COALESCE(pt.driver, json_extract(pt.payload_json, '$.nativeThreadRef.driver'))
                 FROM orchestration_v2_projection_run_attempts ra
                 LEFT JOIN orchestration_v2_projection_provider_threads pt
                   ON pt.provider_thread_id = ra.provider_thread_id
                 WHERE ra.thread_id IS NOT NULL
                   AND json_valid(ra.payload_json)
                   AND json_extract(ra.payload_json, '$.nativeThreadId') IS NOT NULL",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })?;
            for row in rows {
                let (tid_s, native_id, pt_driver) = row?;
                if seen_pairs.insert((native_id.clone(), tid_s.clone()))
                    && let Some(meta) = state.thread_meta_by_id.get(&tid_s)
                {
                    let resolved_driver = pt_driver
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| importer_thread_driver(&tid_s).map(ToOwned::to_owned));
                    state
                        .native_owners_by_id
                        .entry(native_id)
                        .or_default()
                        .push(NativeOwnerRecord {
                            thread_id: meta.thread_id.clone(),
                            driver: resolved_driver,
                            deleted: meta.deleted,
                            is_importer_owned: is_importer_id(&tid_s),
                        });
                }
            }
        }

        // 4. Runs and item counts for all importer-owned threads (indexed range scan).
        {
            let mut stmt = conn.prepare(
                "SELECT thread_id, run_id
                 FROM orchestration_v2_projection_runs
                 WHERE thread_id >= 't3-importer:v1:' AND thread_id < 't3-importer:v1;'
                 ORDER BY thread_id, ordinal",
            )?;
            let rows =
                stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for row in rows {
                let (tid_s, rid_s) = row?;
                state.runs_by_thread.entry(tid_s).or_default().push(rid_s);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT thread_id, item_count
                 FROM orchestration_v2_projection_thread_item_counts
                 WHERE thread_id >= 't3-importer:v1:' AND thread_id < 't3-importer:v1;'",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            for row in rows {
                let (tid_s, count) = row?;
                state
                    .item_counts_by_thread
                    .insert(tid_s, count.max(0) as usize);
            }
        }

        Ok(state)
    }

    pub fn resolve_project(&self, project_root: &Path) -> Option<&ExistingProject> {
        let key = project_root.to_string_lossy();
        if let Some(p) = self.projects_by_root.get(key.as_ref()) {
            return Some(p);
        }
        if let Ok(canon) = canonicalize_clean(project_root) {
            let ck = canon.to_string_lossy();
            if let Some(p) = self.projects_by_root.get(ck.as_ref()) {
                return Some(p);
            }
        }
        None
    }

    /// Targeted O(1) primary-key refresh for a single session and its project root during a batch
    /// `apply`, avoiding repeated full-table scans on multi-GB databases.
    pub fn refresh_for_session(
        &mut self,
        conn: &Connection,
        source: SourceKind,
        native_id: &NativeSessionId,
        project_root: &Path,
    ) -> Result<()> {
        let ws = project_root.to_string_lossy().to_string();
        let canon_ws = canonicalize_clean(project_root)
            .ok()
            .map(|p| p.to_string_lossy().to_string());
        {
            let mut stmt = conn.prepare(
                "SELECT project_id, title, workspace_root
                 FROM projection_projects
                 WHERE deleted_at IS NULL
                   AND (workspace_root = ?1 OR (?2 IS NOT NULL AND workspace_root = ?2))",
            )?;
            let rows = stmt.query_map(rusqlite::params![ws, canon_ws], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (pid, title, row_ws) = row?;
                if let Ok(project_id) = T3ProjectId::new(pid) {
                    let proj = ExistingProject {
                        project_id,
                        title,
                        workspace_root: row_ws.clone(),
                    };
                    self.projects_by_root.insert(row_ws, proj.clone());
                    if let Some(cws) = &canon_ws {
                        self.projects_by_root.insert(cws.clone(), proj);
                    }
                }
            }
        }

        let expected_tid = thread_id(source, native_id).into_inner();
        let row: Option<(String, String, bool, bool)> = conn
            .query_row(
                "SELECT project_id, title, deleted_at IS NOT NULL,
                        COALESCE(json_extract(payload_json, '$.titleRenamed'), 0) != 0
                 FROM orchestration_v2_projection_threads
                 WHERE thread_id = ?1",
                [&expected_tid],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get::<_, i64>(2)? != 0,
                        r.get::<_, i64>(3)? != 0,
                    ))
                },
            )
            .optional()?;

        if let Some((pid_s, title, deleted, user_renamed_title)) = row
            && let (Ok(tid), Ok(pid)) = (
                T3ThreadId::new(expected_tid.clone()),
                T3ProjectId::new(pid_s),
            )
        {
            self.thread_meta_by_id.insert(
                expected_tid.clone(),
                ThreadRowSummary {
                    thread_id: tid,
                    project_id: pid,
                    title,
                    deleted,
                    user_renamed_title,
                },
            );
            let mut stmt = conn.prepare(
                "SELECT run_id FROM orchestration_v2_projection_runs
                 WHERE thread_id = ?1 ORDER BY ordinal",
            )?;
            let runs: Vec<String> = stmt
                .query_map([&expected_tid], |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            self.runs_by_thread.insert(expected_tid.clone(), runs);

            let cnt: i64 = conn
                .query_row(
                    "SELECT COALESCE(item_count, 0)
                     FROM orchestration_v2_projection_thread_item_counts
                     WHERE thread_id = ?1",
                    [&expected_tid],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            self.item_counts_by_thread
                .insert(expected_tid, cnt.max(0) as usize);
        } else {
            self.thread_meta_by_id.remove(&expected_tid);
            self.runs_by_thread.remove(&expected_tid);
            self.item_counts_by_thread.remove(&expected_tid);
        }
        Ok(())
    }

    /// Derives the authoritative 5-variant `ThreadState` purely from existing DB rows.
    pub fn classify_thread(&self, source: SourceKind, native_id: &NativeSessionId) -> ThreadState {
        let expected_tid = thread_id(source, native_id);

        // 1. Check if our deterministic importer thread row already exists.
        if let Some(meta) = self.thread_meta_by_id.get(expected_tid.as_str()) {
            if meta.deleted {
                return ThreadState::Deleted {
                    thread_id: meta.thread_id.clone(),
                };
            }
            let runs = self
                .runs_by_thread
                .get(expected_tid.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut importer_runs = Vec::new();
            let mut native_t3_runs = 0usize;
            for rid in runs {
                if is_importer_id(rid) {
                    if let Ok(r) = T3RunId::new(rid.clone()) {
                        importer_runs.push(r);
                    }
                } else {
                    native_t3_runs += 1;
                }
            }
            if native_t3_runs > 0 {
                return ThreadState::Continued {
                    thread_id: meta.thread_id.clone(),
                    importer_run_count: importer_runs.len(),
                    native_t3_run_count: native_t3_runs,
                };
            }
            return ThreadState::Imported {
                thread_id: meta.thread_id.clone(),
                existing_run_ids: importer_runs,
                existing_item_count: self
                    .item_counts_by_thread
                    .get(expected_tid.as_str())
                    .copied()
                    .unwrap_or(0),
                user_renamed_title: meta.user_renamed_title,
            };
        }

        // 2. Check dedup union across provider_threads and run_attempts (scoped to matching driver
        //    so distinct drivers like Claude and Codex sharing a UUID never collide or cross-tombstone).
        let target_driver = source.t3_driver();
        if let Some(owners) = self.native_owners_by_id.get(native_id.as_str()) {
            let matching =
                |o: &&NativeOwnerRecord| o.driver.as_deref().is_none_or(|d| d == target_driver);
            if let Some(active_t3) = owners
                .iter()
                .filter(matching)
                .find(|o| !o.deleted && !o.is_importer_owned)
            {
                return ThreadState::T3Owned {
                    thread_id: active_t3.thread_id.clone(),
                };
            }
            if let Some(deleted_any) = owners.iter().filter(matching).find(|o| o.deleted) {
                return ThreadState::Deleted {
                    thread_id: deleted_any.thread_id.clone(),
                };
            }
        }

        ThreadState::Absent
    }
}
