pub mod artifacts;
pub mod jsonl;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDateTime, Utc};
use serde_json::Value;

use crate::antigravity::artifacts::{
    collect_antigravity_project_settings, collect_antigravity_sidecar_artifacts,
    decode_file_uri_or_path, normalize_antigravity_model_selection,
};
use crate::antigravity::jsonl::{
    clean_user_input_text, has_t3_instructions_envelope, looks_like_uuid,
    parse_antigravity_transcript, parse_system_message_envelope, summarize_antigravity_prompt,
};
use crate::claude::jsonl::NoImportableTurnsError;
use crate::claude::path_guard::{
    canonicalize_clean, deterministic_file_mtime, expected_owner_uid, has_no_symlink_chain,
    is_regular_non_symlink_dir, is_regular_non_symlink_file,
};
use crate::model::{
    CanonicalItem, CanonicalSession, CanonicalSubagent, DiscoveredSession, EntrypointKind,
    ItemStatus, NativeSessionId, RuntimeMode, SourceKind,
};
use crate::opencode::open_external_sqlite_ro_checked;

const MAX_SUBAGENT_DEPTH: usize = 8;

const KNOWN_APP_DATA_SUBDIRS: &[&str] = &[
    "antigravity-cli",
    "antigravity",
    "antigravity-ide",
    "jetski",
];

#[derive(Clone)]
pub struct AntigravitySourceConfig {
    pub gemini_dir: PathBuf,
    pub app_data_roots: Vec<PathBuf>,
    catalog_cache: Arc<Mutex<Option<Arc<AntigravityCatalog>>>>,
}

impl std::fmt::Debug for AntigravitySourceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AntigravitySourceConfig")
            .field("gemini_dir", &self.gemini_dir)
            .field("app_data_roots", &self.app_data_roots)
            .finish()
    }
}

impl AntigravitySourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_app) = std::env::var("ANTIGRAVITY_APP_DATA_DIR") {
            let trimmed = env_app.trim();
            let pb = PathBuf::from(trimmed);
            if !trimmed.is_empty() && !is_t3_managed_antigravity_path(&pb) {
                return Ok(Self::from_base_dir(pb));
            }
        }
        if let Ok(env_gemini) = std::env::var("GEMINI_HOME") {
            let trimmed = env_gemini.trim();
            let pb = PathBuf::from(trimmed);
            if !trimmed.is_empty() && !is_t3_managed_antigravity_path(&pb) {
                return Ok(Self::from_base_dir(pb));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        Ok(Self::from_base_dir(home.join(".gemini")))
    }

    /// Constructs a hermetic `AntigravitySourceConfig` rooted at `raw_dir`.
    ///
    /// Supports both:
    /// - A direct `<appDataDir>` containing `brain/` or `conversation_summaries.db`
    ///   (e.g. `~/.gemini/antigravity-cli` or a standalone isolated directory).
    /// - A `<geminiDir>` parent containing one or more `<appDataDir>` subdirectories
    ///   (`antigravity-cli`, `antigravity`, `antigravity-ide`, `jetski`, or other
    ///   non-symlink `antigravity*` roots excluding `antigravity-backup`).
    pub fn from_base_dir(raw_dir: PathBuf) -> Self {
        let base_dir = canonicalize_clean(&raw_dir).unwrap_or(raw_dir);
        let is_direct_app_data = is_regular_non_symlink_dir(&base_dir.join("brain"))
            || is_regular_non_symlink_file(&base_dir.join("conversation_summaries.db"));

        let app_data_roots = if is_direct_app_data {
            vec![base_dir.clone()]
        } else {
            discover_app_data_roots(&base_dir)
        };

        Self {
            gemini_dir: base_dir,
            app_data_roots,
            catalog_cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = None;
        }
    }

    fn catalog(&self) -> Result<Arc<AntigravityCatalog>> {
        if let Ok(guard) = self.catalog_cache.lock()
            && let Some(ref cached) = *guard
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(build_antigravity_catalog(self)?);
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(built)
    }
}

fn is_t3_managed_antigravity_path(path: &Path) -> bool {
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "antigravity-acp")
    {
        return true;
    }
    let normalized = path.to_string_lossy().replace('\\', "/");
    normalized.contains("/userdata/providers/antigravity/")
        || normalized.ends_with("/userdata/providers/antigravity")
}

fn discover_app_data_roots(gemini_dir: &Path) -> Vec<PathBuf> {
    if !is_regular_non_symlink_dir(gemini_dir) {
        return Vec::new();
    }
    let mut roots = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for name in KNOWN_APP_DATA_SUBDIRS {
        let p = gemini_dir.join(name);
        if is_valid_app_data_dir(&p) && seen.insert(p.clone()) {
            roots.push(p);
        }
    }

    if let Ok(entries) = fs::read_dir(gemini_dir) {
        let mut extras: Vec<PathBuf> = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name == "antigravity-backup" || name == "antigravity-acp" {
                continue;
            }
            if name.starts_with("antigravity") {
                let p = entry.path();
                if is_valid_app_data_dir(&p) && seen.insert(p.clone()) {
                    extras.push(p);
                }
            }
        }
        extras.sort();
        roots.extend(extras);
    }

    roots
}

fn is_valid_app_data_dir(dir: &Path) -> bool {
    is_regular_non_symlink_dir(dir)
        && (is_regular_non_symlink_dir(&dir.join("brain"))
            || is_regular_non_symlink_file(&dir.join("conversation_summaries.db")))
}

#[derive(Debug, Clone)]
pub(crate) struct AntigravitySessionMeta {
    pub id: String,
    pub app_data_root: PathBuf,
    pub brain_dir: PathBuf,
    pub primary_transcript: PathBuf,
    pub compact_transcript: Option<PathBuf>,
    pub title: Option<String>,
    pub has_explicit_title: bool,
    pub cwd: Option<PathBuf>,
    pub archived_at: Option<DateTime<Utc>>,
    pub parent_id: Option<String>,
    pub agent_name: Option<String>,
    pub entrypoint: EntrypointKind,
    pub file_bytes: u64,
    pub modified_at: Option<DateTime<Utc>>,
    pub tool_result_count: usize,
    pub has_importable_steps: bool,
}

#[derive(Debug, Default)]
pub(crate) struct AntigravityCatalog {
    pub sessions: HashMap<String, AntigravitySessionMeta>,
    pub children_by_parent: HashMap<String, Vec<String>>,
    pub parent_by_child: HashMap<String, String>,
    pub top_level_ids: HashSet<String>,
}

#[derive(Debug, Default)]
struct DbSummaryRow {
    title: Option<String>,
    workspace_uris: Vec<String>,
    parent_id: Option<String>,
    agent_name: Option<String>,
    last_modified: Option<DateTime<Utc>>,
}

#[derive(Debug, Default)]
struct CacheSummaryRow {
    title: Option<String>,
    workspace_uris: Vec<String>,
    archived: bool,
    updated_at: Option<DateTime<Utc>>,
    agent_name: Option<String>,
}

fn build_antigravity_catalog(cfg: &AntigravitySourceConfig) -> Result<AntigravityCatalog> {
    let mut sessions: HashMap<String, AntigravitySessionMeta> = HashMap::new();

    for root in &cfg.app_data_roots {
        let brain_root = root.join("brain");
        if !is_regular_non_symlink_dir(&brain_root) {
            continue;
        }
        let db_rows = read_summaries_db_for_root(root)?;
        let cache_rows = read_conversation_metadata_cache(root);
        let root_is_acp = root
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "antigravity-acp");

        let Ok(entries) = fs::read_dir(&brain_root) else {
            continue;
        };
        for entry in entries.flatten() {
            let id = entry.file_name().to_string_lossy().to_string();
            if NativeSessionId::new(&id).is_err() {
                continue;
            }
            let bdir = entry.path();
            if !is_regular_non_symlink_dir(&bdir) {
                continue;
            }
            let logs_dir = bdir.join(".system_generated").join("logs");
            if !has_no_symlink_chain(&brain_root, &logs_dir) {
                continue;
            }

            let full_path = logs_dir.join("transcript_full.jsonl");
            let compact_path = logs_dir.join("transcript.jsonl");
            let has_full = is_regular_non_symlink_file(&full_path);
            let has_compact = is_regular_non_symlink_file(&compact_path);
            if !has_full && !has_compact {
                continue;
            }
            let (primary_transcript, compact_transcript) = if has_full {
                (full_path, has_compact.then_some(compact_path))
            } else {
                (compact_path, None)
            };

            let file_bytes = fs::metadata(&primary_transcript)
                .map(|m| m.len())
                .unwrap_or(0);
            if file_bytes == 0 {
                continue;
            }

            let db_row = db_rows.get(&id);
            let cache_row = cache_rows.get(&id);
            let pbtxt_title = read_annotation_title(root, &id);
            let meta_file = read_conversation_meta_file(root, &id);
            let probe = probe_transcript_header(&primary_transcript);

            // Title precedence: annotations/*.pbtxt -> conversation_summaries.db -> cache -> first user prompt
            let explicit_title = pbtxt_title
                .or_else(|| db_row.and_then(|r| r.title.clone()))
                .or_else(|| cache_row.and_then(|r| r.title.clone()))
                .filter(|t| !t.trim().is_empty());
            let has_explicit_title = explicit_title.is_some();
            let title = explicit_title.or_else(|| probe.first_prompt_summary.clone());

            // Workspace precedence: conversation_summaries.db -> conversations/<id>.meta -> cache
            let cwd = db_row
                .and_then(|r| first_decoded_workspace_uri(&r.workspace_uris))
                .or_else(|| meta_file.as_ref().and_then(|m| m.cwd.clone()))
                .or_else(|| cache_row.and_then(|r| first_decoded_workspace_uri(&r.workspace_uris)));

            // 4-way parent detection: DB -> transcript step 0 SYSTEM_MESSAGE -> .system_generated/messages/*.json
            let parent_id = db_row
                .and_then(|r| r.parent_id.clone())
                .or_else(|| probe.parent_id_from_step0.clone())
                .or_else(|| detect_parent_from_messages_dir(&brain_root, &bdir));

            let agent_name = db_row
                .and_then(|r| r.agent_name.clone())
                .or_else(|| cache_row.and_then(|r| r.agent_name.clone()))
                .filter(|s| !s.trim().is_empty());

            let entrypoint = if root_is_acp
                || probe.has_t3_instructions
                || meta_file.as_ref().is_some_and(|m| m.is_t3_acp)
            {
                EntrypointKind::T3Code
            } else {
                EntrypointKind::Cli
            };

            let mtime = Some(deterministic_file_mtime(&primary_transcript));
            let modified_at = db_row
                .and_then(|r| r.last_modified)
                .or_else(|| cache_row.and_then(|r| r.updated_at))
                .or(mtime);

            let archived_at = if cache_row.is_some_and(|r| r.archived) {
                modified_at.or(mtime)
            } else {
                None
            };

            let steps_dir = bdir.join(".system_generated").join("steps");
            let tool_result_count = if has_no_symlink_chain(&brain_root, &steps_dir) {
                fs::read_dir(&steps_dir)
                    .map(|rd| rd.flatten().count())
                    .unwrap_or(0)
            } else {
                0
            };

            let meta = AntigravitySessionMeta {
                id: id.clone(),
                app_data_root: root.clone(),
                brain_dir: bdir,
                primary_transcript,
                compact_transcript,
                title,
                has_explicit_title,
                cwd,
                archived_at,
                parent_id,
                agent_name,
                entrypoint,
                file_bytes,
                modified_at,
                tool_result_count,
                has_importable_steps: probe.has_importable_steps,
            };

            // Global cross-root deduplication by conversation UUID (prevents AdditionalConvoDir dupes).
            match sessions.get(&id) {
                Some(existing) if existing.file_bytes >= meta.file_bytes => {}
                _ => {
                    sessions.insert(id, meta);
                }
            }
        }
    }

    // Build authoritative parent/child graph with cycle & orphan promotion so no session vanishes.
    let mut parent_by_child: HashMap<String, String> = HashMap::new();
    let mut children_by_parent: HashMap<String, Vec<String>> = HashMap::new();

    for (id, meta) in &sessions {
        if let Some(ref pid) = meta.parent_id
            && pid != id
            && let Some(parent_meta) = sessions.get(pid)
            && parent_meta.has_importable_steps
            && !creates_parent_cycle(id, pid, &sessions)
        {
            parent_by_child.insert(id.clone(), pid.clone());
        }
    }

    // Promote any node whose ancestor chain exceeds MAX_SUBAGENT_DEPTH to top-level so deep
    // subagent chains (depth 9..N) are preserved rather than silently dropped (`M7`).
    let overflow_ids: Vec<String> = parent_by_child
        .keys()
        .filter(|id| parent_chain_depth(id, &parent_by_child) > MAX_SUBAGENT_DEPTH)
        .cloned()
        .collect();
    for oid in overflow_ids {
        parent_by_child.remove(&oid);
    }

    for (child_id, pid) in &parent_by_child {
        children_by_parent
            .entry(pid.clone())
            .or_default()
            .push(child_id.clone());
    }
    for list in children_by_parent.values_mut() {
        list.sort();
    }

    let top_level_ids: HashSet<String> = sessions
        .keys()
        .filter(|id| !parent_by_child.contains_key(*id))
        .cloned()
        .collect();

    Ok(AntigravityCatalog {
        sessions,
        children_by_parent,
        parent_by_child,
        top_level_ids,
    })
}

fn parent_chain_depth(id: &str, parent_by_child: &HashMap<String, String>) -> usize {
    let mut depth = 0usize;
    let mut cur = id;
    let mut seen = HashSet::new();
    seen.insert(cur);
    while let Some(pid) = parent_by_child.get(cur) {
        if !seen.insert(pid.as_str()) {
            break;
        }
        depth += 1;
        cur = pid.as_str();
    }
    depth
}

fn creates_parent_cycle(
    start_id: &str,
    initial_parent: &str,
    sessions: &HashMap<String, AntigravitySessionMeta>,
) -> bool {
    let mut cur = Some(initial_parent);
    let mut seen: HashSet<&str> = HashSet::new();
    while let Some(id) = cur {
        if id == start_id {
            return true;
        }
        if !seen.insert(id) {
            // Ancestor has its own self-loop/cycle (`P -> P`), which does NOT put `start_id` in a cycle (`L8`).
            return false;
        }
        cur = sessions.get(id).and_then(|m| m.parent_id.as_deref());
    }
    false
}

fn read_summaries_db_for_root(root: &Path) -> Result<HashMap<String, DbSummaryRow>> {
    let mut out = HashMap::new();
    let db_path = root.join("conversation_summaries.db");
    // If `conversation_summaries.db` is genuinely absent (e.g. brain-only root), return empty map.
    // If it exists (or is a symlink / corrupt / exclusively locked / schema-broken), fail closed
    // so we NEVER strip titles, workspaces, or parent links on re-import (`H2`)!
    if fs::symlink_metadata(&db_path).is_err() {
        return Ok(out);
    }
    let conn = open_external_sqlite_ro_checked(&db_path, "Antigravity").with_context(|| {
        format!(
            "failed opening Antigravity summaries database {} (refusing to proceed without titles/workspaces/parent links; pass `--source claude|codex|opencode` to skip Antigravity)",
            db_path.display()
        )
    })?;

    let mut stmt = conn
        .prepare(
            "SELECT conversation_id, title, workspace_uris, last_modified_time,
                    parent_conversation_id, agent_name
             FROM conversation_summaries",
        )
        .with_context(|| format!("querying conversation_summaries in {}", db_path.display()))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1).unwrap_or_default(),
                r.get::<_, String>(2).unwrap_or_default(),
                r.get::<_, String>(3).unwrap_or_default(),
                r.get::<_, String>(4).unwrap_or_default(),
                r.get::<_, String>(5).unwrap_or_default(),
            ))
        })
        .with_context(|| format!("reading conversation_summaries in {}", db_path.display()))?;
    for row in rows {
        let (cid, title, ws_json, lm_str, parent_str, agent_name) = row.with_context(|| {
            format!(
                "decoding conversation_summaries row in {}",
                db_path.display()
            )
        })?;
        let workspace_uris: Vec<String> = serde_json::from_str(&ws_json).unwrap_or_default();
        out.insert(
            cid,
            DbSummaryRow {
                title: (!title.trim().is_empty()).then_some(title),
                workspace_uris,
                parent_id: (!parent_str.trim().is_empty()).then_some(parent_str),
                agent_name: (!agent_name.trim().is_empty()).then_some(agent_name),
                last_modified: parse_antigravity_db_timestamp(&lm_str),
            },
        );
    }

    if let Ok(mut stmt) =
        conn.prepare("SELECT conversation_id, parent_id FROM conversation_parents")
        && let Ok(rows) =
            stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
    {
        for (cid, pid) in rows.flatten() {
            if !pid.trim().is_empty() {
                let entry = out.entry(cid).or_default();
                if entry.parent_id.is_none() {
                    entry.parent_id = Some(pid);
                }
            }
        }
    }

    Ok(out)
}

fn parse_antigravity_db_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with("0001-01-01") {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    let normalized = trimmed.replacen(' ', "T", 1);
    if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f%:z",
        "%Y-%m-%d %H:%M:%S%:z",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(dt) = DateTime::parse_from_str(trimmed, fmt) {
            return Some(dt.with_timezone(&Utc));
        }
        if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(ndt.and_utc());
        }
    }
    None
}

fn read_conversation_metadata_cache(root: &Path) -> HashMap<String, CacheSummaryRow> {
    let mut out = HashMap::new();
    let path = root.join("cache").join("conversation_metadata.json");
    if !is_regular_non_symlink_file(&path) {
        return out;
    }
    let Ok(raw) = fs::read_to_string(&path) else {
        return out;
    };
    let Ok(val) = serde_json::from_str::<Value>(raw.strip_prefix('\u{FEFF}').unwrap_or(&raw))
    else {
        return out;
    };
    let Some(convos) = val.get("conversations").and_then(Value::as_object) else {
        return out;
    };
    for (cid, entry) in convos {
        let Some(sum) = entry.get("summary").and_then(Value::as_object) else {
            continue;
        };
        let title = sum
            .get("Title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let workspace_uris = sum
            .get("WorkspaceURIs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let archived = sum
            .get("Archived")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let updated_at = sum
            .get("UpdatedAt")
            .and_then(Value::as_str)
            .and_then(parse_antigravity_db_timestamp);
        let agent_name = sum
            .get("AgentName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        out.insert(
            cid.clone(),
            CacheSummaryRow {
                title,
                workspace_uris,
                archived,
                updated_at,
                agent_name,
            },
        );
    }
    out
}

fn read_annotation_title(root: &Path, conv_id: &str) -> Option<String> {
    let path = root.join("annotations").join(format!("{conv_id}.pbtxt"));
    if !is_regular_non_symlink_file(&path) {
        return None;
    }
    let raw = fs::read_to_string(&path).ok()?;
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("title:") {
            let val = rest.trim();
            if let Ok(unquoted) = serde_json::from_str::<String>(val) {
                let clean = unquoted.trim();
                if !clean.is_empty() {
                    return Some(clean.to_string());
                }
            } else {
                let clean = val.trim_matches('"').trim();
                if !clean.is_empty() {
                    return Some(clean.to_string());
                }
            }
        }
    }
    None
}

struct ConversationMetaFile {
    cwd: Option<PathBuf>,
    is_t3_acp: bool,
}

fn read_conversation_meta_file(root: &Path, conv_id: &str) -> Option<ConversationMetaFile> {
    let path = root.join("conversations").join(format!("{conv_id}.meta"));
    if !is_regular_non_symlink_file(&path) {
        return None;
    }
    let raw = fs::read_to_string(&path).ok()?;
    let val: Value = serde_json::from_str(raw.strip_prefix('\u{FEFF}').unwrap_or(&raw)).ok()?;
    let cwd = val
        .get("cwd")
        .and_then(Value::as_str)
        .and_then(decode_file_uri_or_path);
    let is_t3_acp = val
        .get("additional_directories")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(Value::as_str).any(|s| {
                s.contains("/.t3/userdata/attachments")
                    || s.contains("\\.t3\\userdata\\attachments")
            })
        });
    Some(ConversationMetaFile { cwd, is_t3_acp })
}

#[derive(Default)]
struct TranscriptHeaderProbe {
    first_prompt_summary: Option<String>,
    parent_id_from_step0: Option<String>,
    has_t3_instructions: bool,
    has_importable_steps: bool,
}

fn probe_transcript_header(path: &Path) -> TranscriptHeaderProbe {
    let mut out = TranscriptHeaderProbe::default();
    let Ok(file) = File::open(path) else {
        return out;
    };
    let reader = BufReader::new(file);
    for (idx, line_res) in reader.lines().take(64).enumerate() {
        let Ok(raw_line) = line_res else {
            break;
        };
        let line = if idx == 0 {
            raw_line.strip_prefix('\u{FEFF}').unwrap_or(&raw_line)
        } else {
            &raw_line
        };
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let step_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        let step_index = val.get("step_index").and_then(Value::as_u64);
        let content = val.get("content").and_then(Value::as_str).unwrap_or("");
        let err_field = val.get("error").and_then(Value::as_str).unwrap_or("");
        let has_media = val
            .get("media")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if matches!(step_type, "PLANNER_RESPONSE" | "CHECKPOINT")
            || (step_type == "ERROR_MESSAGE"
                && (!err_field.trim().is_empty() || !content.trim().is_empty()))
        {
            out.has_importable_steps = true;
        }
        if step_type == "USER_INPUT" {
            if has_t3_instructions_envelope(content) {
                out.has_t3_instructions = true;
            }
            let cleaned = clean_user_input_text(content);
            if !cleaned.is_empty() || has_media {
                out.has_importable_steps = true;
                if out.first_prompt_summary.is_none() && !cleaned.is_empty() {
                    out.first_prompt_summary = Some(summarize_antigravity_prompt(&cleaned));
                }
            }
        }
        if step_type == "SYSTEM_MESSAGE"
            && (step_index == Some(0) || (step_index.is_none() && idx == 0))
            && let Some((sender, body)) = parse_system_message_envelope(content)
        {
            if looks_like_uuid(&sender) {
                out.parent_id_from_step0 = Some(sender);
            }
            let cleaned = clean_user_input_text(&body);
            if !cleaned.is_empty() {
                out.has_importable_steps = true;
                if out.first_prompt_summary.is_none() {
                    out.first_prompt_summary = Some(summarize_antigravity_prompt(&cleaned));
                }
            }
        }
        if out.has_importable_steps
            && out.first_prompt_summary.is_some()
            && (step_index != Some(0) || out.parent_id_from_step0.is_some())
            && idx >= 3
        {
            break;
        }
    }
    out
}

fn detect_parent_from_messages_dir(brain_root: &Path, brain_dir: &Path) -> Option<String> {
    let msgs_dir = brain_dir.join(".system_generated").join("messages");
    if !has_no_symlink_chain(brain_root, &msgs_dir) {
        return None;
    }
    let entries = fs::read_dir(&msgs_dir).ok()?;
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_regular_non_symlink_file(p))
        .collect();
    files.sort();
    for p in files.into_iter().take(4) {
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let is_parent_msg = val
            .get("renderDetails")
            .and_then(|rd| rd.get("messageTitle"))
            .and_then(Value::as_str)
            .is_some_and(|t| t == "Message from Parent Agent");
        if is_parent_msg
            && let Some(sender) = val.get("sender").and_then(Value::as_str)
            && looks_like_uuid(sender)
        {
            return Some(sender.to_string());
        }
    }
    None
}

fn first_decoded_workspace_uri(uris: &[String]) -> Option<PathBuf> {
    uris.iter().find_map(|u| decode_file_uri_or_path(u))
}

/// Discovers all top-level Antigravity sessions across all configured `<appDataDir>` roots.
pub fn discover_sessions(cfg: &AntigravitySourceConfig) -> Result<Vec<DiscoveredSession>> {
    let catalog = cfg.catalog()?;
    let mut out = Vec::new();

    for id in &catalog.top_level_ids {
        let Some(meta) = catalog.sessions.get(id) else {
            continue;
        };
        let Ok(native_id) = NativeSessionId::new(&meta.id) else {
            continue;
        };
        let subagent_count = count_descendant_subagents(&catalog, id, &mut HashSet::new());
        let project_slug = meta
            .cwd
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("antigravity")
            .to_string();

        out.push(DiscoveredSession {
            source: SourceKind::Antigravity,
            native_session_id: native_id,
            transcript_path: meta.primary_transcript.clone(),
            project_slug,
            cwd: meta.cwd.clone(),
            title: meta.title.clone(),
            entrypoint: meta.entrypoint.clone(),
            is_external_mirror: false,
            file_bytes: meta.file_bytes,
            modified_at: meta.modified_at,
            subagent_count,
            tool_result_count: meta.tool_result_count,
        });
    }

    out.sort_by(|a, b| {
        b.modified_at
            .cmp(&a.modified_at)
            .then_with(|| a.native_session_id.cmp(&b.native_session_id))
    });
    Ok(out)
}

fn count_descendant_subagents(
    catalog: &AntigravityCatalog,
    parent_id: &str,
    visited: &mut HashSet<String>,
) -> usize {
    if !visited.insert(parent_id.to_string()) {
        return 0;
    }
    let Some(children) = catalog.children_by_parent.get(parent_id) else {
        return 0;
    };
    let mut total = 0usize;
    for child in children {
        total += 1 + count_descendant_subagents(catalog, child, visited);
    }
    total
}

/// Loads a discovered Antigravity session by its native UUID, including recursive subagents,
/// contained media/spillover hydration, top-level `.md` artifacts, and user project settings.
pub fn load_session_by_id(
    cfg: &AntigravitySourceConfig,
    session_id: &NativeSessionId,
) -> Result<CanonicalSession> {
    let catalog = cfg.catalog()?;
    let Some(meta) = catalog.sessions.get(session_id.as_str()) else {
        bail!("Antigravity session `{}` not found", session_id.as_str());
    };
    let mut visited = HashSet::new();
    visited.insert(meta.id.clone());
    load_session_from_meta(cfg, &catalog, meta, 0, &mut visited)
}

/// Loads a standalone Antigravity `transcript_full.jsonl` or `transcript.jsonl` passed via `--file`.
pub fn load_session_from_path(
    cfg: &AntigravitySourceConfig,
    path: &Path,
) -> Result<CanonicalSession> {
    if !is_regular_non_symlink_file(path) {
        bail!(
            "Antigravity transcript {} is missing or is a symlink",
            path.display()
        );
    }
    let canon = canonicalize_clean(path).unwrap_or_else(|_| path.to_path_buf());

    // If `path` lives inside an Antigravity `<appDataDir>/brain/<uuid>/.system_generated/logs/`
    // layout, ALWAYS load through the root catalog and propagate any `conversation_summaries.db`
    // error (`H2` Blocker 3) rather than silently falling back to standalone mode!
    if let Some((ext_app_root, conv_id)) = infer_brain_layout_from_transcript_path(&canon) {
        let canon_ext_root = canonicalize_clean(&ext_app_root).unwrap_or(ext_app_root.clone());
        let in_configured_roots = cfg
            .app_data_roots
            .iter()
            .any(|r| canonicalize_clean(r).unwrap_or_else(|_| r.clone()) == canon_ext_root);
        let (target_cfg, catalog) = if in_configured_roots {
            (cfg.clone(), cfg.catalog()?)
        } else {
            let ext_cfg = AntigravitySourceConfig::from_base_dir(ext_app_root);
            let ext_cat = ext_cfg.catalog()?;
            (ext_cfg, ext_cat)
        };
        if let Some(meta) = catalog.sessions.get(&conv_id) {
            let mut visited = HashSet::new();
            visited.insert(meta.id.clone());
            return load_session_from_meta(&target_cfg, &catalog, meta, 0, &mut visited);
        }
    }

    // Pure standalone transcript file outside any `brain/<id>` hierarchy.
    let raw_id = probe_antigravity_file_session_key(&canon).unwrap_or_else(|| {
        canon
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("antigravity-file")
            .to_string()
    });
    let native_id = NativeSessionId::new(raw_id)?;
    let expected_uid = expected_owner_uid(&canon);
    let fallback_time = deterministic_file_mtime(&canon);

    let sibling_full = canon.parent().map(|p| p.join("transcript_full.jsonl"));
    let sibling_compact = canon.parent().map(|p| p.join("transcript.jsonl"));
    let (primary, compact) = if canon.file_name().and_then(|n| n.to_str())
        == Some("transcript.jsonl")
        && sibling_full
            .as_ref()
            .is_some_and(|p| is_regular_non_symlink_file(p))
    {
        (sibling_full.unwrap(), Some(canon.clone()))
    } else {
        (
            canon.clone(),
            sibling_compact.filter(|p| p != &canon && is_regular_non_symlink_file(p)),
        )
    };

    let parsed = parse_antigravity_transcript(
        &primary,
        compact.as_deref(),
        None,
        None,
        expected_uid,
        fallback_time,
    )?;

    let mut warnings = parsed.warnings;
    let project_root = match parsed.inferred_cwd {
        Some(cwd) => cwd,
        None => {
            warnings.push(
                "standalone Antigravity transcript has no workspace metadata; placing in `unknown-workspace`".to_string(),
            );
            cfg.gemini_dir.join("unknown-workspace")
        }
    };
    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown-workspace")
        .to_string();
    let title = parsed
        .turns
        .first()
        .map(|t| summarize_antigravity_prompt(&t.user_text))
        .unwrap_or_else(|| "Antigravity session".to_string());

    Ok(CanonicalSession {
        source: SourceKind::Antigravity,
        native_session_id: native_id,
        transcript_path: primary,
        project_root,
        project_title,
        worktree_path: None,
        git_branch: None,
        title,
        has_explicit_title: false,
        entrypoint: parsed.detected_entrypoint,
        is_external_mirror: false,
        runtime_mode: RuntimeMode::ApprovalRequired,
        interaction_mode: parsed.interaction_mode,
        model_selection: parsed.latest_model,
        created_at: parsed.created_at,
        updated_at: parsed.updated_at,
        archived_at: None,
        pull_requests: parsed.pull_requests,
        latest_context_usage: parsed.latest_context_usage,
        total_cost_usd: None,
        forked_from_session_id: None,
        turns: parsed.turns,
        sidecar_artifacts: Vec::new(),
        project_settings: None,
        warnings,
    })
}

fn load_session_from_meta(
    cfg: &AntigravitySourceConfig,
    catalog: &AntigravityCatalog,
    meta: &AntigravitySessionMeta,
    depth: usize,
    visited: &mut HashSet<String>,
) -> Result<CanonicalSession> {
    let expected_uid = expected_owner_uid(&meta.primary_transcript);
    let fallback_time = meta
        .modified_at
        .unwrap_or_else(|| deterministic_file_mtime(&meta.primary_transcript));

    let mut parsed = parse_antigravity_transcript(
        &meta.primary_transcript,
        meta.compact_transcript.as_deref(),
        Some(&meta.app_data_root),
        Some(&meta.brain_dir),
        expected_uid,
        fallback_time,
    )?;

    let mut warnings = std::mem::take(&mut parsed.warnings);
    let mut attached_children: HashSet<String> = HashSet::new();

    // Attach recursive child subagents referenced by `invoke_subagent` tool calls.
    for turn in &mut parsed.turns {
        for item in &mut turn.items {
            if let CanonicalItem::Subagent(sa) = item {
                if !can_claim_antigravity_child(catalog, &meta.id, &sa.native_agent_id, true) {
                    continue;
                }
                if let Some(child_meta) = catalog.sessions.get(&sa.native_agent_id) {
                    if depth >= MAX_SUBAGENT_DEPTH {
                        warnings.push(format!(
                            "subagent `{}` skipped because nesting depth exceeded {MAX_SUBAGENT_DEPTH}",
                            sa.native_agent_id
                        ));
                        continue;
                    }
                    if !visited.insert(child_meta.id.clone()) {
                        continue;
                    }
                    attached_children.insert(child_meta.id.clone());
                    match load_session_from_meta(cfg, catalog, child_meta, depth + 1, visited) {
                        Ok(mut cs) => {
                            if !cs.warnings.is_empty() {
                                warnings.append(&mut cs.warnings);
                            }
                            if sa.model.is_none() {
                                sa.model = Some(cs.model_selection.model.clone());
                            }
                            if let Some(final_reply) = last_assistant_text(&cs) {
                                sa.result = Some(final_reply);
                            }
                            sa.completed_at = sa.completed_at.max(cs.updated_at);
                            sa.child_session = Some(Box::new(cs));
                        }
                        Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => {}
                        Err(err) => {
                            warnings.push(format!(
                                "failed loading Antigravity subagent `{}`: {err:#}",
                                child_meta.id
                            ));
                        }
                    }
                }
            }
        }
    }

    // Attach any recorded children in `catalog.children_by_parent` whose `invoke_subagent` step
    // wasn't explicitly matched (e.g. truncated parent transcript), attaching to the last turn.
    if let Some(recorded_children) = catalog.children_by_parent.get(&meta.id) {
        let unattached: Vec<&String> = recorded_children
            .iter()
            .filter(|cid| !attached_children.contains(*cid))
            .collect();
        if !unattached.is_empty()
            && let Some(last_turn) = parsed.turns.last_mut()
        {
            for cid in unattached {
                let Some(child_meta) = catalog.sessions.get(cid) else {
                    continue;
                };
                if depth >= MAX_SUBAGENT_DEPTH {
                    warnings.push(format!(
                        "subagent `{cid}` skipped because nesting depth exceeded {MAX_SUBAGENT_DEPTH}"
                    ));
                    continue;
                }
                if !visited.insert(child_meta.id.clone()) {
                    continue;
                }
                match load_session_from_meta(cfg, catalog, child_meta, depth + 1, visited) {
                    Ok(mut cs) => {
                        if !cs.warnings.is_empty() {
                            warnings.append(&mut cs.warnings);
                        }
                        let prompt = cs
                            .turns
                            .first()
                            .map(|t| t.user_text.clone())
                            .unwrap_or_default();
                        let result = last_assistant_text(&cs);
                        let title = child_meta
                            .title
                            .clone()
                            .or_else(|| child_meta.agent_name.clone())
                            .unwrap_or_else(|| cs.title.clone());
                        let started = cs.created_at;
                        let completed = cs.updated_at;
                        let model = Some(cs.model_selection.model.clone());
                        let child_status = infer_child_session_status(&cs);
                        last_turn
                            .items
                            .push(CanonicalItem::Subagent(CanonicalSubagent {
                                native_agent_id: cid.clone(),
                                tool_use_id: None,
                                title,
                                agent_type: child_meta.agent_name.clone(),
                                model,
                                prompt,
                                result,
                                attachments: Vec::new(),
                                status: child_status,
                                started_at: started,
                                completed_at: completed,
                                child_session: Some(Box::new(cs)),
                            }));
                    }
                    Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => {}
                    Err(err) => {
                        warnings.push(format!(
                            "failed loading Antigravity subagent `{cid}`: {err:#}"
                        ));
                    }
                }
            }
        }
    }

    let (project_root, worktree_path) = match meta.cwd.clone().or(parsed.inferred_cwd) {
        Some(cwd) => resolve_antigravity_project_and_worktree(&cwd),
        None => {
            warnings.push(format!(
                "Antigravity session `{}` has no workspace URI; placing in `unknown-workspace`",
                meta.id
            ));
            (meta.app_data_root.join("unknown-workspace"), None)
        }
    };

    let project_title = project_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown-workspace")
        .to_string();

    let title = meta
        .title
        .clone()
        .or_else(|| {
            parsed
                .turns
                .first()
                .map(|t| summarize_antigravity_prompt(&t.user_text))
        })
        .unwrap_or_else(|| "Antigravity session".to_string());

    let sidecar_artifacts = if depth == 0 {
        collect_antigravity_sidecar_artifacts(&meta.app_data_root, &meta.brain_dir, expected_uid)
    } else {
        Vec::new()
    };

    // L5 Blocker 2: Require BOTH `project_root` AND `worktree_path` (when present) to be trusted
    // in user `trustedWorkspaces`, blocking bidirectional `.git` `gitdir:` trust borrowing!
    let mut trust_roots: Vec<&Path> = vec![project_root.as_path()];
    if let Some(ref wt) = worktree_path {
        trust_roots.push(wt.as_path());
    }
    let project_settings = if depth == 0 {
        collect_antigravity_project_settings(
            &cfg.gemini_dir,
            &meta.app_data_root,
            &trust_roots,
            &mut warnings,
        )
    } else {
        None
    };

    let runtime_mode = RuntimeMode::ApprovalRequired;
    let entrypoint =
        if meta.entrypoint.is_t3_originated() || parsed.detected_entrypoint.is_t3_originated() {
            EntrypointKind::T3Code
        } else {
            meta.entrypoint.clone()
        };

    let model_selection = if parsed.latest_model.model.is_empty() {
        normalize_antigravity_model_selection(None)
    } else {
        parsed.latest_model
    };

    Ok(CanonicalSession {
        source: SourceKind::Antigravity,
        native_session_id: NativeSessionId::new(&meta.id)?,
        transcript_path: meta.primary_transcript.clone(),
        project_root,
        project_title,
        worktree_path,
        git_branch: None,
        title,
        has_explicit_title: meta.has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode,
        interaction_mode: parsed.interaction_mode,
        model_selection,
        created_at: parsed.created_at,
        updated_at: parsed.updated_at,
        archived_at: meta.archived_at,
        pull_requests: parsed.pull_requests,
        latest_context_usage: parsed.latest_context_usage,
        total_cost_usd: None,
        forked_from_session_id: None,
        turns: parsed.turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn can_claim_antigravity_child(
    catalog: &AntigravityCatalog,
    parent_id: &str,
    child_id: &str,
    is_explicit_spawn: bool,
) -> bool {
    if child_id.is_empty() || child_id == parent_id {
        return false;
    }
    if let Some(recorded) = catalog.parent_by_child.get(child_id) {
        return recorded == parent_id;
    }
    if catalog.top_level_ids.contains(child_id) {
        return false;
    }
    is_explicit_spawn
}

fn last_assistant_text(session: &CanonicalSession) -> Option<String> {
    for turn in session.turns.iter().rev() {
        for item in turn.items.iter().rev() {
            if let CanonicalItem::AssistantMessage { text, .. } = item
                && !text.trim().is_empty()
            {
                return Some(text.clone());
            }
        }
    }
    None
}

fn infer_child_session_status(session: &CanonicalSession) -> ItemStatus {
    for turn in session.turns.iter().rev() {
        for item in turn.items.iter().rev() {
            match item {
                CanonicalItem::CommandExecution { status, .. }
                | CanonicalItem::FileChange { status, .. }
                | CanonicalItem::WebSearch { status, .. }
                | CanonicalItem::DynamicTool { status, .. } => return *status,
                CanonicalItem::Subagent(sa) => return sa.status,
                CanonicalItem::Error { .. } => return ItemStatus::Failed,
                CanonicalItem::AssistantMessage { .. } => return ItemStatus::Completed,
                _ => {}
            }
        }
    }
    ItemStatus::Completed
}

fn resolve_antigravity_project_and_worktree(cwd: &Path) -> (PathBuf, Option<PathBuf>) {
    let canon = canonicalize_clean(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    // If `cwd` is a git worktree (`.git` is a regular file pointing to `.../.git/worktrees/<name>`),
    // resolve the parent repository as `project_root` and keep `cwd` as `worktree_path`.
    let dot_git = canon.join(".git");
    if dot_git.is_file()
        && let Ok(raw) = fs::read_to_string(&dot_git)
        && let Some(gitdir_line) = raw.lines().find_map(|l| l.trim().strip_prefix("gitdir:"))
    {
        let gd = PathBuf::from(gitdir_line.trim());
        let resolved_gd = if gd.is_absolute() { gd } else { canon.join(gd) };
        if let Ok(canon_gd) = canonicalize_clean(&resolved_gd)
            && let Some(worktrees_dir) = canon_gd.parent()
            && worktrees_dir.file_name().and_then(|n| n.to_str()) == Some("worktrees")
            && let Some(common_git_dir) = worktrees_dir.parent()
            && let Some(repo_root) = common_git_dir.parent()
            && repo_root != canon
            && repo_root.is_dir()
        {
            return (repo_root.to_path_buf(), Some(canon));
        }
    }
    (canon, None)
}

fn infer_brain_layout_from_transcript_path(path: &Path) -> Option<(PathBuf, String)> {
    // Expected: `<appDataRoot>/brain/<conv-id>/.system_generated/logs/transcript[_full].jsonl`
    let logs_dir = path.parent()?;
    if logs_dir.file_name()?.to_str()? != "logs" {
        return None;
    }
    let sys_gen = logs_dir.parent()?;
    if sys_gen.file_name()?.to_str()? != ".system_generated" {
        return None;
    }
    let brain_conv = sys_gen.parent()?;
    let conv_id = brain_conv.file_name()?.to_str()?.to_string();
    let brain_dir = brain_conv.parent()?;
    if brain_dir.file_name()?.to_str()? != "brain" {
        return None;
    }
    let app_root = brain_dir.parent()?.to_path_buf();
    if !has_no_symlink_chain(&app_root, path) {
        return None;
    }
    if NativeSessionId::new(&conv_id).is_err() {
        return None;
    }
    Some((app_root, conv_id))
}

/// Fast content probe for `--file` auto-detection (distinguishes Antigravity `transcript[_full].jsonl`
/// from Claude Code and Codex JSONL transcripts).
pub fn looks_like_antigravity_transcript(path: &Path) -> bool {
    if !is_regular_non_symlink_file(path) {
        return false;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let reader = BufReader::new(file);
    for (idx, line_res) in reader.lines().take(5).enumerate() {
        let Ok(raw_line) = line_res else {
            break;
        };
        let line = if idx == 0 {
            raw_line.strip_prefix('\u{FEFF}').unwrap_or(&raw_line)
        } else {
            &raw_line
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            return false;
        };
        let Some(obj) = val.as_object() else {
            return false;
        };
        if obj.get("step_index").and_then(Value::as_u64).is_some()
            && let Some(st) = obj.get("type").and_then(Value::as_str)
            && matches!(
                st,
                "USER_INPUT"
                    | "PLANNER_RESPONSE"
                    | "GENERIC"
                    | "RUN_COMMAND"
                    | "VIEW_FILE"
                    | "CODE_ACTION"
                    | "CHECKPOINT"
                    | "ERROR_MESSAGE"
                    | "SYSTEM_MESSAGE"
            )
        {
            return true;
        }
        return false;
    }
    false
}

/// Returns the deterministic session key for a standalone `--file` Antigravity transcript so
/// passing both `transcript.jsonl` and `transcript_full.jsonl` for the same conversation
/// deduplicates cleanly to a single session import.
pub fn probe_antigravity_file_session_key(path: &Path) -> Option<String> {
    if !is_regular_non_symlink_file(path) {
        return None;
    }
    let canon = canonicalize_clean(path).ok()?;
    if let Some((_, conv_id)) = infer_brain_layout_from_transcript_path(&canon) {
        return Some(conv_id);
    }
    // Fallback for standalone files outside `brain/<uuid>/.system_generated/logs/`:
    // key by canonical file path unless filename itself is `<uuid>.jsonl`.
    if let Some(stem) = canon.file_stem().and_then(|s| s.to_str())
        && looks_like_uuid(stem)
    {
        return Some(stem.to_string());
    }
    // M8: Outside a `brain/` layout, normalize `transcript.jsonl` to sibling `transcript_full.jsonl`
    // when present so passing both files in the same directory deduplicates cleanly to 1 session!
    if canon.file_name().and_then(|n| n.to_str()) == Some("transcript.jsonl")
        && let Some(sibling_full) = canon.parent().map(|p| p.join("transcript_full.jsonl"))
        && is_regular_non_symlink_file(&sibling_full)
        && let Ok(canon_full) = canonicalize_clean(&sibling_full)
    {
        return Some(crate::id::sha256_short(&canon_full.to_string_lossy()));
    }
    Some(crate::id::sha256_short(&canon.to_string_lossy()))
}
