pub mod artifacts;
pub mod jsonl;
pub mod sqlite;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::claude::jsonl::{NoImportableTurnsError, resolve_project_and_worktree};
use crate::claude::path_guard::{
    canonicalize_clean, expected_owner_uid, has_no_symlink_chain, is_regular_non_symlink_dir,
    is_regular_non_symlink_file,
};
use crate::codex::artifacts::{
    collect_codex_project_settings, collect_codex_sidecar_artifacts, is_real_codex_model,
    make_codex_model_selection, map_codex_runtime_mode, read_user_default_codex_model,
};
use crate::codex::jsonl::{
    RolloutHeaderProbe, parse_codex_rollout_files, probe_codex_rollout_header,
    summarize_user_prompt,
};
use crate::codex::sqlite::{
    CodexStateIndex, PendingTurnItem, RawHistoryTurn, SubagentParentPolicy, SubagentSpawnRequest,
    classify_codex_entrypoint, finalize_raw_turns, is_external_mirror_prompt,
    load_codex_state_index, load_turns_from_thread_history, merge_prs,
};
use crate::model::{
    CanonicalItem, CanonicalSession, CanonicalSubagent, CanonicalTurn, DiscoveredSession,
    InteractionMode, ItemStatus, NativeSessionId, RuntimeMode, SourceKind,
};

const MAX_WALK_DEPTH: usize = 8;
const MAX_SUBAGENT_DEPTH: usize = 8;
const DEFAULT_CODEX_MODEL: &str = "gpt-5-codex";

#[derive(Debug, Default)]
struct CodexCatalog {
    state_idx: CodexStateIndex,
    on_disk: HashMap<String, OnDiskRolloutEntry>,
    user_default_model: Option<String>,
}

#[derive(Clone)]
pub struct CodexSourceConfig {
    pub codex_home: PathBuf,
    catalog_cache: Arc<Mutex<Option<Arc<CodexCatalog>>>>,
}

impl std::fmt::Debug for CodexSourceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexSourceConfig")
            .field("codex_home", &self.codex_home)
            .finish()
    }
}

impl CodexSourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_dir) = std::env::var("CODEX_HOME") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return Ok(Self::from_codex_home(PathBuf::from(trimmed)));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        Ok(Self::from_codex_home(home.join(".codex")))
    }

    pub fn from_codex_home(raw_codex_home: PathBuf) -> Self {
        let codex_home = canonicalize_clean(&raw_codex_home).unwrap_or(raw_codex_home);
        Self {
            codex_home,
            catalog_cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Clears the cached discovery catalog (useful in multi-step library callers that add new
    /// session files between runs on the same `CodexSourceConfig`).
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = None;
        }
    }

    fn catalog(&self) -> Result<Arc<CodexCatalog>> {
        if let Ok(guard) = self.catalog_cache.lock()
            && let Some(ref cached) = *guard
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(build_combined_catalog(self)?);
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(built)
    }

    pub fn sessions_dir(&self) -> PathBuf {
        self.codex_home.join("sessions")
    }

    pub fn archived_sessions_dir(&self) -> PathBuf {
        self.codex_home.join("archived_sessions")
    }

    pub fn attachments_dir(&self) -> PathBuf {
        self.codex_home.join("attachments")
    }

    pub fn rollout_summaries_dir(&self) -> PathBuf {
        self.codex_home.join("memories").join("rollout_summaries")
    }

    pub fn external_imports_path(&self) -> PathBuf {
        self.codex_home.join("external_agent_session_imports.json")
    }

    pub fn config_toml_path(&self) -> PathBuf {
        self.codex_home.join("config.toml")
    }

    /// Finds all regular non-symlink `<prefix>_<version>.sqlite` files in `codex_home`,
    /// sorted descending by numeric `<version>` (newest first).
    pub fn versioned_sqlite_paths(&self, prefix: &str) -> Vec<PathBuf> {
        if !is_regular_non_symlink_dir(&self.codex_home) {
            return Vec::new();
        }
        let Ok(rd) = fs::read_dir(&self.codex_home) else {
            return Vec::new();
        };
        let want_prefix = format!("{prefix}_");
        let mut candidates: Vec<(u32, PathBuf)> = Vec::new();
        for entry in rd.flatten() {
            let path = entry.path();
            if !is_regular_non_symlink_file(&path) {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(rest) = fname.strip_prefix(&want_prefix)
                && let Some(ver_str) = rest.strip_suffix(".sqlite")
                && let Ok(ver) = ver_str.parse::<u32>()
            {
                candidates.push((ver, path));
            }
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
        candidates.into_iter().map(|(_, p)| p).collect()
    }

    /// Opens a Codex SQLite database strictly read-only, never creating `-shm` or `-wal` files in
    /// `codex_home` (M5) and failing closed with `Err` if a non-empty WAL or locked DB cannot be
    /// queried (M6):
    /// - When `<path>-wal` is absent or `0` bytes (zero uncheckpointed WAL frames), opens with
    ///   `file:<path>?mode=ro&immutable=1` FIRST so SQLite never creates `-shm`/`-wal` sidecars.
    /// - When `<path>-wal` exists and is non-empty (`len() > 0`), opens with standard
    ///   `SQLITE_OPEN_READ_ONLY` so live uncheckpointed WAL frames are read accurately.
    pub fn open_sqlite_ro_checked(path: &Path) -> Result<Connection> {
        if !is_regular_non_symlink_file(path) {
            bail!(
                "Codex SQLite database {} is missing or is a symlink",
                path.display()
            );
        }
        let wal_path = PathBuf::from(format!("{}-wal", path.to_string_lossy()));
        let wal_has_frames = match fs::symlink_metadata(&wal_path) {
            Err(_) => false,
            Ok(m) => {
                if m.file_type().is_symlink() {
                    bail!(
                        "refusing symlinked WAL file {} next to Codex database",
                        wal_path.display()
                    );
                }
                m.len() > 0
            }
        };

        if !wal_has_frames {
            let encoded = encode_sqlite_file_uri_path(path)
                .with_context(|| format!("encoding SQLite URI for {}", path.display()))?;
            let uri = format!("file:{encoded}?mode=ro&immutable=1");
            let uri_flags = OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_URI
                | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let conn = Connection::open_with_flags(&uri, uri_flags)
                .with_context(|| format!("opening Codex database {}", path.display()))?;
            conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
                .with_context(|| format!("probing Codex database {}", path.display()))?;
            return Ok(conn);
        }

        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)
            .with_context(|| format!("opening live WAL Codex database {}", path.display()))?;
        let _ = conn.busy_timeout(Duration::from_secs(2));
        conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
            .with_context(|| {
                format!(
                    "reading live WAL Codex database {} (database may be exclusively locked or in a read-only directory with an uncheckpointed WAL)",
                    path.display()
                )
            })?;
        Ok(conn)
    }

    /// Best-effort read-only open for optional auxiliary DBs (`memories_*.sqlite`, `goals_*.sqlite`).
    pub fn open_sqlite_ro(path: &Path) -> Option<Connection> {
        Self::open_sqlite_ro_checked(path).ok()
    }
}

fn encode_sqlite_file_uri_path(path: &Path) -> Option<String> {
    let raw = path.to_str()?;
    let mut out = String::with_capacity(raw.len() + 8);
    if !raw.starts_with('/') {
        out.push('/');
    }
    for ch in raw.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '?' => out.push_str("%3f"),
            '#' => out.push_str("%23"),
            ' ' => out.push_str("%20"),
            '\\' => out.push('/'),
            other => out.push(other),
        }
    }
    Some(out)
}

/// Peeks at the first non-empty JSON record of `path` to auto-detect Codex rollout JSONL files
/// when `--file <path>` is passed without `--source codex`.
pub fn looks_like_codex_rollout(path: &Path) -> bool {
    if !is_regular_non_symlink_file(path) {
        return false;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::with_capacity(2048);
    for _ in 0..10 {
        buf.clear();
        let Ok(n) = reader.read_until(b'\n', &mut buf) else {
            break;
        };
        if n == 0 {
            break;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return matches!(
                v.get("type").and_then(Value::as_str),
                Some("session_meta" | "turn_context" | "response_item" | "event_msg")
            ) && v.get("payload").is_some();
        }
        break;
    }
    false
}

#[derive(Debug, Clone)]
struct OnDiskRolloutEntry {
    path: PathBuf,
    extra_segment_paths: Vec<PathBuf>,
    file_bytes: u64,
    modified_at: Option<DateTime<Utc>>,
    probe: RolloutHeaderProbe,
}

fn segment_sort_key(path: &Path) -> (String, u64, String, String) {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if let Some(rest) = stem.strip_prefix("rollout-")
        && rest.len() > 20
        && rest.as_bytes()[19] == b'-'
    {
        let ts_part = rest[..19].to_string();
        let seg_part = rest[20..]
            .split_once('_')
            .map(|(_, s)| s)
            .unwrap_or_default();
        let num_str = seg_part
            .strip_prefix("seg")
            .unwrap_or(seg_part)
            .trim_start_matches('-');
        let num = num_str.parse::<u64>().unwrap_or(u64::MAX);
        return (
            ts_part,
            num,
            seg_part.to_string(),
            path.to_string_lossy().to_string(),
        );
    }
    (
        String::new(),
        u64::MAX,
        stem.to_string(),
        path.to_string_lossy().to_string(),
    )
}

/// Fast header probe returning the canonical session ID for a genuine filename-matching Codex
/// rollout or segment file (used by CLI `--file` deduplication so passing multiple segments of the
/// same session processes the session once per run).
pub fn probe_rollout_session_key(path: &Path) -> Option<String> {
    if !is_regular_non_symlink_file(path) {
        return None;
    }
    let probe = probe_codex_rollout_header(path)?;
    if probe.filename_matches_session_id {
        probe.session_id
    } else {
        None
    }
}

/// Resolves one or more explicit `--file <path>` arguments outside `codex_home` (including
/// segments spread across different day subdirectories under an external `<backup>/{sessions,archived_sessions}/...`
/// tree or sibling files in the same folder) to the complete ordered segment group `[base_opt, sorted_segments...]`.
fn resolve_sibling_segment_group_for_explicit_files(
    explicit_paths: &[PathBuf],
    sid: &str,
    want_subagent: bool,
) -> Vec<PathBuf> {
    let mut candidate_paths: Vec<PathBuf> = Vec::new();
    for ep in explicit_paths {
        candidate_paths.push(ep.clone());
        let parent_dir = match ep.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(rd) = fs::read_dir(parent_dir) {
            let mut dir_paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            dir_paths.sort();
            candidate_paths.extend(dir_paths);
        }
        // If `ep` sits inside an external `<root>/sessions/...` or `<root>/archived_sessions/...`
        // hierarchy (e.g. a backup outside `codex_home` where segments span midnight day folders),
        // walk that enclosing root's `sessions/` and `archived_sessions/` too!
        if let Ok(ep_canon) = canonicalize_clean(ep) {
            for anc in ep_canon.ancestors().skip(1) {
                if matches!(
                    anc.file_name().and_then(|n| n.to_str()),
                    Some("sessions" | "archived_sessions")
                ) && let Some(ext_root) = anc.parent()
                    && is_regular_non_symlink_dir(ext_root)
                {
                    for sub in [
                        ext_root.join("sessions"),
                        ext_root.join("archived_sessions"),
                    ] {
                        if is_regular_non_symlink_dir(&sub) && has_no_symlink_chain(ext_root, &sub)
                        {
                            let mut sub_files = Vec::new();
                            walk_rollout_dir_bounded(ext_root, &sub, 0, &mut sub_files);
                            sub_files.sort();
                            candidate_paths.extend(sub_files);
                        }
                    }
                    break;
                }
            }
        }
    }

    let mut base_file: Option<PathBuf> = None;
    let mut seg_files: Vec<PathBuf> = Vec::new();
    let mut seen_names: HashSet<std::ffi::OsString> = HashSet::new();

    for p in candidate_paths {
        if !is_regular_non_symlink_file(&p)
            || p.extension().and_then(|e| e.to_str()) != Some("jsonl")
        {
            continue;
        }
        let Some(fname) = p.file_name().map(|n| n.to_os_string()) else {
            continue;
        };
        if let Some(probe) = probe_codex_rollout_header(&p)
            && probe.filename_matches_session_id
            && probe.is_subagent == want_subagent
            && probe.session_id.as_deref() == Some(sid)
            && seen_names.insert(fname)
        {
            if probe.has_segment_suffix {
                seg_files.push(p);
            } else if base_file.is_none() {
                base_file = Some(p);
            }
        }
    }

    seg_files.sort_by_key(|p| segment_sort_key(p));
    let mut ordered = Vec::with_capacity(1 + seg_files.len());
    if let Some(b) = base_file {
        ordered.push(b);
    }
    ordered.extend(seg_files);
    if ordered.is_empty() {
        explicit_paths.to_vec()
    } else {
        ordered
    }
}

fn collect_on_disk_rollouts(cfg: &CodexSourceConfig) -> HashMap<String, OnDiskRolloutEntry> {
    // Walk live `sessions/` BEFORE `archived_sessions/`, sorting each root deterministically so an
    // archived duplicate copy of an unsuffixed rollout NEVER masquerades as a continuation segment!
    let mut files = Vec::new();
    for root in [cfg.sessions_dir(), cfg.archived_sessions_dir()] {
        if is_regular_non_symlink_dir(&root) && has_no_symlink_chain(&cfg.codex_home, &root) {
            let mut root_files = Vec::new();
            walk_rollout_dir_bounded(&cfg.codex_home, &root, 0, &mut root_files);
            root_files.sort();
            files.extend(root_files);
        }
    }

    let mut out: HashMap<String, OnDiskRolloutEntry> = HashMap::new();
    for path in files {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() == 0 {
            continue;
        }
        let modified_at = meta.modified().ok().map(DateTime::<Utc>::from);
        let Some(probe) = probe_codex_rollout_header(&path) else {
            continue;
        };
        let Some(sid) = probe.session_id.clone() else {
            continue;
        };
        let candidate = OnDiskRolloutEntry {
            path: path.clone(),
            extra_segment_paths: Vec::new(),
            file_bytes: meta.len(),
            modified_at,
            probe,
        };
        // H2 defense-in-depth + strict multi-segment rollout rules:
        // 1. Never let a subagent or non-filename-matching rollout overwrite a parent.
        // 2. ONLY append files with an explicit `rollout-<ts>-<sid>_<segment>.jsonl` suffix into
        //    `extra_segment_paths`; duplicate unsuffixed copies (e.g., in `archived_sessions/`) are
        //    ignored rather than concatenated!
        match out.get_mut(&sid) {
            None => {
                out.insert(sid, candidate);
            }
            Some(existing) => {
                if existing.probe.filename_matches_session_id
                    && candidate.probe.filename_matches_session_id
                    && existing.probe.is_subagent == candidate.probe.is_subagent
                {
                    if candidate.probe.has_segment_suffix {
                        let dup_name = existing.path.file_name() == path.file_name()
                            || existing
                                .extra_segment_paths
                                .iter()
                                .any(|p| p.file_name() == path.file_name());
                        if !dup_name {
                            existing.extra_segment_paths.push(path);
                            existing.file_bytes =
                                existing.file_bytes.saturating_add(candidate.file_bytes);
                            existing.modified_at = existing.modified_at.max(candidate.modified_at);
                            existing.probe.has_conversation_record |=
                                candidate.probe.has_conversation_record;
                            if existing.probe.title_preview.is_none() {
                                existing.probe.title_preview = candidate.probe.title_preview;
                            }
                            if existing.probe.cwd.is_none() {
                                existing.probe.cwd = candidate.probe.cwd;
                            }
                        }
                    } else if existing.probe.has_segment_suffix {
                        // A suffixed segment was encountered before the unsuffixed base rollout:
                        // promote the unsuffixed base file to `existing.path` and move the old
                        // suffixed file into `extra_segment_paths`.
                        let prev_seg_path = std::mem::replace(&mut existing.path, path);
                        if !existing
                            .extra_segment_paths
                            .iter()
                            .any(|p| p.file_name() == prev_seg_path.file_name())
                        {
                            existing.extra_segment_paths.push(prev_seg_path);
                        }
                        existing.probe.has_segment_suffix = false;
                        existing.file_bytes =
                            existing.file_bytes.saturating_add(candidate.file_bytes);
                        existing.modified_at = existing.modified_at.max(candidate.modified_at);
                        existing.probe.has_conversation_record |=
                            candidate.probe.has_conversation_record;
                        if candidate.probe.title_preview.is_some() {
                            existing.probe.title_preview = candidate.probe.title_preview;
                        }
                        if candidate.probe.cwd.is_some() {
                            existing.probe.cwd = candidate.probe.cwd;
                        }
                    }
                    // Otherwise both `existing` and `candidate` are unsuffixed base files (e.g.,
                    // live `sessions/` + archived copy in `archived_sessions/`): keep `existing`!
                } else if !existing.probe.filename_matches_session_id
                    && candidate.probe.filename_matches_session_id
                    && !(candidate.probe.is_subagent && !existing.probe.is_subagent)
                {
                    out.insert(sid, candidate);
                }
            }
        }
    }
    for entry in out.values_mut() {
        if entry.probe.has_segment_suffix && !entry.extra_segment_paths.is_empty() {
            // No unsuffixed base file exists (only suffixed segments across `sessions/` and
            // `archived_sessions/`): sort ALL segments together so an archived earlier segment
            // always precedes a live later segment.
            let mut all_segs = Vec::with_capacity(1 + entry.extra_segment_paths.len());
            all_segs.push(entry.path.clone());
            all_segs.append(&mut entry.extra_segment_paths);
            all_segs.sort_by_key(|p| segment_sort_key(p));
            entry.path = all_segs.remove(0);
            entry.extra_segment_paths = all_segs;
        } else if entry.extra_segment_paths.len() > 1 {
            entry
                .extra_segment_paths
                .sort_by_key(|p| segment_sort_key(p));
        }
    }
    out
}

fn walk_rollout_dir_bounded(anchor: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_WALK_DEPTH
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
            walk_rollout_dir_bounded(anchor, &p, depth + 1, out);
        } else if is_regular_non_symlink_file(&p)
            && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
        {
            out.push(p);
        }
    }
}

fn build_combined_catalog(cfg: &CodexSourceConfig) -> Result<CodexCatalog> {
    let mut state_idx = load_codex_state_index(cfg)?;
    let on_disk = collect_on_disk_rollouts(cfg);

    for (sid, entry) in &on_disk {
        if entry.probe.is_external_mirror {
            state_idx.external_mirror_ids.insert(sid.clone());
        }
        if entry.probe.is_subagent {
            state_idx.all_child_ids.insert(sid.clone());
            state_idx.top_level_thread_ids.remove(sid);
            if let Some(ref parent_id) = entry.probe.subagent_parent_id {
                state_idx
                    .parent_by_child
                    .entry(sid.clone())
                    .or_insert_with(|| parent_id.clone());
                let list = state_idx
                    .children_by_parent
                    .entry(parent_id.clone())
                    .or_default();
                if !list.contains(sid) {
                    list.push(sid.clone());
                }
            }
        } else if !state_idx.all_child_ids.contains(sid) {
            state_idx.top_level_thread_ids.insert(sid.clone());
        }
    }

    let user_default_model = read_user_default_codex_model(cfg);

    Ok(CodexCatalog {
        state_idx,
        on_disk,
        user_default_model,
    })
}

fn resolve_contained_rollout_path(
    cfg: &CodexSourceConfig,
    session_id: &str,
    state_idx: &CodexStateIndex,
    on_disk: &HashMap<String, OnDiskRolloutEntry>,
) -> Option<PathBuf> {
    if let Some(e) = on_disk.get(session_id) {
        return Some(e.path.clone());
    }
    if let Some(meta) = state_idx.threads.get(session_id)
        && let Some(ref rp) = meta.rollout_path
        && is_regular_non_symlink_file(rp)
    {
        for root in [cfg.sessions_dir(), cfg.archived_sessions_dir()] {
            if rp.starts_with(&root) && has_no_symlink_chain(&cfg.codex_home, rp) {
                return Some(rp.clone());
            }
        }
    }
    None
}

/// Fast discovery of all top-level Codex sessions across both `state_*.sqlite` /
/// `thread_history_*.sqlite` AND `~/.codex/{sessions,archived_sessions}/**/*.jsonl`.
pub fn discover_sessions(cfg: &CodexSourceConfig) -> Result<Vec<DiscoveredSession>> {
    let catalog = cfg.catalog()?;
    let state_idx = &catalog.state_idx;
    let on_disk = &catalog.on_disk;

    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    for id in state_idx.threads.keys() {
        all_ids.insert(id.clone());
    }
    for (id, (cnt, _)) in &state_idx.history_turn_counts {
        if *cnt > 0 {
            all_ids.insert(id.clone());
        }
    }
    for id in on_disk.keys() {
        all_ids.insert(id.clone());
    }

    let mut discovered = Vec::new();
    for id in all_ids {
        if state_idx.all_child_ids.contains(&id) {
            continue;
        }
        let meta = state_idx.threads.get(&id);
        if meta.is_some_and(|m| m.is_subagent) {
            continue;
        }
        let disk_entry = on_disk.get(&id);
        if disk_entry.is_some_and(|d| d.probe.is_subagent) {
            continue;
        }

        let has_history_turns = state_idx
            .history_turn_counts
            .get(&id)
            .is_some_and(|(cnt, _)| *cnt > 0);
        let has_disk_conv = disk_entry.is_some_and(|d| d.probe.has_conversation_record);
        if !has_history_turns && !has_disk_conv {
            continue;
        }

        let Ok(native_session_id) = NativeSessionId::new(id.clone()) else {
            continue;
        };

        let cwd = meta
            .map(|m| m.cwd.clone())
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| disk_entry.and_then(|d| d.probe.cwd.clone()));
        let project_slug = cwd
            .as_ref()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
            .unwrap_or_else(|| "codex-workspace".to_string());

        let title = meta
            .and_then(|m| m.explicit_name.clone())
            .or_else(|| meta.and_then(|m| summarize_user_prompt(&m.auto_title)))
            .or_else(|| disk_entry.and_then(|d| d.probe.title_preview.clone()))
            .or_else(|| meta.and_then(|m| summarize_user_prompt(&m.first_user_message)));

        let originator = meta
            .and_then(|m| m.originator.as_deref())
            .or_else(|| disk_entry.and_then(|d| d.probe.originator.as_deref()));
        let source_str = meta
            .map(|m| m.source.as_str())
            .or_else(|| disk_entry.map(|d| d.probe.source.as_str()))
            .unwrap_or("");
        let first_prompt = meta
            .map(|m| m.first_user_message.as_str())
            .or(title.as_deref())
            .unwrap_or("");
        let entrypoint = classify_codex_entrypoint(originator, source_str, first_prompt);
        let is_external_mirror =
            state_idx.external_mirror_ids.contains(&id) || is_external_mirror_prompt(first_prompt);

        let transcript_path = disk_entry
            .map(|d| d.path.clone())
            .or_else(|| resolve_contained_rollout_path(cfg, &id, state_idx, on_disk))
            .unwrap_or_else(|| {
                cfg.codex_home
                    .join("sqlite-threads")
                    .join(format!("{id}.codex-db"))
            });
        let file_bytes = disk_entry.map(|d| d.file_bytes).unwrap_or(0);
        let modified_at = meta
            .map(|m| m.updated_at)
            .filter(|dt| *dt > DateTime::<Utc>::UNIX_EPOCH)
            .or_else(|| disk_entry.and_then(|d| d.modified_at));
        let subagent_count = state_idx.children_by_parent.get(&id).map_or(0, Vec::len);

        discovered.push(DiscoveredSession {
            source: SourceKind::Codex,
            native_session_id,
            transcript_path,
            project_slug,
            cwd,
            title,
            entrypoint,
            is_external_mirror,
            file_bytes,
            modified_at,
            subagent_count,
            tool_result_count: 0,
        });
    }

    discovered.sort_by(|a, b| {
        b.modified_at
            .cmp(&a.modified_at)
            .then_with(|| a.native_session_id.cmp(&b.native_session_id))
    });
    Ok(discovered)
}

/// Loads a Codex session by `NativeSessionId` (reusing the cached `CodexCatalog` built once per
/// config so both `state_*.sqlite` and all on-disk child `.jsonl` rollouts are available in O(1) — H3 & M9).
pub fn load_session_by_id(
    cfg: &CodexSourceConfig,
    session_id: &NativeSessionId,
    rollout_hint: Option<&Path>,
) -> Result<CanonicalSession> {
    let catalog = cfg.catalog()?;
    let mut visited = HashSet::new();
    let hint_slice: Vec<PathBuf> = rollout_hint
        .map(|p| vec![p.to_path_buf()])
        .unwrap_or_default();
    load_codex_session_internal(
        cfg,
        session_id,
        &hint_slice,
        false,
        &catalog,
        &mut visited,
        0,
        false,
    )
}

/// Loads a Codex session directly from an explicit `--file <rollout.jsonl>` path.
pub fn load_session_from_path(
    cfg: &CodexSourceConfig,
    rollout_path: &Path,
) -> Result<CanonicalSession> {
    load_session_from_paths(cfg, std::slice::from_ref(&rollout_path.to_path_buf()))
}

/// Loads a Codex session from one or more explicit `--file` paths belonging to the same session.
pub fn load_session_from_paths(
    cfg: &CodexSourceConfig,
    rollout_paths: &[PathBuf],
) -> Result<CanonicalSession> {
    anyhow::ensure!(!rollout_paths.is_empty(), "no rollout paths provided");
    for rp in rollout_paths {
        if !is_regular_non_symlink_file(rp) {
            bail!("rollout path {} is missing or is a symlink", rp.display());
        }
    }
    let primary = &rollout_paths[0];
    let probe = probe_codex_rollout_header(primary)
        .with_context(|| format!("probing Codex rollout {}", primary.display()))?;
    let raw_id = probe
        .session_id
        .or_else(|| {
            primary
                .file_stem()
                .and_then(|s| s.to_str())
                .map(ToOwned::to_owned)
        })
        .context("rollout path has no valid session identifier")?;
    let native_id = NativeSessionId::new(raw_id)?;
    let catalog = cfg.catalog()?;
    let mut visited = HashSet::new();
    load_codex_session_internal(
        cfg,
        &native_id,
        rollout_paths,
        true,
        &catalog,
        &mut visited,
        0,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_codex_session_internal(
    cfg: &CodexSourceConfig,
    session_id: &NativeSessionId,
    explicit_rollouts: &[PathBuf],
    is_explicit_file_arg: bool,
    catalog: &CodexCatalog,
    visited: &mut HashSet<String>,
    depth: usize,
    is_subagent: bool,
) -> Result<CanonicalSession> {
    let sid_str = session_id.as_str();
    visited.insert(sid_str.to_string());

    let state_idx = &catalog.state_idx;
    let on_disk = &catalog.on_disk;
    let meta = state_idx.threads.get(sid_str);
    let rollout_path = match explicit_rollouts.first() {
        Some(p) if is_regular_non_symlink_file(p) => Some(p.clone()),
        _ => resolve_contained_rollout_path(cfg, sid_str, state_idx, on_disk),
    };

    let known_children: Vec<String> = state_idx
        .children_by_parent
        .get(sid_str)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|cid| {
            state_idx
                .parent_by_child
                .get(cid)
                .is_none_or(|owner| owner == sid_str)
        })
        .collect();

    let policy = SubagentParentPolicy {
        current_parent_id: sid_str,
        known_children_for_parent: &known_children,
        parent_by_child: &state_idx.parent_by_child,
        top_level_thread_ids: &state_idx.top_level_thread_ids,
    };

    let mut claimed_children_roll: HashSet<String> = HashSet::new();
    let parsed_rollout = match rollout_path.as_deref() {
        Some(rp) => {
            let rp_probe = probe_codex_rollout_header(rp);
            let rp_canon = canonicalize_clean(rp).ok();
            let in_codex_home = rp_canon
                .as_ref()
                .is_some_and(|rc| rc.starts_with(&cfg.codex_home))
                || rp.starts_with(&cfg.codex_home);

            let ordered_paths = if in_codex_home
                && let Some(entry) = on_disk.get(sid_str)
                && rp_probe.as_ref().is_some_and(|p| {
                    p.filename_matches_session_id && p.is_subagent == entry.probe.is_subagent
                }) {
                // Resolve ANY member of a cataloged segment group inside `codex_home` (base,
                // continuation `_<seg>`, or `archived_sessions/` copy) to the whole ordered group!
                let mut group = Vec::with_capacity(1 + entry.extra_segment_paths.len());
                group.push(entry.path.clone());
                group.extend(entry.extra_segment_paths.iter().cloned());
                group
            } else if is_explicit_file_arg
                && let Some(ref p) = rp_probe
                && p.filename_matches_session_id
            {
                let seed_paths = if explicit_rollouts.is_empty() {
                    vec![rp.to_path_buf()]
                } else {
                    explicit_rollouts.to_vec()
                };
                resolve_sibling_segment_group_for_explicit_files(
                    &seed_paths,
                    sid_str,
                    p.is_subagent,
                )
            } else {
                vec![rp.to_path_buf()]
            };

            Some(parse_codex_rollout_files(
                cfg,
                &ordered_paths,
                &policy,
                &mut claimed_children_roll,
            )?)
        }
        None => None,
    };

    let expected_uid = rollout_path
        .as_deref()
        .and_then(expected_owner_uid)
        .or_else(|| {
            cfg.versioned_sqlite_paths("state")
                .first()
                .and_then(|p| expected_owner_uid(p))
        });

    let fallback_ts = meta
        .map(|m| m.created_at)
        .filter(|dt| *dt > DateTime::<Utc>::UNIX_EPOCH)
        .or_else(|| parsed_rollout.as_ref().map(|r| r.created_at))
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH);

    let mut referenced_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut pull_requests = Vec::new();
    let mut claimed_children_hist: HashSet<String> = HashSet::new();

    let loaded_history = load_turns_from_thread_history(
        cfg,
        sid_str,
        fallback_ts,
        &policy,
        &mut claimed_children_hist,
        &mut referenced_paths,
        &mut pull_requests,
        expected_uid,
    )?;
    let history_inferred_cwd = loaded_history.as_ref().and_then(|h| h.inferred_cwd.clone());
    let history_inferred_model = loaded_history
        .as_ref()
        .and_then(|h| h.inferred_model.clone());
    let history_warnings = loaded_history
        .as_ref()
        .map(|h| h.warnings.clone())
        .unwrap_or_default();

    let merge_cwd = meta
        .map(|m| m.cwd.as_path())
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| parsed_rollout.as_ref().and_then(|r| r.cwd.as_deref()))
        .or(history_inferred_cwd.as_deref());

    let (raw_turns, mut claimed_children) = match (loaded_history, parsed_rollout.as_ref()) {
        (Some(hist), Some(roll)) => {
            for p in &roll.referenced_paths {
                referenced_paths.insert(p.clone());
            }
            merge_prs(&mut pull_requests, roll.pull_requests.clone());
            let merged = merge_hybrid_turns(
                hist.turns,
                &roll.raw_turns,
                &roll.rolled_back_turn_ids,
                &roll.rolled_back_prompts,
                merge_cwd,
                &mut claimed_children_hist,
            );
            (merged, claimed_children_hist)
        }
        (Some(hist), None) => (hist.turns, claimed_children_hist),
        (None, Some(roll)) => {
            for p in &roll.referenced_paths {
                referenced_paths.insert(p.clone());
            }
            merge_prs(&mut pull_requests, roll.pull_requests.clone());
            (roll.raw_turns.clone(), claimed_children_roll)
        }
        (None, None) => {
            return Err(anyhow::Error::new(NoImportableTurnsError(
                rollout_path.unwrap_or_else(|| cfg.codex_home.join(sid_str)),
            )));
        }
    };

    if raw_turns.is_empty() {
        return Err(anyhow::Error::new(NoImportableTurnsError(
            rollout_path.unwrap_or_else(|| cfg.codex_home.join(sid_str)),
        )));
    }

    let mut warnings = parsed_rollout
        .as_ref()
        .map(|r| r.warnings.clone())
        .unwrap_or_default();
    warnings.extend(history_warnings);

    let explicit_model = parsed_rollout
        .as_ref()
        .and_then(|r| r.model.as_deref())
        .or_else(|| meta.and_then(|m| m.model.as_deref()))
        .or(history_inferred_model.as_deref())
        .or(catalog.user_default_model.as_deref())
        .filter(|m| is_real_codex_model(m));
    let model_name = match explicit_model {
        Some(m) => m,
        None => {
            if !is_subagent {
                warnings.push(format!(
                    "no model recorded for Codex session `{sid_str}`; defaulted to `{DEFAULT_CODEX_MODEL}`"
                ));
            }
            DEFAULT_CODEX_MODEL
        }
    };
    let effort = parsed_rollout
        .as_ref()
        .and_then(|r| r.reasoning_effort.as_deref())
        .or_else(|| meta.and_then(|m| m.reasoning_effort.as_deref()));
    let service_tier = parsed_rollout
        .as_ref()
        .and_then(|r| r.service_tier.as_deref());
    let default_selection = make_codex_model_selection(model_name, effort, service_tier);

    let empty_models = HashMap::new();
    let empty_usages = HashMap::new();
    let turn_models = parsed_rollout
        .as_ref()
        .map(|r| &r.turn_models)
        .unwrap_or(&empty_models);
    let turn_usages = parsed_rollout
        .as_ref()
        .map(|r| &r.turn_usages)
        .unwrap_or(&empty_usages);

    let unclaimed_children: Vec<String> = known_children
        .iter()
        .filter(|cid| !claimed_children.contains(*cid) && !visited.contains(*cid))
        .cloned()
        .collect();
    for uc in &unclaimed_children {
        claimed_children.insert(uc.clone());
    }

    let mut turns: Vec<CanonicalTurn> = finalize_raw_turns(
        raw_turns,
        &default_selection,
        turn_models,
        turn_usages,
        unclaimed_children,
        |req| build_codex_subagent(cfg, sid_str, req, catalog, visited, depth, &mut warnings),
    );

    let resolved_cwd = meta
        .map(|m| m.cwd.clone())
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| parsed_rollout.as_ref().and_then(|r| r.cwd.clone()))
        .or(history_inferred_cwd);
    let raw_cwd = match resolved_cwd {
        Some(c) => c,
        None => {
            let fallback_dir = cfg.codex_home.join("unknown-workspace");
            if !is_subagent {
                warnings.push(format!(
                    "no workspace cwd recorded for history-only Codex session `{sid_str}`; grouped under {}",
                    fallback_dir.display()
                ));
            }
            fallback_dir
        }
    };
    let (project_root, worktree_path) = resolve_project_and_worktree(&raw_cwd);
    let project_title = project_root
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "codex-project".to_string());

    let git_branch = meta
        .and_then(|m| m.git_branch.clone())
        .or_else(|| parsed_rollout.as_ref().and_then(|r| r.git_branch.clone()));

    let explicit_name = meta.and_then(|m| m.explicit_name.clone());
    let has_explicit_title = explicit_name.is_some();
    let first_turn_prompt = turns
        .iter()
        .find(|t| !t.user_text.trim().is_empty())
        .map(|t| t.user_text.as_str())
        .unwrap_or("");
    let title = explicit_name
        .or_else(|| meta.and_then(|m| summarize_user_prompt(&m.auto_title)))
        .or_else(|| summarize_user_prompt(first_turn_prompt))
        .or_else(|| meta.and_then(|m| summarize_user_prompt(&m.first_user_message)))
        .unwrap_or_else(|| format!("Codex session {}", &sid_str[..sid_str.len().min(8)]));

    let originator = meta.and_then(|m| m.originator.as_deref()).or_else(|| {
        parsed_rollout
            .as_ref()
            .and_then(|r| r.originator.as_deref())
    });
    let source_str = meta
        .map(|m| m.source.as_str())
        .or_else(|| parsed_rollout.as_ref().map(|r| r.source.as_str()))
        .unwrap_or("");
    let entrypoint = classify_codex_entrypoint(originator, source_str, first_turn_prompt);
    let is_external_mirror = state_idx.external_mirror_ids.contains(sid_str)
        || parsed_rollout
            .as_ref()
            .is_some_and(|r| r.is_external_mirror)
        || is_external_mirror_prompt(first_turn_prompt)
        || turns
            .iter()
            .any(|t| t.native_turn_key.starts_with("external-import-turn-"));

    let approval_raw = parsed_rollout
        .as_ref()
        .and_then(|r| r.approval_policy.as_deref())
        .or_else(|| meta.map(|m| m.approval_mode.as_str()));
    let sandbox_raw = parsed_rollout
        .as_ref()
        .and_then(|r| r.sandbox_policy.as_deref())
        .or_else(|| meta.map(|m| m.sandbox_policy.as_str()));
    let runtime_mode = map_codex_runtime_mode(approval_raw, sandbox_raw, true)
        .unwrap_or(RuntimeMode::ApprovalRequired);
    let interaction_mode = parsed_rollout
        .as_ref()
        .map(|r| r.interaction_mode)
        .unwrap_or(InteractionMode::Default);

    let first_turn_start = turns.first().map(|t| t.started_at).unwrap_or(fallback_ts);
    let mut last_turn_end = turns
        .last()
        .map(|t| t.completed_at)
        .unwrap_or(first_turn_start);
    if let Some(ref roll) = parsed_rollout {
        last_turn_end = last_turn_end.max(roll.updated_at);
        if roll.last_agent_message.is_some()
            && let Some(lt) = turns.last_mut()
            && !lt
                .items
                .iter()
                .any(|i| matches!(i, crate::model::CanonicalItem::AssistantMessage { .. }))
            && let Some(ref final_msg) = roll.last_agent_message
        {
            lt.items
                .push(crate::model::CanonicalItem::AssistantMessage {
                    native_key: format!("task-complete:{}", lt.native_turn_key),
                    text: final_msg.clone(),
                    attachments: Vec::new(),
                    started_at: lt.completed_at,
                    completed_at: lt.completed_at,
                });
        }
    }
    let created_at = meta
        .map(|m| m.created_at)
        .filter(|dt| *dt > DateTime::<Utc>::UNIX_EPOCH)
        .map_or(first_turn_start, |dt| dt.min(first_turn_start));
    let updated_at = meta
        .map(|m| m.updated_at)
        .filter(|dt| *dt > DateTime::<Utc>::UNIX_EPOCH)
        .map_or(last_turn_end, |dt| dt.max(last_turn_end))
        .max(created_at);

    let latest_context_usage = parsed_rollout
        .as_ref()
        .and_then(|r| r.latest_context_usage.clone())
        .or_else(|| {
            turns
                .iter()
                .rev()
                .find_map(|t| t.last_context_usage.clone())
        });

    let final_model_selection = turns
        .last()
        .map(|t| t.model_selection.clone())
        .unwrap_or(default_selection);

    let (sidecar_artifacts, project_settings) = if is_subagent {
        (Vec::new(), None)
    } else {
        let (arts, goal_notice) =
            collect_codex_sidecar_artifacts(cfg, sid_str, &referenced_paths, expected_uid);
        if let Some(gn) = goal_notice
            && let Some(first_turn) = turns.first_mut()
        {
            let ts = first_turn.started_at;
            first_turn.items.insert(
                0,
                crate::model::CanonicalItem::SystemNotice {
                    native_key: format!("codex-goal:{sid_str}"),
                    title: "Codex thread goal".to_string(),
                    message: gn,
                    started_at: ts,
                    completed_at: ts,
                },
            );
        }
        let settings = collect_codex_project_settings(cfg, &project_root, &raw_cwd);
        (arts, settings)
    };

    let transcript_path = rollout_path.unwrap_or_else(|| {
        cfg.codex_home
            .join("sqlite-threads")
            .join(format!("{sid_str}.codex-db"))
    });

    Ok(CanonicalSession {
        source: SourceKind::Codex,
        native_session_id: session_id.clone(),
        transcript_path,
        project_root,
        project_title,
        worktree_path,
        git_branch,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror,
        runtime_mode,
        interaction_mode,
        model_selection: final_model_selection,
        created_at,
        updated_at,
        pull_requests,
        latest_context_usage,
        total_cost_usd: None,
        forked_from_session_id: None,
        turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

/// H4: Reconciles `thread_history_*.sqlite` turns with `.jsonl` rollout turns when both exist:
/// 1. Drops turns rolled back via `event_msg.thread_rolled_back` (`rolled_back_turn_ids`).
/// 2. Matches shared turns by exact `turn_id` OR (when `.jsonl` used synthetic `codex-turn-*` IDs
///    before SQLite history appeared) by normalized user prompt text so turns never double 2->4.
/// 3. Appends any trailing `.jsonl` items missing from a shared `thread_history` turn (by both ID
///    key and semantic signature).
/// 4. Orders merged turns chronologically by `(started_at, rollout_ordinal, seq)` so partial SQLite
///    history holding only later turns never produces `q3, q1, q2`.
fn merge_hybrid_turns(
    history_turns: Vec<RawHistoryTurn>,
    rollout_turns: &[RawHistoryTurn],
    rolled_back_turn_ids: &HashSet<String>,
    rolled_back_prompts: &[(DateTime<Utc>, String)],
    workspace_cwd: Option<&Path>,
    claimed_children_hist: &mut HashSet<String>,
) -> Vec<RawHistoryTurn> {
    let mut remaining_rb_prompts: Vec<(DateTime<Utc>, String)> = rolled_back_prompts
        .iter()
        .map(|(ts, p)| (*ts, normalize_prompt_for_match(p)))
        .collect();
    let mut kept_history: Vec<RawHistoryTurn> = history_turns
        .into_iter()
        .filter(|ht| {
            if rolled_back_turn_ids.contains(&ht.turn_id) {
                return false;
            }
            let h_norm = normalize_prompt_for_match(&ht.user_text);
            if !h_norm.is_empty()
                && let Some(pos) = remaining_rb_prompts.iter().position(|(rb_ts, rb_p)| {
                    rb_p == &h_norm && (ht.started_at - *rb_ts).num_seconds().abs() <= 15
                })
            {
                remaining_rb_prompts.remove(pos);
                return false;
            }
            true
        })
        .collect();

    let mut matched_hist_indices: HashSet<usize> = HashSet::new();
    let mut unmatched_rollout: Vec<RawHistoryTurn> = Vec::new();

    for rt in rollout_turns {
        if rolled_back_turn_ids.contains(&rt.turn_id) {
            continue;
        }
        let exact_idx = kept_history
            .iter()
            .enumerate()
            .find(|(idx, ht)| !matched_hist_indices.contains(idx) && ht.turn_id == rt.turn_id)
            .map(|(idx, _)| idx);

        let matched_idx = exact_idx.or_else(|| {
            if !rt.turn_id.starts_with("codex-turn-") || rt.user_text.trim().is_empty() {
                return None;
            }
            let norm = normalize_prompt_for_match(&rt.user_text);
            // Match closest timestamp within 60 seconds so repeated prompts ("continue") in partial
            // history never attach an early reply to a much later turn!
            kept_history
                .iter()
                .enumerate()
                .filter(|(idx, ht)| {
                    !matched_hist_indices.contains(idx)
                        && normalize_prompt_for_match(&ht.user_text) == norm
                        && (ht.started_at - rt.started_at).num_seconds().abs() <= 60
                })
                .min_by_key(|(_, ht)| (ht.started_at - rt.started_at).num_milliseconds().abs())
                .map(|(idx, _)| idx)
        });

        if let Some(h_idx) = matched_idx {
            matched_hist_indices.insert(h_idx);
            let ht = &mut kept_history[h_idx];
            if ht.user_text.trim().is_empty() && !rt.user_text.trim().is_empty() {
                ht.user_text = rt.user_text.clone();
                ht.user_message_id_key = rt.user_message_id_key.clone();
            }
            if ht.user_attachments.is_empty() && !rt.user_attachments.is_empty() {
                ht.user_attachments = rt.user_attachments.clone();
            }
            if rt.completed_at > ht.completed_at {
                ht.completed_at = rt.completed_at;
            }

            // Multiset signature matching: one command/file-edit/tool in history consumes at most
            // one identical item from JSONL (even under different IDs like `call-1` vs `item-2`),
            // while still preserving a genuine second trailing run of the same command in JSONL!
            let mut seen_keys: HashSet<String> = HashSet::new();
            let mut remaining_sig_counts: HashMap<String, usize> = HashMap::new();
            for pi in &ht.pending_items {
                let (k, sig) = pi.dedup_signature(workspace_cwd);
                seen_keys.insert(k);
                *remaining_sig_counts.entry(sig).or_insert(0) += 1;
            }
            for pi in &rt.pending_items {
                let (k, sig) = pi.dedup_signature(workspace_cwd);
                if let Some(cnt) = remaining_sig_counts.get_mut(&sig)
                    && *cnt > 0
                {
                    *cnt -= 1;
                    continue;
                }
                if seen_keys.contains(&k) {
                    // If a turn error in JSONL has a distinct message from the history error at
                    // `{tid}:turn-error` (e.g. JSONL had Error A then B while history kept only B),
                    // re-key Error A deterministically so it isn't dropped!
                    if let PendingTurnItem::Ready(CanonicalItem::Error {
                        native_key,
                        title,
                        message,
                        code,
                        class,
                        retryable,
                        started_at,
                        completed_at,
                    }) = pi
                    {
                        let mut suffix = 1usize;
                        let new_nk = loop {
                            let cand = format!("{native_key}:rollout-{suffix}");
                            if !seen_keys.contains(&format!("err:{cand}")) {
                                break cand;
                            }
                            suffix += 1;
                        };
                        seen_keys.insert(format!("err:{new_nk}"));
                        ht.pending_items
                            .push(PendingTurnItem::Ready(CanonicalItem::Error {
                                native_key: new_nk,
                                title: title.clone(),
                                message: message.clone(),
                                code: code.clone(),
                                class: class.clone(),
                                retryable: *retryable,
                                started_at: *started_at,
                                completed_at: *completed_at,
                            }));
                    }
                    continue;
                }
                match pi {
                    PendingTurnItem::Ready(ci) => {
                        seen_keys.insert(k);
                        ht.pending_items.push(PendingTurnItem::Ready(ci.clone()));
                    }
                    PendingTurnItem::SubagentSpawn(req) => {
                        if claimed_children_hist.insert(req.child_id.clone()) {
                            seen_keys.insert(k);
                            ht.pending_items
                                .push(PendingTurnItem::SubagentSpawn(req.clone()));
                        }
                    }
                }
            }
        } else {
            unmatched_rollout.push(clone_turn_filtering_children(rt, claimed_children_hist));
        }
    }

    if unmatched_rollout.is_empty() {
        return kept_history;
    }

    let mut tagged: Vec<(usize, usize, RawHistoryTurn)> =
        Vec::with_capacity(kept_history.len() + unmatched_rollout.len());
    for (i, rt) in unmatched_rollout.into_iter().enumerate() {
        tagged.push((0, i, rt));
    }
    for (i, ht) in kept_history.into_iter().enumerate() {
        tagged.push((1, i, ht));
    }
    tagged.sort_by(|a, b| {
        a.2.started_at
            .cmp(&b.2.started_at)
            .then_with(|| a.2.rollout_ordinal.cmp(&b.2.rollout_ordinal))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    tagged.into_iter().map(|(_, _, t)| t).collect()
}

fn normalize_prompt_for_match(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clone_turn_filtering_children(
    rt: &RawHistoryTurn,
    claimed_children: &mut HashSet<String>,
) -> RawHistoryTurn {
    let pending_items = rt
        .pending_items
        .iter()
        .filter_map(|pi| match pi {
            PendingTurnItem::Ready(ci) => Some(PendingTurnItem::Ready(ci.clone())),
            PendingTurnItem::SubagentSpawn(req) => {
                if claimed_children.insert(req.child_id.clone()) {
                    Some(PendingTurnItem::SubagentSpawn(req.clone()))
                } else {
                    None
                }
            }
        })
        .collect();
    RawHistoryTurn {
        turn_id: rt.turn_id.clone(),
        rollout_ordinal: rt.rollout_ordinal,
        started_at: rt.started_at,
        completed_at: rt.completed_at,
        user_message_id_key: rt.user_message_id_key.clone(),
        user_text: rt.user_text.clone(),
        user_attachments: rt.user_attachments.clone(),
        pending_items,
    }
}

fn build_codex_subagent(
    cfg: &CodexSourceConfig,
    parent_id: &str,
    req: SubagentSpawnRequest,
    catalog: &CodexCatalog,
    visited: &mut HashSet<String>,
    parent_depth: usize,
    warnings: &mut Vec<String>,
) -> CanonicalSubagent {
    let state_idx = &catalog.state_idx;
    let on_disk = &catalog.on_disk;
    let child_meta = state_idx.threads.get(&req.child_id);
    let disk_probe = on_disk.get(&req.child_id).map(|d| &d.probe);
    let nickname = child_meta
        .and_then(|m| m.agent_nickname.clone())
        .or_else(|| disk_probe.and_then(|p| p.agent_nickname.clone()));
    let role = child_meta
        .and_then(|m| m.agent_role.clone())
        .or_else(|| disk_probe.and_then(|p| p.agent_role.clone()));
    let agent_path = child_meta.and_then(|m| m.agent_path.clone());

    // H1 guard: only load `child_session` when `state_idx` does NOT assign `child_id` to a
    // different parent and `child_id` is NOT a top-level thread.
    let parent_allowed = state_idx
        .parent_by_child
        .get(&req.child_id)
        .is_none_or(|owner| owner == parent_id)
        && !state_idx.top_level_thread_ids.contains(&req.child_id);

    let mut child_session: Option<Box<CanonicalSession>> = None;
    if parent_allowed
        && parent_depth < MAX_SUBAGENT_DEPTH
        && !visited.contains(&req.child_id)
        && let Ok(child_nid) = NativeSessionId::new(req.child_id.clone())
    {
        match load_codex_session_internal(
            cfg,
            &child_nid,
            &[],
            false,
            catalog,
            visited,
            parent_depth + 1,
            true,
        ) {
            Ok(cs) => {
                child_session = Some(Box::new(cs));
            }
            Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => {}
            Err(err) => {
                warnings.push(format!(
                    "failed to load Codex subagent `{}`: {err:#}",
                    req.child_id
                ));
            }
        }
    }

    let prompt = req
        .prompt_hint
        .or_else(|| {
            child_session.as_ref().and_then(|cs| {
                cs.turns
                    .first()
                    .map(|t| t.user_text.clone())
                    .filter(|s| !s.trim().is_empty())
            })
        })
        .or_else(|| {
            child_meta
                .map(|m| m.first_user_message.clone())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| format!("Subagent {}", req.child_id));

    let result = child_session.as_ref().and_then(|cs| {
        cs.turns.iter().rev().find_map(|t| {
            t.items.iter().rev().find_map(|it| match it {
                crate::model::CanonicalItem::AssistantMessage { text, .. }
                    if !text.trim().is_empty() =>
                {
                    Some(text.clone())
                }
                _ => None,
            })
        })
    });

    let title = match (&nickname, &role) {
        (Some(n), Some(r)) => format!("{n} ({r})"),
        (Some(n), None) => n.clone(),
        (None, Some(r)) => format!("Subagent ({r})"),
        (None, None) => agent_path
            .and_then(|ap| {
                ap.rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
            })
            .or_else(|| summarize_user_prompt(&prompt))
            .unwrap_or_else(|| format!("Subagent {}", &req.child_id[..req.child_id.len().min(8)])),
    };

    let model = req
        .model_hint
        .or_else(|| {
            child_session
                .as_ref()
                .map(|cs| cs.model_selection.model.clone())
        })
        .or_else(|| child_meta.and_then(|m| m.model.clone()));

    let started_at = child_session
        .as_ref()
        .map(|cs| cs.created_at)
        .unwrap_or(req.ts);
    let completed_at = child_session
        .as_ref()
        .map(|cs| cs.updated_at)
        .unwrap_or(req.ts)
        .max(started_at);

    CanonicalSubagent {
        native_agent_id: req.child_id,
        tool_use_id: req.tool_use_id,
        title,
        agent_type: role,
        model,
        prompt,
        result,
        attachments: Vec::new(),
        status: if req.status_hint == ItemStatus::Interrupted && child_session.is_some() {
            ItemStatus::Completed
        } else {
            req.status_hint
        },
        started_at,
        completed_at,
        child_session,
    }
}
