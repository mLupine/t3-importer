pub mod artifacts;
pub mod sqlite;

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::claude::jsonl::NoImportableTurnsError;
use crate::claude::path_guard::{
    canonicalize_clean, expected_owner_uid, is_regular_non_symlink_file,
};
use crate::codex::sqlite::SubagentSpawnRequest;
use crate::model::{
    CanonicalItem, CanonicalSession, CanonicalSubagent, DiscoveredSession, InteractionMode,
    ItemStatus, NativeSessionId, SourceKind,
};
use crate::opencode::artifacts::{
    collect_opencode_project_settings, collect_opencode_sidecar_artifacts,
    make_opencode_model_selection,
};
use crate::opencode::sqlite::{
    LoadedOpenCodeTurns, OpenCodeCatalog, OpenCodeSessionMeta, OpenCodeStorageEra,
    SubagentParentPolicy, build_opencode_catalog, classify_opencode_entrypoint,
    default_opencode_model_name, finalize_opencode_turns, is_placeholder_opencode_title,
    load_standalone_opencode_json_file, load_turns_for_session_meta, parse_model_json_str,
    resolve_opencode_project_and_worktree, resolve_opencode_runtime_mode,
    summarize_opencode_prompt, ts_from_opencode_ms,
};

const MAX_SUBAGENT_DEPTH: usize = 8;

type CachedWalSnapshot = (Arc<tempfile::TempDir>, PathBuf);

#[derive(Clone)]
pub struct OpenCodeSourceConfig {
    pub data_dir: PathBuf,
    pub config_dir: PathBuf,
    pub dot_opencode_dir: PathBuf,
    catalog_cache: Arc<Mutex<Option<Arc<OpenCodeCatalog>>>>,
    ro_wal_snapshot: Arc<Mutex<Option<CachedWalSnapshot>>>,
}

impl std::fmt::Debug for OpenCodeSourceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenCodeSourceConfig")
            .field("data_dir", &self.data_dir)
            .field("config_dir", &self.config_dir)
            .field("dot_opencode_dir", &self.dot_opencode_dir)
            .finish()
    }
}

impl OpenCodeSourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_data) = std::env::var("OPENCODE_DATA_DIR") {
            let trimmed = env_data.trim();
            if !trimmed.is_empty() {
                let mut cfg = Self::from_data_dir(PathBuf::from(trimmed));
                if let Ok(env_cfg) = std::env::var("OPENCODE_CONFIG_DIR") {
                    let ct = env_cfg.trim();
                    if !ct.is_empty() {
                        cfg.config_dir =
                            canonicalize_clean(Path::new(ct)).unwrap_or_else(|_| PathBuf::from(ct));
                    }
                }
                return Ok(cfg);
            }
        }

        let home = dirs::home_dir().context("cannot determine home directory")?;
        let raw_data = std::env::var("XDG_DATA_HOME")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(|xdg| PathBuf::from(xdg).join("opencode"))
            .unwrap_or_else(|| {
                let xdg_default = home.join(".local").join("share").join("opencode");
                #[cfg(windows)]
                {
                    if !xdg_default.exists()
                        && let Some(local_app) = dirs::data_local_dir()
                    {
                        let win_dir = local_app.join("opencode");
                        if win_dir.exists() {
                            return win_dir;
                        }
                    }
                }
                xdg_default
            });

        let raw_config = std::env::var("OPENCODE_CONFIG_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("XDG_CONFIG_HOME")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .map(|xdg| PathBuf::from(xdg).join("opencode"))
            })
            .unwrap_or_else(|| home.join(".config").join("opencode"));

        let raw_dot = home.join(".opencode");

        Ok(Self {
            data_dir: canonicalize_clean(&raw_data).unwrap_or(raw_data),
            config_dir: canonicalize_clean(&raw_config).unwrap_or(raw_config),
            dot_opencode_dir: canonicalize_clean(&raw_dot).unwrap_or(raw_dot),
            catalog_cache: Arc::new(Mutex::new(None)),
            ro_wal_snapshot: Arc::new(Mutex::new(None)),
        })
    }

    /// Constructs a hermetic `OpenCodeSourceConfig` rooted at `raw_data_dir` (used when
    /// `--opencode-home <DIR>` is passed so tests and isolated runs never leak host `~/.config/opencode`).
    pub fn from_data_dir(raw_data_dir: PathBuf) -> Self {
        let data_dir = canonicalize_clean(&raw_data_dir).unwrap_or(raw_data_dir);
        let sub_cfg = data_dir.join("config");
        let config_dir = if sub_cfg.is_dir() {
            canonicalize_clean(&sub_cfg).unwrap_or(sub_cfg)
        } else {
            data_dir.clone()
        };
        let sub_dot = data_dir.join(".opencode");
        let dot_opencode_dir = if sub_dot.is_dir() {
            canonicalize_clean(&sub_dot).unwrap_or(sub_dot)
        } else {
            data_dir.clone()
        };
        Self {
            data_dir,
            config_dir,
            dot_opencode_dir,
            catalog_cache: Arc::new(Mutex::new(None)),
            ro_wal_snapshot: Arc::new(Mutex::new(None)),
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.ro_wal_snapshot.lock() {
            *guard = None;
        }
    }

    fn catalog(&self) -> Result<Arc<OpenCodeCatalog>> {
        if let Ok(guard) = self.catalog_cache.lock()
            && let Some(ref cached) = *guard
        {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(build_opencode_catalog(self)?);
        if let Ok(mut guard) = self.catalog_cache.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(built)
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("opencode.db")
    }

    pub fn storage_dir(&self) -> PathBuf {
        self.data_dir.join("storage")
    }

    pub fn tool_output_dir(&self) -> PathBuf {
        self.data_dir.join("tool-output")
    }

    pub fn shell_dir(&self) -> PathBuf {
        self.data_dir.join("shell")
    }

    pub fn plans_dir(&self) -> PathBuf {
        let sub = self.dot_opencode_dir.join("plan");
        if sub.is_dir() {
            sub
        } else {
            self.data_dir.join("plan")
        }
    }

    pub fn user_config_candidates(&self) -> [PathBuf; 2] {
        [
            self.config_dir.join("opencode.json"),
            self.config_dir.join("opencode.jsonc"),
        ]
    }

    /// Opens `opencode.db` strictly read-only without creating `-shm` or `-wal` sidecars in the
    /// source directory and without reading uncommitted rollback-journal transactions (`M7` / `L14`),
    /// reusing any per-run cloned WAL snapshot across bulk session loads.
    pub fn open_db_ro(&self) -> Result<RoSqliteConn> {
        if let Ok(guard) = self.ro_wal_snapshot.lock()
            && let Some((ref scratch, ref tmp_db)) = *guard
        {
            let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let conn = Connection::open_with_flags(tmp_db, flags).with_context(|| {
                format!(
                    "opening cached WAL snapshot for {}",
                    self.db_path().display()
                )
            })?;
            return Ok(RoSqliteConn {
                conn,
                _scratch: Some(Arc::clone(scratch)),
            });
        }
        let opened = Self::open_sqlite_ro_checked(&self.db_path())?;
        if let Some(ref sc) = opened._scratch
            && let Ok(mut guard) = self.ro_wal_snapshot.lock()
            && guard.is_none()
        {
            *guard = Some((Arc::clone(sc), sc.path().join("snapshot.db")));
        }
        Ok(opened)
    }

    pub fn open_sqlite_ro_checked(path: &Path) -> Result<RoSqliteConn> {
        open_external_sqlite_ro_checked(path, "OpenCode")
    }
}

/// Read-only SQLite connection wrapper that optionally owns a private `0700` scratch `TempDir`
/// when reading an unindexed WAL snapshot (`<db>-wal` non-empty with `<db>-shm` absent), ensuring
/// zero `-shm` or `-wal` sidecar files are ever left behind in the source directory (`L14`).
pub struct RoSqliteConn {
    conn: Connection,
    _scratch: Option<Arc<tempfile::TempDir>>,
}

impl std::ops::Deref for RoSqliteConn {
    type Target = Connection;
    fn deref(&self) -> &Self::Target {
        &self.conn
    }
}

pub(crate) fn open_external_sqlite_ro_checked(path: &Path, label: &str) -> Result<RoSqliteConn> {
    if !is_regular_non_symlink_file(path) {
        bail!(
            "{label} SQLite database {} is missing or is a symlink",
            path.display()
        );
    }

    let check_sidecar = |suffix: &str| -> Result<(PathBuf, Option<u64>)> {
        let sp = PathBuf::from(format!("{}{suffix}", path.to_string_lossy()));
        match fs::symlink_metadata(&sp) {
            Err(_) => Ok((sp, None)),
            Ok(m) => {
                if m.file_type().is_symlink() {
                    bail!(
                        "refusing symlinked SQLite sidecar {} next to {label} database",
                        sp.display()
                    );
                }
                Ok((sp, Some(m.len())))
            }
        }
    };

    let (wal_path, wal_meta) = check_sidecar("-wal")?;
    let (_shm_path, shm_meta) = check_sidecar("-shm")?;
    let (_journal_path, journal_meta) = check_sidecar("-journal")?;

    let mut hdr = [0u8; 24];
    let n = File::open(path)
        .with_context(|| format!("opening {label} database header {}", path.display()))?
        .read(&mut hdr)
        .with_context(|| format!("reading {label} database header {}", path.display()))?;
    if n < 24 || &hdr[..16] != b"SQLite format 3\0" {
        bail!(
            "{label} SQLite database {} is corrupt or not a SQLite 3 file",
            path.display()
        );
    }
    let is_wal_header = hdr[18] == 2 || hdr[19] == 2;
    let wal_len = wal_meta.unwrap_or(0);
    let shm_exists = shm_meta.is_some();
    let journal_exists = journal_meta.is_some();

    // 1. Legacy rollback-journal databases (`hdr[18..20] == [1, 1]`): normal `SQLITE_OPEN_READ_ONLY`
    //    never creates `-wal` or `-shm`, obeys POSIX locks, and never reads uncommitted hot `-journal`
    //    pages (`M7`).
    if !is_wal_header {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)
            .with_context(|| format!("opening {label} database {}", path.display()))?;
        let _ = conn.busy_timeout(Duration::from_secs(2));
        conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
            .with_context(|| format!("probing {label} database {}", path.display()))?;
        return Ok(RoSqliteConn {
            conn,
            _scratch: None,
        });
    }

    // 2. WAL database with zero WAL frames and no rollback `-journal`, EXCEPT when BOTH a 0-byte
    //    `-wal` file AND `-shm` exist (which indicates a live WAL DB right after a truncating
    //    checkpoint — Round-3 Note 1!): open with `immutable=1` so neither pristine DBs nor DBs
    //    with a stale `-shm` and no `-wal` (`Low 5`) create new sidecars in the source directory.
    if wal_len == 0 && !journal_exists && (wal_meta.is_none() || !shm_exists) {
        let encoded = encode_sqlite_file_uri_path(path)
            .with_context(|| format!("encoding SQLite URI for {}", path.display()))?;
        let uri = format!("file:{encoded}?mode=ro&immutable=1");
        let uri_flags = OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&uri, uri_flags)
            .with_context(|| format!("opening {label} database {}", path.display()))?;
        conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
            .with_context(|| format!("probing {label} database {}", path.display()))?;
        return Ok(RoSqliteConn {
            conn,
            _scratch: None,
        });
    }

    // 3. Unindexed WAL snapshot (`-wal` has frames, `-shm` and `-journal` absent): clone DB + WAL
    //    into a private `0700` scratch directory so SQLite builds `-shm` in `/tmp` rather than
    //    mutating the source directory (`L14`).
    if wal_len > 0 && !shm_exists && !journal_exists {
        let scratch = tempfile::Builder::new()
            .prefix("t3-importer-ro-sqlite-")
            .tempdir()
            .context("creating temporary directory for read-only WAL recovery")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(scratch.path(), fs::Permissions::from_mode(0o700));
        }
        let tmp_db = scratch.path().join("snapshot.db");
        let tmp_wal = scratch.path().join("snapshot.db-wal");
        clone_or_copy_ro_snapshot_file(path, &tmp_db)?;
        clone_or_copy_ro_snapshot_file(&wal_path, &tmp_wal)?;
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&tmp_db, flags)
            .with_context(|| format!("opening cloned WAL {label} database {}", path.display()))?;
        conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
            .with_context(|| format!("reading cloned WAL {label} database {}", path.display()))?;
        return Ok(RoSqliteConn {
            conn,
            _scratch: Some(Arc::new(scratch)),
        });
    }

    // 4. Live WAL (`-shm` exists) or active journal sidecar: open directly read-only so existing
    //    `-shm` is reused without creating new files, committed WAL frames are visible, and an
    //    exclusively locked DB fails closed (`M6` / `M7`).
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)
        .with_context(|| format!("opening live WAL {label} database {}", path.display()))?;
    let _ = conn.busy_timeout(Duration::from_secs(2));
    conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |_| Ok(()))
        .with_context(|| {
            format!(
                "reading live WAL {label} database {} (database may be exclusively locked or in a read-only directory with an uncheckpointed WAL)",
                path.display()
            )
        })?;
    Ok(RoSqliteConn {
        conn,
        _scratch: None,
    })
}

fn clone_or_copy_ro_snapshot_file(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        if std::process::Command::new("/bin/cp")
            .arg("-c")
            .arg(src)
            .arg(dst)
            .status()
            .is_ok_and(|s| s.success())
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(dst, fs::Permissions::from_mode(0o600));
            }
            return Ok(());
        }
    }
    fs::copy(src, dst)
        .with_context(|| format!("copying {} to {}", src.display(), dst.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dst, fs::Permissions::from_mode(0o600));
    }
    Ok(())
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

/// Auto-detects standalone OpenCode JSON session exports (`opencode export <id> > out.json`)
/// or legacy `storage/session/<proj>/ses_*.json` files when passed via `--file <path>`.
pub fn looks_like_opencode_file(path: &Path) -> bool {
    probe_opencode_file_session_key(path).is_some()
}

pub fn probe_opencode_file_session_key(path: &Path) -> Option<String> {
    if !is_regular_non_symlink_file(path) {
        return None;
    }
    if path.extension().and_then(|e| e.to_str()) != Some("json") {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    if meta.len() == 0 || meta.len() > 256 * 1024 * 1024 {
        return None;
    }
    // Fast bounded prefix check first so multi-MB non-OpenCode JSON files aren't parsed unnecessarily.
    // `M8`: tolerate a multi-byte UTF-8 character split across the 2048-byte read boundary (`error_len().is_none()`).
    let mut prefix_buf = [0u8; 2048];
    let n = File::open(path).ok()?.read(&mut prefix_buf).ok()?;
    let prefix_str = match std::str::from_utf8(&prefix_buf[..n]) {
        Ok(s) => s,
        Err(e) if e.error_len().is_none() => {
            std::str::from_utf8(&prefix_buf[..e.valid_up_to()]).ok()?
        }
        Err(_) => return None,
    };
    let trimmed_prefix = prefix_str.trim_start_matches('\u{FEFF}').trim_start();
    if !trimmed_prefix.starts_with('{') {
        return None;
    }

    let raw = fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(raw.trim_start_matches('\u{FEFF}')).ok()?;
    if let Some(info_id) = v.pointer("/info/id").and_then(Value::as_str)
        && info_id.starts_with("ses_")
        && v.get("messages").and_then(Value::as_array).is_some()
    {
        return Some(info_id.to_string());
    }
    if let Some(id) = v.get("id").and_then(Value::as_str)
        && id.starts_with("ses_")
        && (v.get("projectID").is_some()
            || v.get("project_id").is_some()
            || v.get("directory").is_some()
            || v.pointer("/location/directory").is_some())
    {
        return Some(id.to_string());
    }
    None
}

/// Discovers all top-level OpenCode sessions across `opencode.db` (`session_v2` + `session`)
/// and any pre-SQLite `storage/session/**/*.json` files.
pub fn discover_sessions(cfg: &OpenCodeSourceConfig) -> Result<Vec<DiscoveredSession>> {
    let catalog = cfg.catalog()?;
    let db_path = cfg.db_path();

    let mut discovered = Vec::new();
    for meta in catalog.sessions_by_id.values() {
        if !catalog.top_level_ids.contains(&meta.id) {
            continue;
        }
        if meta.message_count == 0 || meta.fully_reverted {
            continue;
        }
        let Ok(native_session_id) = NativeSessionId::new(meta.id.clone()) else {
            continue;
        };

        let proj_row = catalog.projects_by_id.get(&meta.project_id);
        let (proj_root, wt_path, proj_name, is_unknown_ws) =
            resolve_opencode_project_and_worktree(&meta.directory, proj_row, &cfg.data_dir);
        let cwd = if is_unknown_ws {
            None
        } else {
            Some(wt_path.unwrap_or_else(|| proj_root.clone()))
        };
        let project_slug = proj_name
            .or_else(|| {
                proj_root
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "opencode-workspace".to_string());

        let title = meta
            .title
            .as_deref()
            .filter(|t| !is_placeholder_opencode_title(t))
            .map(ToOwned::to_owned)
            .or_else(|| {
                meta.first_user_preview
                    .as_deref()
                    .and_then(summarize_opencode_prompt)
            })
            .or_else(|| meta.title.clone());

        let has_t3_instr = catalog.t3_instruction_session_ids.contains(&meta.id);
        let entrypoint = classify_opencode_entrypoint(
            meta.permission_raw.as_deref(),
            has_t3_instr,
            meta.first_user_preview.as_deref(),
        );

        let (transcript_path, file_bytes) = match (&meta.era, &meta.legacy_json_path) {
            (OpenCodeStorageEra::LegacyJsonDir, Some(p)) => {
                let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                (p.clone(), sz)
            }
            _ => (db_path.clone(), 0),
        };
        let modified_at = (meta.time_updated_ms > 0)
            .then(|| ts_from_opencode_ms(Some(meta.time_updated_ms), DateTime::<Utc>::UNIX_EPOCH));
        let subagent_count = catalog.children_by_parent.get(&meta.id).map_or(0, Vec::len);

        discovered.push(DiscoveredSession {
            source: SourceKind::OpenCode,
            native_session_id,
            transcript_path,
            project_slug,
            cwd,
            title,
            entrypoint,
            is_external_mirror: false,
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

pub fn load_session_by_id(
    cfg: &OpenCodeSourceConfig,
    session_id: &NativeSessionId,
) -> Result<CanonicalSession> {
    let catalog = cfg.catalog()?;
    let mut visited = HashSet::new();
    load_opencode_session_internal(cfg, session_id, None, &catalog, &mut visited, 0, false)
}

pub fn load_session_from_path(
    cfg: &OpenCodeSourceConfig,
    json_path: &Path,
) -> Result<CanonicalSession> {
    if !is_regular_non_symlink_file(json_path) {
        bail!(
            "OpenCode session path {} is missing or is a symlink",
            json_path.display()
        );
    }
    let catalog = cfg.catalog()?;
    let policy = SubagentParentPolicy {
        current_parent_id: "",
        parent_by_child: &catalog.parent_by_child,
        top_level_ids: &catalog.top_level_ids,
    };
    let expected_uid = expected_owner_uid(json_path);
    let (meta, _) = load_standalone_opencode_json_file(cfg, json_path, &policy, expected_uid)?;
    let native_id = NativeSessionId::new(meta.id.clone())?;
    let mut visited = HashSet::new();
    load_opencode_session_internal(
        cfg,
        &native_id,
        Some(json_path),
        &catalog,
        &mut visited,
        0,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_opencode_session_internal(
    cfg: &OpenCodeSourceConfig,
    session_id: &NativeSessionId,
    explicit_json_path: Option<&Path>,
    catalog: &OpenCodeCatalog,
    visited: &mut HashSet<String>,
    depth: usize,
    is_subagent: bool,
) -> Result<CanonicalSession> {
    let sid_str = session_id.as_str();
    visited.insert(sid_str.to_string());

    let policy = SubagentParentPolicy {
        current_parent_id: sid_str,
        parent_by_child: &catalog.parent_by_child,
        top_level_ids: &catalog.top_level_ids,
    };

    let expected_uid = explicit_json_path
        .and_then(expected_owner_uid)
        .or_else(|| expected_owner_uid(&cfg.db_path()));

    let (meta, loaded): (OpenCodeSessionMeta, LoadedOpenCodeTurns) =
        if let Some(ep) = explicit_json_path {
            load_standalone_opencode_json_file(cfg, ep, &policy, expected_uid)?
        } else if let Some(cat_meta) = catalog.sessions_by_id.get(sid_str) {
            let l = load_turns_for_session_meta(cfg, cat_meta, &policy, expected_uid)?;
            (cat_meta.clone(), l)
        } else {
            return Err(anyhow::Error::new(NoImportableTurnsError(
                cfg.data_dir.join(sid_str),
            )));
        };

    if loaded.raw_turns.is_empty() {
        return Err(anyhow::Error::new(NoImportableTurnsError(
            explicit_json_path
                .map(Path::to_path_buf)
                .or_else(|| meta.legacy_json_path.clone())
                .unwrap_or_else(|| cfg.db_path()),
        )));
    }

    let mut warnings = loaded.warnings;

    let session_model_pair = parse_model_json_str(meta.model_raw.as_deref());
    let (model_name, model_variant) = loaded
        .inferred_model
        .or(session_model_pair)
        .or_else(|| catalog.user_default_model.clone().map(|m| (m, None)))
        .unwrap_or_else(|| {
            if !is_subagent {
                warnings.push(format!(
                    "no model recorded for OpenCode session `{sid_str}`; defaulted to `{}`",
                    default_opencode_model_name()
                ));
            }
            (default_opencode_model_name().to_string(), None)
        });
    let default_selection = make_opencode_model_selection(&model_name, model_variant.as_deref());

    let known_children: Vec<String> = catalog
        .children_by_parent
        .get(sid_str)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|cid| {
            catalog
                .parent_by_child
                .get(cid)
                .is_none_or(|owner| owner == sid_str)
        })
        .collect();

    let revert_cutoff_ts = loaded.revert_cutoff_ts;
    let unclaimed_children: Vec<(String, DateTime<Utc>)> = known_children
        .into_iter()
        .filter(|cid| !loaded.claimed_children.contains(cid) && !visited.contains(cid))
        .filter_map(|cid| {
            let cts = catalog
                .sessions_by_id
                .get(&cid)
                .map(|cm| {
                    ts_from_opencode_ms(Some(cm.time_created_ms), DateTime::<Utc>::UNIX_EPOCH)
                })
                .unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
            if revert_cutoff_ts.is_some_and(|cutoff| cts >= cutoff) {
                None
            } else {
                Some((cid, cts))
            }
        })
        .collect();

    let turns = finalize_opencode_turns(
        loaded.raw_turns,
        &default_selection,
        unclaimed_children,
        |req| build_opencode_subagent(cfg, sid_str, req, catalog, visited, depth, &mut warnings),
    );

    let effective_dir = if !meta.directory.as_os_str().is_empty() {
        &meta.directory
    } else if let Some(ref icwd) = loaded.inferred_cwd {
        icwd.as_path()
    } else {
        &meta.directory
    };
    let proj_row = catalog.projects_by_id.get(&meta.project_id);
    let (project_root, worktree_path, proj_name, is_unknown_ws) =
        resolve_opencode_project_and_worktree(effective_dir, proj_row, &cfg.data_dir);
    if is_unknown_ws && !is_subagent {
        warnings.push(format!(
            "no workspace directory recorded for OpenCode session `{sid_str}`; grouped under {}",
            project_root.display()
        ));
    }
    let project_title = proj_name
        .or_else(|| {
            project_root
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "opencode-project".to_string());

    let explicit_clean_title = meta
        .title
        .as_deref()
        .filter(|t| !is_placeholder_opencode_title(t))
        .map(ToOwned::to_owned);
    let has_explicit_title = explicit_clean_title.is_some();
    let first_turn_prompt = turns
        .iter()
        .find(|t| !t.user_text.trim().is_empty())
        .map(|t| t.user_text.as_str())
        .unwrap_or("");
    let title = explicit_clean_title
        .or_else(|| summarize_opencode_prompt(first_turn_prompt))
        .or_else(|| meta.title.clone())
        .unwrap_or_else(|| format!("OpenCode session {}", &sid_str[..sid_str.len().min(12)]));

    let has_t3_instr = catalog.t3_instruction_session_ids.contains(sid_str);
    let entrypoint = classify_opencode_entrypoint(
        meta.permission_raw.as_deref(),
        has_t3_instr,
        Some(first_turn_prompt),
    );

    let runtime_mode = resolve_opencode_runtime_mode(meta.permission_raw.as_deref());
    let active_agent = loaded.inferred_agent.as_deref().or(meta.agent.as_deref());
    let interaction_mode = if active_agent == Some("plan") {
        InteractionMode::Plan
    } else {
        InteractionMode::Default
    };

    let first_turn_start = turns
        .first()
        .map(|t| t.started_at)
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    let last_turn_end = turns
        .last()
        .map(|t| t.completed_at)
        .unwrap_or(first_turn_start);
    let meta_created = (meta.time_created_ms > 0)
        .then(|| ts_from_opencode_ms(Some(meta.time_created_ms), first_turn_start));
    let meta_updated = (meta.time_updated_ms > 0)
        .then(|| ts_from_opencode_ms(Some(meta.time_updated_ms), last_turn_end));
    let created_at = meta_created.map_or(first_turn_start, |dt| dt.min(first_turn_start));
    let updated_at = meta_updated
        .map_or(last_turn_end, |dt| dt.max(last_turn_end))
        .max(created_at);

    let final_model_selection = turns
        .last()
        .map(|t| t.model_selection.clone())
        .unwrap_or(default_selection);

    let latest_context_usage = loaded.latest_context_usage.or_else(|| {
        turns
            .iter()
            .rev()
            .find_map(|t| t.last_context_usage.clone())
    });
    let total_cost_usd = (loaded.total_cost > 0.0).then(|| format!("{:.6}", loaded.total_cost));
    let forked_from_session_id = meta
        .fork_session_id
        .and_then(|fsid| NativeSessionId::new(fsid).ok());
    let archived_at = meta
        .time_archived_ms
        .filter(|&ms| ms > 0)
        .map(|ms| ts_from_opencode_ms(Some(ms), updated_at));

    let (sidecar_artifacts, project_settings) = if is_subagent {
        (Vec::new(), None)
    } else {
        let arts = collect_opencode_sidecar_artifacts(cfg, &loaded.referenced_paths, expected_uid);
        let settings = collect_opencode_project_settings(cfg, &project_root, &mut warnings);
        (arts, settings)
    };

    let transcript_path = explicit_json_path
        .map(Path::to_path_buf)
        .or(meta.legacy_json_path)
        .unwrap_or_else(|| cfg.db_path());

    Ok(CanonicalSession {
        source: SourceKind::OpenCode,
        native_session_id: session_id.clone(),
        transcript_path,
        project_root,
        project_title,
        worktree_path,
        git_branch: None,
        title,
        has_explicit_title,
        entrypoint,
        is_external_mirror: false,
        runtime_mode,
        interaction_mode,
        model_selection: final_model_selection,
        created_at,
        updated_at,
        archived_at,
        pull_requests: loaded.pull_requests,
        latest_context_usage,
        total_cost_usd,
        forked_from_session_id,
        turns,
        sidecar_artifacts,
        project_settings,
        warnings,
    })
}

fn build_opencode_subagent(
    cfg: &OpenCodeSourceConfig,
    parent_id: &str,
    req: SubagentSpawnRequest,
    catalog: &OpenCodeCatalog,
    visited: &mut HashSet<String>,
    parent_depth: usize,
    warnings: &mut Vec<String>,
) -> CanonicalSubagent {
    let child_meta = catalog.sessions_by_id.get(&req.child_id);
    let agent_role = child_meta.and_then(|m| m.agent.clone());

    let parent_allowed = catalog
        .parent_by_child
        .get(&req.child_id)
        .is_none_or(|owner| owner == parent_id)
        && !catalog.top_level_ids.contains(&req.child_id);

    let mut child_session: Option<Box<CanonicalSession>> = None;
    if parent_allowed && parent_depth >= MAX_SUBAGENT_DEPTH {
        warnings.push(format!(
            "skipped nested OpenCode subagent `{}` beyond maximum recursion depth ({MAX_SUBAGENT_DEPTH})",
            req.child_id
        ));
    } else if parent_allowed
        && !visited.contains(&req.child_id)
        && let Ok(child_nid) = NativeSessionId::new(req.child_id.clone())
    {
        match load_opencode_session_internal(
            cfg,
            &child_nid,
            None,
            catalog,
            visited,
            parent_depth + 1,
            true,
        ) {
            Ok(mut cs) => {
                warnings.append(&mut cs.warnings);
                child_session = Some(Box::new(cs));
            }
            Err(err) if err.downcast_ref::<NoImportableTurnsError>().is_some() => {}
            Err(err) => {
                warnings.push(format!(
                    "failed to load OpenCode subagent `{}`: {err:#}",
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
        .unwrap_or_else(|| format!("Subagent {}", req.child_id));

    let result = child_session.as_ref().and_then(|cs| {
        cs.turns.iter().rev().find_map(|t| {
            t.items.iter().rev().find_map(|it| match it {
                CanonicalItem::AssistantMessage { text, .. } if !text.trim().is_empty() => {
                    Some(text.clone())
                }
                _ => None,
            })
        })
    });

    let title = child_meta
        .and_then(|m| m.title.as_deref())
        .filter(|t| !is_placeholder_opencode_title(t))
        .map(ToOwned::to_owned)
        .or_else(|| agent_role.as_ref().map(|r| format!("Subagent ({r})")))
        .or_else(|| summarize_opencode_prompt(&prompt))
        .unwrap_or_else(|| format!("Subagent {}", &req.child_id[..req.child_id.len().min(12)]));

    let model = req.model_hint.or_else(|| {
        child_session
            .as_ref()
            .map(|cs| cs.model_selection.model.clone())
    });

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
        agent_type: agent_role,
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
