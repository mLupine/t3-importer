pub mod artifacts;
pub mod attachments;
pub mod chunked;
pub mod notify;
pub mod read;
pub mod search;
pub mod settings;
pub mod verify;
pub mod write;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, ErrorCode, OpenFlags};
use serde::Serialize;
use uuid::Uuid;

pub const MIN_SUPPORTED_MIGRATION_ID: i64 = 163;
pub const TESTED_MIGRATION_ID: i64 = 188;

#[derive(Debug, Clone)]
pub struct T3Paths {
    pub base_dir: PathBuf,
    pub userdata_dir: PathBuf,
    pub db_path: PathBuf,
    pub owner_lock_path: PathBuf,
    pub attachments_dir: PathBuf,
    pub settings_path: PathBuf,
    pub imported_artifacts_dir: PathBuf,
}

impl T3Paths {
    pub fn from_base_dir(base_dir: PathBuf) -> Self {
        let userdata_dir = base_dir.join("userdata");
        let db_path = userdata_dir.join("statev2.sqlite");
        let owner_lock_path = userdata_dir.join("server-owner.sqlite");
        let attachments_dir = userdata_dir.join("attachments");
        let settings_path = userdata_dir.join("settings.json");
        let imported_artifacts_dir = base_dir.join("imported");
        Self {
            base_dir,
            userdata_dir,
            db_path,
            owner_lock_path,
            attachments_dir,
            settings_path,
            imported_artifacts_dir,
        }
    }

    pub fn default_paths() -> Result<Self> {
        if let Ok(env_home) = std::env::var("T3CODE_HOME") {
            let trimmed = env_home.trim();
            if !trimmed.is_empty() {
                return Ok(Self::from_base_dir(PathBuf::from(trimmed)));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        Ok(Self::from_base_dir(home.join(".t3")))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApplyMode {
    /// T3 Code server is not running; importer holds the exclusive `server-owner.sqlite` lock.
    Offline,
    /// Live T3 Code server holds `server-owner.sqlite`; importer uses short per-session WAL
    /// transactions with `SQLITE_BUSY` retries and in-transaction race guards.
    Online,
}

impl ApplyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::Online => "online",
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum T3Error {
    #[error(
        "T3 Code server currently holds the exclusive lock on {0}. Omit `--offline-only` to import online while T3 Code is running, or quit T3 Code first."
    )]
    ServerRunning(PathBuf),
    #[error("T3 Code database not found at {0}")]
    DatabaseMissing(PathBuf),
    #[error("T3 Code schema incompatible: {0}")]
    SchemaIncompatible(String),
}

/// Exclusive lock matching T3 Code's own `tryAcquireSqliteLock(server-owner.sqlite)`.
/// Holding this guard prevents T3 Code from starting while an offline `apply` mutates `statev2.sqlite`.
pub struct ServerOwnerLock {
    conn: Connection,
}

impl ServerOwnerLock {
    pub fn try_acquire(paths: &T3Paths) -> Result<Self> {
        fs::create_dir_all(&paths.userdata_dir)
            .with_context(|| format!("creating {}", paths.userdata_dir.display()))?;
        let conn = Connection::open(&paths.owner_lock_path)
            .with_context(|| format!("opening {}", paths.owner_lock_path.display()))?;
        conn.execute_batch("PRAGMA busy_timeout = 0;")?;
        match conn.execute_batch("BEGIN EXCLUSIVE;") {
            Ok(()) => Ok(Self { conn }),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if matches!(
                    err.code,
                    ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked
                ) =>
            {
                Err(T3Error::ServerRunning(paths.owner_lock_path.clone()).into())
            }
            Err(err) => Err(err).context("acquiring server-owner.sqlite exclusive lock"),
        }
    }
}

impl Drop for ServerOwnerLock {
    fn drop(&mut self) {
        let _ = self.conn.execute_batch("ROLLBACK;");
    }
}

/// Coordinates apply mode against T3 Code's `server-owner.sqlite` lock:
/// - If T3 Code is stopped, acquires and holds the exclusive lock (`ApplyMode::Offline`) so T3
///   cannot start mid-write.
/// - If T3 Code is running, proceeds in `ApplyMode::Online` unless `offline_only` is requested.
pub enum ApplySessionGuard {
    OfflineExclusive(ServerOwnerLock),
    OnlineLive,
}

impl ApplySessionGuard {
    pub fn acquire(paths: &T3Paths, offline_only: bool) -> Result<Self> {
        match ServerOwnerLock::try_acquire(paths) {
            Ok(lock) => Ok(Self::OfflineExclusive(lock)),
            Err(err) => {
                if err
                    .downcast_ref::<T3Error>()
                    .is_some_and(|e| matches!(e, T3Error::ServerRunning(_)))
                {
                    if offline_only {
                        Err(err)
                    } else {
                        Ok(Self::OnlineLive)
                    }
                } else {
                    Err(err)
                }
            }
        }
    }

    pub fn mode(&self) -> ApplyMode {
        match self {
            Self::OfflineExclusive(_) => ApplyMode::Offline,
            Self::OnlineLive => ApplyMode::Online,
        }
    }
}

/// Probes whether a live T3 Code server currently holds `server-owner.sqlite` without creating
/// directories, lock files, or leaving any filesystem side effects (safe for `--dry-run`).
pub fn detect_apply_mode(paths: &T3Paths) -> ApplyMode {
    if !paths.owner_lock_path.is_file() {
        return ApplyMode::Offline;
    }
    let Ok(conn) = Connection::open_with_flags(
        &paths.owner_lock_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) else {
        return ApplyMode::Offline;
    };
    let _ = conn.execute_batch("PRAGMA busy_timeout = 0;");
    match conn.execute_batch("BEGIN EXCLUSIVE;") {
        Ok(()) => {
            let _ = conn.execute_batch("ROLLBACK;");
            ApplyMode::Offline
        }
        Err(rusqlite::Error::SqliteFailure(err, _))
            if matches!(
                err.code,
                ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked
            ) =>
        {
            ApplyMode::Online
        }
        Err(_) => ApplyMode::Offline,
    }
}

pub fn open_readonly(paths: &T3Paths) -> Result<Connection> {
    if !paths.db_path.is_file() {
        return Err(T3Error::DatabaseMissing(paths.db_path.clone()).into());
    }
    let conn = Connection::open_with_flags(
        &paths.db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("opening {} read-only", paths.db_path.display()))?;
    conn.execute_batch("PRAGMA busy_timeout = 5000;")?;
    Ok(conn)
}

pub fn open_readwrite(paths: &T3Paths) -> Result<Connection> {
    open_readwrite_for_mode(paths, ApplyMode::Offline)
}

pub fn open_readwrite_for_mode(paths: &T3Paths, mode: ApplyMode) -> Result<Connection> {
    if !paths.db_path.is_file() {
        return Err(T3Error::DatabaseMissing(paths.db_path.clone()).into());
    }
    let conn = Connection::open_with_flags(
        &paths.db_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("opening {} read-write", paths.db_path.display()))?;
    // In Online mode, disable WAL autocheckpoint on the importer's connection so we never compete
    // with T3 Code's server on WAL checkpointing/resets or stall short write transactions.
    let wal_ckpt_pragma = match mode {
        ApplyMode::Online => "PRAGMA wal_autocheckpoint = 0;",
        ApplyMode::Offline => "",
    };
    conn.execute_batch(&format!(
        "PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 10000;
         PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         {wal_ckpt_pragma}"
    ))?;
    Ok(conn)
}

/// Fast per-transaction migration check (single indexed query, <0.05ms) so an online T3 Code
/// auto-update / schema migration mid-batch aborts cleanly before writing incompatible rows.
/// Compares against `expected_migration_id` captured when the session apply started.
pub fn check_schema_version_fast(
    conn: &Connection,
    expected_migration_id: Option<i64>,
    strict: bool,
    allow_untested_newer: bool,
) -> Result<()> {
    let (migration_id, migration_name): (i64, String) = conn
        .query_row(
            "SELECT migration_id, name FROM effect_sql_migrations ORDER BY migration_id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|e| T3Error::SchemaIncompatible(format!("reading effect_sql_migrations: {e}")))?;

    if migration_id < MIN_SUPPORTED_MIGRATION_ID {
        return Err(T3Error::SchemaIncompatible(format!(
            "migration {migration_id} ({migration_name}) is older than minimum supported {MIN_SUPPORTED_MIGRATION_ID}"
        ))
        .into());
    }
    if let Some(expected) = expected_migration_id
        && migration_id != expected
    {
        return Err(T3Error::SchemaIncompatible(format!(
            "database migration changed mid-import from {expected} to {migration_id} ({migration_name})"
        ))
        .into());
    }
    if strict && migration_id != TESTED_MIGRATION_ID {
        return Err(T3Error::SchemaIncompatible(format!(
            "database migration is {migration_id} ({migration_name}); tested version is {TESTED_MIGRATION_ID}"
        ))
        .into());
    }
    if !allow_untested_newer && migration_id > TESTED_MIGRATION_ID {
        return Err(T3Error::SchemaIncompatible(format!(
            "database migration {migration_id} ({migration_name}) is newer than tested version {TESTED_MIGRATION_ID}; upgrade t3-importer or pass --allow-untested-schema to proceed"
        ))
        .into());
    }
    Ok(())
}

/// Reads the current latest migration ID for mid-run drift detection.
pub fn current_migration_id(conn: &Connection) -> Result<i64> {
    conn.query_row(
        "SELECT migration_id FROM effect_sql_migrations ORDER BY migration_id DESC LIMIT 1",
        [],
        |r| r.get(0),
    )
    .map_err(|e| T3Error::SchemaIncompatible(format!("reading effect_sql_migrations: {e}")).into())
}

#[derive(Debug, Clone)]
pub struct SchemaCheckReport {
    pub migration_id: i64,
    pub migration_name: String,
    pub warnings: Vec<String>,
}

pub fn check_schema_compatible(conn: &Connection, strict: bool) -> Result<SchemaCheckReport> {
    check_schema_with_policy(conn, strict, true)
}

pub fn check_schema_with_policy(
    conn: &Connection,
    strict: bool,
    allow_untested_newer: bool,
) -> Result<SchemaCheckReport> {
    let required_tables = [
        "effect_sql_migrations",
        "projection_projects",
        "orchestration_events",
        "orchestration_v2_projection_metadata",
        "orchestration_v2_projection_threads",
        "orchestration_v2_projection_thread_item_counts",
        "orchestration_v2_projection_runs",
        "orchestration_v2_projection_run_attempts",
        "orchestration_v2_projection_nodes",
        "orchestration_v2_projection_messages",
        "orchestration_v2_projection_turn_items",
        "orchestration_v2_turn_item_positions",
        "orchestration_v2_projection_plans",
        "orchestration_v2_projection_subagents",
        "orchestration_v2_projection_provider_sessions",
        "orchestration_v2_projection_provider_threads",
        "orchestration_v2_projection_provider_turns",
        "orchestration_v2_projection_provider_session_bindings",
        "orchestration_v2_message_search",
        "orchestration_v2_message_cjk_search",
    ];

    for tbl in required_tables {
        let exists: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?1",
            [tbl],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Err(
                T3Error::SchemaIncompatible(format!("required table `{tbl}` is missing")).into(),
            );
        }
    }

    let (migration_id, migration_name): (i64, String) = conn
        .query_row(
            "SELECT migration_id, name FROM effect_sql_migrations ORDER BY migration_id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|e| T3Error::SchemaIncompatible(format!("reading effect_sql_migrations: {e}")))?;

    if migration_id < MIN_SUPPORTED_MIGRATION_ID {
        return Err(T3Error::SchemaIncompatible(format!(
            "migration {migration_id} ({migration_name}) is older than minimum supported {MIN_SUPPORTED_MIGRATION_ID}"
        ))
        .into());
    }

    let mut warnings = Vec::new();
    if migration_id != TESTED_MIGRATION_ID {
        let msg = format!(
            "database migration is {migration_id} ({migration_name}); tested version is {TESTED_MIGRATION_ID}"
        );
        if strict {
            return Err(T3Error::SchemaIncompatible(msg).into());
        }
        if !allow_untested_newer && migration_id > TESTED_MIGRATION_ID {
            return Err(T3Error::SchemaIncompatible(format!(
                "{msg} (upgrade t3-importer or pass --allow-untested-schema to write to an untested newer schema)"
            ))
            .into());
        }
        warnings.push(msg);
    }

    Ok(SchemaCheckReport {
        migration_id,
        migration_name,
        warnings,
    })
}

/// Attempts an atomic copy-on-write clone:
/// - macOS APFS: invokes `/bin/cp -c -p --` directly (bypassing PATH so Homebrew GNU `cp` never
///   intercepts `-c`).
/// - Linux: invokes `cp --reflink=always -p --`.
fn try_cow_clone(src: &Path, dst: &Path) -> bool {
    #[cfg(target_os = "macos")]
    let (prog, args) = ("/bin/cp", ["-c", "-p", "--"]);
    #[cfg(target_os = "linux")]
    let (prog, args) = ("cp", ["--reflink=always", "-p", "--"]);
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let (prog, args): (&str, [&str; 0]) = ("", []);

    if prog.is_empty() {
        return false;
    }
    Command::new(prog)
        .args(args)
        .arg(src)
        .arg(dst)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn verify_backup_readable(backup_db: &Path) -> Result<()> {
    let conn = Connection::open_with_flags(
        backup_db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("opening backup {} for verification", backup_db.display()))?;
    let _page_count: i64 = conn
        .query_row("SELECT page_count FROM pragma_page_count", [], |r| r.get(0))
        .context("verifying backup pragma_page_count")?;
    let _threads: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM orchestration_v2_projection_threads",
            [],
            |r| r.get(0),
        )
        .context("verifying backup orchestration_v2_projection_threads")?;
    Ok(())
}

/// Creates a WAL-safe backup of `statev2.sqlite` (and `-wal`, never `-shm`).
/// - In `ApplyMode::Offline`: clones `statev2.sqlite` + `-wal` (falling back to plain copy).
/// - In `ApplyMode::Online`: pins a read-only WAL snapshot transaction (`BEGIN; SELECT count(*) FROM
///   sqlite_schema`), atomically CoW-clones `statev2.sqlite` first and `-wal` second (skipping
///   `-shm` so SQLite cleanly recovers WAL on open, matching T3's own `serviceLauncher` live backup
///   strategy). If atomic CoW cloning is unavailable on the target filesystem, falls back to
///   SQLite's built-in online backup API (`rusqlite::backup::Backup`). Always verifies the backup
///   opens cleanly before returning.
fn ensure_backup_parent_dir(dir: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            bail!("refusing symlinked backup directory {}", dir.display());
        }
        if !meta.is_dir() {
            bail!(
                "backup destination {} exists and is not a directory",
                dir.display()
            );
        }
        // Preserve permissions on pre-existing parent directories (e.g. `/tmp` or a user-managed
        // folder); our newly created `statev2-backup-*` run directory inside it is always `0700`.
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut b = fs::DirBuilder::new();
        b.recursive(true).mode(0o700);
        b.create(dir)
            .with_context(|| format!("creating backup dir {}", dir.display()))?;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("restricting permissions on {}", dir.display()))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
            .with_context(|| format!("creating backup dir {}", dir.display()))?;
    }
    Ok(())
}

fn create_fresh_private_run_dir(run_dir: &Path) -> Result<()> {
    if fs::symlink_metadata(run_dir).is_ok() {
        bail!(
            "backup run directory {} already exists; refusing to reuse",
            run_dir.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut b = fs::DirBuilder::new();
        b.mode(0o700);
        b.create(run_dir)
            .with_context(|| format!("creating backup run dir {}", run_dir.display()))?;
        fs::set_permissions(run_dir, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(run_dir)
            .with_context(|| format!("creating backup run dir {}", run_dir.display()))?;
    }
    Ok(())
}

fn enforce_private_file_mode(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if path.is_file() {
            fs::set_permissions(path, fs::Permissions::from_mode(0o600))
                .with_context(|| format!("restricting permissions on {}", path.display()))?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

pub fn backup_database(paths: &T3Paths, dest_dir: &Path, mode: ApplyMode) -> Result<PathBuf> {
    ensure_backup_parent_dir(dest_dir)?;
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let nonce = &Uuid::new_v4().simple().to_string()[..8];
    let run_dir = dest_dir.join(format!("statev2-backup-{stamp}-{nonce}"));
    create_fresh_private_run_dir(&run_dir)?;

    let dst_db = run_dir.join("statev2.sqlite");
    let src_wal = PathBuf::from(format!("{}-wal", paths.db_path.display()));
    let dst_wal = run_dir.join("statev2.sqlite-wal");

    match mode {
        ApplyMode::Offline => {
            if !try_cow_clone(&paths.db_path, &dst_db) {
                fs::copy(&paths.db_path, &dst_db).with_context(|| {
                    format!(
                        "copying {} to {}",
                        paths.db_path.display(),
                        dst_db.display()
                    )
                })?;
            }
            if src_wal.is_file() && !try_cow_clone(&src_wal, &dst_wal) {
                fs::copy(&src_wal, &dst_wal).with_context(|| {
                    format!("copying {} to {}", src_wal.display(), dst_wal.display())
                })?;
            }
        }
        ApplyMode::Online => {
            let snap_conn = open_readonly(paths)?;
            let journal_mode: String = snap_conn
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap_or_default();
            let mut cow_ok = false;

            if journal_mode.eq_ignore_ascii_case("wal") {
                // Pin a WAL read snapshot so checkpointing/truncation cannot recycle WAL frames
                // past our snapshot while we clone statev2.sqlite and then statev2.sqlite-wal.
                snap_conn.execute_batch("BEGIN;")?;
                let _schema_cnt: i64 =
                    snap_conn.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;
                if try_cow_clone(&paths.db_path, &dst_db) {
                    if src_wal.is_file() {
                        if try_cow_clone(&src_wal, &dst_wal) {
                            cow_ok = true;
                        } else {
                            let _ = fs::remove_file(&dst_db);
                            let _ = fs::remove_file(&dst_wal);
                        }
                    } else {
                        cow_ok = true;
                    }
                }
                let _ = snap_conn.execute_batch("ROLLBACK;");
            }
            drop(snap_conn);

            if !cow_ok {
                // Non-CoW filesystem or non-WAL DB while online: pin a read-only WAL snapshot on
                // `src_conn` so concurrent T3 commits never restart `sqlite3_backup_step`, then
                // copy all pages in one uninterrupted pass without blocking T3 writers.
                let src_conn = open_readonly(paths)?;
                src_conn.execute_batch("BEGIN;")?;
                let _schema_cnt: i64 =
                    src_conn.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;
                let mut dst_conn = Connection::open(&dst_db)
                    .with_context(|| format!("creating online backup DB {}", dst_db.display()))?;
                let backup = rusqlite::backup::Backup::new(&src_conn, &mut dst_conn)
                    .context("initializing SQLite online backup")?;
                backup.step(-1).context("running SQLite online backup")?;
                drop(backup);
                let _ = src_conn.execute_batch("ROLLBACK;");
            }
        }
    }

    enforce_private_file_mode(&dst_db)?;
    enforce_private_file_mode(&dst_wal)?;

    verify_backup_readable(&dst_db).with_context(|| {
        let _ = fs::remove_dir_all(&run_dir);
        format!("verifying backup at {}", run_dir.display())
    })?;
    // Opening a WAL-mode backup read-only may recreate `-shm`; remove it so the backup directory
    // contains only the clean DB (+ `-wal` if present), matching T3's own serviceLauncher backup.
    let _ = fs::remove_file(run_dir.join("statev2.sqlite-shm"));
    enforce_private_file_mode(&dst_db)?;
    enforce_private_file_mode(&dst_wal)?;

    Ok(run_dir)
}
