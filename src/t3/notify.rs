use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use rusqlite::{Connection, OptionalExtension};
use serde_json::Value;

use crate::model::{T3ProjectId, T3ThreadId};
use crate::t3::T3Paths;

const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(15);

fn candidate_binary_names() -> &'static [&'static str] {
    #[cfg(windows)]
    {
        &["t3.exe", "t3.cmd", "t3"]
    }
    #[cfg(not(windows))]
    {
        &["t3"]
    }
}

fn find_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in candidate_binary_names() {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Locates the local `t3` CLI binary used to notify a running T3 Code server, without shelling
/// out to platform-specific external utilities (`which` / `where`).
pub fn find_t3_binary(paths: &T3Paths) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("T3_BIN") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(found) = find_in_dir(&paths.base_dir.join("bin")) {
        return Some(found);
    }
    if let Some(home) = dirs::home_dir()
        && let Some(found) = find_in_dir(&home.join(".t3").join("bin"))
    {
        return Some(found);
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(found) = find_in_dir(&dir) {
                return Some(found);
            }
        }
    }
    None
}

/// Spawns `cmd` with piped stdout/stderr drained on helper threads and enforces a strict timeout
/// so a hung `t3` CLI subprocess can never deadlock or stall `t3-importer`.
fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output, String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawning t3 subprocess: {e}"))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let (out_tx, out_rx) = std::sync::mpsc::channel();
    let (err_tx, err_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = out_tx.send(buf);
    });
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = err_tx.send(buf);
    });

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                // Use a short bounded receive so a background grandchild inheriting stdout/stderr
                // can never stall the importer even if the parent `t3` process already exited 0.
                let drain_budget = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(500));
                let stdout = out_rx.recv_timeout(drain_budget).unwrap_or_default();
                let stderr = err_rx.recv_timeout(drain_budget).unwrap_or_default();
                return Ok(Output {
                    status,
                    stdout,
                    stderr,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "t3 subprocess timed out after {}s",
                        timeout.as_secs()
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("waiting on t3 subprocess: {e}"));
            }
        }
    }
}

/// Asks a live T3 Code server to add a project for an existing directory so T3 creates it natively,
/// runs git discovery, and publishes `project.created` to every connected WebSocket client.
/// Returns `true` if the server added (or confirmed) the project.
pub fn ensure_project_online(paths: &T3Paths, workspace_root: &Path) -> bool {
    if !workspace_root.is_dir() {
        return false;
    }
    let root_str = workspace_root.to_string_lossy();
    if root_str.starts_with('-') {
        return false;
    }
    let Some(t3) = find_t3_binary(paths) else {
        return false;
    };
    let mut cmd = Command::new(t3);
    cmd.args([
        "project",
        "add",
        "--base-dir",
        &paths.base_dir.to_string_lossy(),
        &root_str,
    ])
    .env("T3CODE_HOME", &paths.base_dir);
    run_command_with_timeout(&mut cmd, SUBPROCESS_TIMEOUT)
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Triggers T3's live server to publish `project.meta-updated` for a fallback SQLite-created
/// project (e.g. a historical session whose workspace directory no longer exists on disk).
pub fn notify_project_live(paths: &T3Paths, project_id: &T3ProjectId, title: &str) -> bool {
    if title.starts_with('-') {
        return false;
    }
    let Some(t3) = find_t3_binary(paths) else {
        return false;
    };
    let mut cmd = Command::new(t3);
    cmd.args([
        "project",
        "rename",
        "--base-dir",
        &paths.base_dir.to_string_lossy(),
        project_id.as_str(),
        title,
    ])
    .env("T3CODE_HOME", &paths.base_dir);
    run_command_with_timeout(&mut cmd, SUBPROCESS_TIMEOUT)
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Triggers T3's live server to publish a real `thread.model-selection-updated` event for `tid`
/// using the thread's *current* `modelSelection` from SQLite (preserving user model/options).
pub fn notify_thread_live(
    paths: &T3Paths,
    conn: &Connection,
    tid: &T3ThreadId,
) -> Result<(), String> {
    let Some(t3) = find_t3_binary(paths) else {
        return Err("t3 CLI binary not found for live server notification".to_string());
    };

    let raw_payload: Option<String> = conn
        .query_row(
            "SELECT payload_json FROM orchestration_v2_projection_threads
             WHERE thread_id = ?1 AND deleted_at IS NULL",
            [tid.as_str()],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| format!("reading thread payload for live notify: {e}"))?;

    let Some(raw) = raw_payload else {
        return Err(format!("thread {} not found for live notify", tid.as_str()));
    };
    let val: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parsing thread payload: {e}"))?;
    let sel = val
        .get("modelSelection")
        .ok_or_else(|| "thread payload missing modelSelection".to_string())?;
    let instance_id = sel
        .get("instanceId")
        .and_then(Value::as_str)
        .ok_or_else(|| "modelSelection missing instanceId".to_string())?;
    let model = sel
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| "modelSelection missing model".to_string())?;

    let mut cmd = Command::new(t3);
    cmd.args([
        "thread",
        "configure",
        "--base-dir",
        &paths.base_dir.to_string_lossy(),
        tid.as_str(),
        "--provider",
        instance_id,
        "--model",
        model,
    ]);
    if let Some(options) = sel.get("options").and_then(Value::as_array) {
        for opt in options {
            if let Some(id) = opt.get("id").and_then(Value::as_str) {
                let rendered = match opt.get("value") {
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(Value::Bool(b)) => Some(b.to_string()),
                    Some(Value::Number(n)) => Some(n.to_string()),
                    _ => None,
                };
                if let Some(v) = rendered {
                    cmd.args(["--option", &format!("{id}={v}")]);
                }
            }
        }
    }
    cmd.env("T3CODE_HOME", &paths.base_dir);

    let out = run_command_with_timeout(&mut cmd, SUBPROCESS_TIMEOUT)?;
    if out.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(format!(
            "t3 thread configure exited {}: {}",
            out.status, stderr
        ))
    }
}
