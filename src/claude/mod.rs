pub mod artifacts;
pub mod jsonl;
pub mod path_guard;

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde_json::Value;

use crate::claude::path_guard::{
    canonicalize_clean, has_no_symlink_chain, is_regular_non_symlink_dir,
    is_regular_non_symlink_file,
};
use crate::model::{
    CanonicalSession, DiscoveredSession, EntrypointKind, NativeSessionId, SourceKind,
};

#[derive(Debug, Clone)]
pub struct ClaudeSourceConfig {
    pub claude_home: PathBuf,
    pub claude_json_path: PathBuf,
}

impl ClaudeSourceConfig {
    pub fn default_paths() -> Result<Self> {
        if let Ok(env_dir) = std::env::var("CLAUDE_CONFIG_DIR") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return Ok(Self::from_claude_home(PathBuf::from(trimmed)));
            }
        }
        let home = dirs::home_dir().context("cannot determine home directory")?;
        let raw_claude_home = home.join(".claude");
        // Resolve a user-configured top-level `~/.claude` dotfiles symlink once at the boundary,
        // while keeping strict non-symlink enforcement on all session/sidecar entries inside it.
        let claude_home = canonicalize_clean(&raw_claude_home).unwrap_or(raw_claude_home);
        Ok(Self {
            claude_home,
            claude_json_path: home.join(".claude.json"),
        })
    }

    pub fn from_claude_home(raw_claude_home: PathBuf) -> Self {
        let in_dir = raw_claude_home.join(".claude.json");
        let claude_json_path = if in_dir.is_file() {
            in_dir
        } else {
            raw_claude_home
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.join(".claude.json"))
                .unwrap_or(in_dir)
        };
        let claude_home = canonicalize_clean(&raw_claude_home).unwrap_or(raw_claude_home);
        Self {
            claude_home,
            claude_json_path,
        }
    }

    pub fn projects_dir(&self) -> PathBuf {
        self.claude_home.join("projects")
    }
}

/// Fast discovery of all Claude Code session transcripts under `~/.claude/projects/<slug>/<session-id>.jsonl`.
pub fn discover_sessions(cfg: &ClaudeSourceConfig) -> Result<Vec<DiscoveredSession>> {
    let projects_dir = cfg.projects_dir();
    if !is_regular_non_symlink_dir(&projects_dir) {
        return Ok(Vec::new());
    }

    let mut sessions = Vec::new();
    for proj_entry in fs::read_dir(&projects_dir)
        .with_context(|| format!("reading {}", projects_dir.display()))?
    {
        let proj_entry = proj_entry?;
        let proj_path = proj_entry.path();
        if !is_regular_non_symlink_dir(&proj_path) {
            continue;
        }
        let project_slug = proj_entry.file_name().to_string_lossy().to_string();

        let entries = match fs::read_dir(&proj_path) {
            Ok(e) => e,
            Err(_) => continue,
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if !is_regular_non_symlink_file(&path) {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if stem.starts_with("agent-") {
                continue;
            }
            let Ok(native_session_id) = NativeSessionId::new(stem) else {
                continue;
            };

            let meta = fs::metadata(&path).ok();
            let file_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            if file_bytes == 0 {
                continue;
            }
            let modified_at = meta
                .and_then(|m| m.modified().ok())
                .map(DateTime::<Utc>::from);

            let sidecar_dir = proj_path.join(stem);
            if fs::symlink_metadata(&sidecar_dir).is_ok()
                && !has_no_symlink_chain(&proj_path, &sidecar_dir)
            {
                // Reject sessions whose sidecar directory `<sid>` is a symlink.
                continue;
            }
            if ["tool-results", "subagents", "workflows"]
                .iter()
                .any(|sub| {
                    let sp = sidecar_dir.join(sub);
                    fs::symlink_metadata(&sp).is_ok() && !has_no_symlink_chain(&proj_path, &sp)
                })
            {
                // Reject sessions whose `<sid>/{tool-results,subagents,workflows}` is a symlink.
                continue;
            }
            let subagent_count = count_files_with_ext(&sidecar_dir.join("subagents"), "jsonl");
            let tool_result_count = count_entries(&sidecar_dir.join("tool-results"));

            let probe = probe_transcript_header(&path, &sidecar_dir);
            if !probe.has_conversation_record {
                continue;
            }

            sessions.push(DiscoveredSession {
                source: SourceKind::ClaudeCode,
                native_session_id,
                transcript_path: path,
                project_slug: project_slug.clone(),
                cwd: probe.cwd,
                title: probe.title,
                entrypoint: probe.entrypoint,
                is_external_mirror: false,
                file_bytes,
                modified_at,
                subagent_count,
                tool_result_count,
            });
        }
    }

    sessions.sort_by(|a, b| {
        b.modified_at
            .cmp(&a.modified_at)
            .then_with(|| a.native_session_id.cmp(&b.native_session_id))
    });
    Ok(sessions)
}

pub fn load_session_from_path(
    cfg: &ClaudeSourceConfig,
    transcript_path: &Path,
) -> Result<CanonicalSession> {
    if !is_regular_non_symlink_file(transcript_path) {
        bail!(
            "transcript path {} is missing or is a symlink",
            transcript_path.display()
        );
    }
    let stem = transcript_path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("transcript path has no valid file stem")?;
    let native_session_id = NativeSessionId::new(stem)?;
    jsonl::parse_claude_session(cfg, transcript_path, &native_session_id, false)
}

struct HeaderProbe {
    cwd: Option<PathBuf>,
    title: Option<String>,
    entrypoint: EntrypointKind,
    has_conversation_record: bool,
}

fn probe_transcript_header(jsonl_path: &Path, sidecar_dir: &Path) -> HeaderProbe {
    let mut cwd: Option<PathBuf> = None;
    let mut title: Option<String> = read_custom_title_sidecar(sidecar_dir);
    let mut first_user_prompt: Option<String> = None;
    let mut entrypoint = EntrypointKind::Unknown;
    let mut has_conversation_record = false;

    if let Ok(file) = File::open(jsonl_path) {
        let mut reader = BufReader::new(file);
        let mut raw_buf = Vec::with_capacity(2048);
        for idx in 0..10_000 {
            if idx >= 120
                && has_conversation_record
                && cwd.is_some()
                && !matches!(entrypoint, EntrypointKind::Unknown)
                && (title.is_some() || first_user_prompt.is_some())
            {
                break;
            }
            if idx >= 400 && has_conversation_record {
                break;
            }
            raw_buf.clear();
            match reader.read_until(b'\n', &mut raw_buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let line = String::from_utf8_lossy(&raw_buf);
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if matches!(
                v.get("type").and_then(Value::as_str),
                Some("user" | "assistant")
            ) {
                has_conversation_record = true;
            }
            if cwd.is_none()
                && let Some(c) = v.get("cwd").and_then(Value::as_str)
                && !c.trim().is_empty()
            {
                cwd = Some(PathBuf::from(c));
            }
            if matches!(entrypoint, EntrypointKind::Unknown)
                && let Some(ep) = v.get("entrypoint").and_then(Value::as_str)
            {
                entrypoint = EntrypointKind::parse(Some(ep));
            }
            match v.get("type").and_then(Value::as_str) {
                Some("custom-title") => {
                    if let Some(t) = v.get("customTitle").and_then(Value::as_str) {
                        let t = t.trim();
                        if !t.is_empty() {
                            title = Some(t.to_string());
                        }
                    }
                }
                Some("ai-title") if title.is_none() => {
                    if let Some(t) = v
                        .get("aiTitle")
                        .or_else(|| v.get("title"))
                        .and_then(Value::as_str)
                    {
                        let t = t.trim();
                        if !t.is_empty() {
                            title = Some(t.to_string());
                        }
                    }
                }
                Some("user") if first_user_prompt.is_none() => {
                    let is_meta = v.get("isMeta").and_then(Value::as_bool).unwrap_or(false);
                    let is_compact = v
                        .get("isCompactSummary")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !is_meta
                        && !is_compact
                        && let Some(text) = extract_quick_user_text(&v)
                    {
                        first_user_prompt = Some(truncate_title(&text, 72));
                    }
                }
                _ => {}
            }
        }
    }

    HeaderProbe {
        cwd,
        title: title.or(first_user_prompt),
        entrypoint,
        has_conversation_record,
    }
}

pub(crate) fn read_custom_title_sidecar(sidecar_dir: &Path) -> Option<String> {
    if !is_regular_non_symlink_dir(sidecar_dir) {
        return None;
    }
    let p = sidecar_dir.join("custom-title.json");
    if !is_regular_non_symlink_file(&p) {
        return None;
    }
    let raw = fs::read_to_string(p).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    v.get("customTitle")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn extract_quick_user_text(v: &Value) -> Option<String> {
    let content = v.get("message")?.get("content")?;
    match content {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Array(arr) => {
            let mut buf = String::new();
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = item.get("text").and_then(Value::as_str)
                {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(t.trim());
                }
            }
            if buf.is_empty() { None } else { Some(buf) }
        }
        _ => None,
    }
}

pub(crate) fn truncate_title(raw: &str, max_chars: usize) -> String {
    let single_line = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (count, ch) in single_line.chars().enumerate() {
        if count + 1 > max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        "Imported Claude session".to_string()
    } else {
        out
    }
}

fn count_files_with_ext(dir: &Path, ext: &str) -> usize {
    if !is_regular_non_symlink_dir(dir) {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| {
            let p = e.path();
            is_regular_non_symlink_file(&p) && p.extension().and_then(|x| x.to_str()) == Some(ext)
        })
        .count()
}

fn count_entries(dir: &Path) -> usize {
    if !is_regular_non_symlink_dir(dir) {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| is_regular_non_symlink_file(&e.path()))
        .count()
}
