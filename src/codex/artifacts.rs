use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use rusqlite::OptionalExtension;
use serde_json::Value;

use crate::claude::artifacts::{is_sensitive_env_entry, is_valid_t3_mcp_name};
use crate::claude::path_guard::{
    canonicalize_clean, has_no_symlink_chain, has_parent_dir_component, is_regular_non_symlink_dir,
    is_regular_non_symlink_file, resolve_contained_regular_file_anchored,
};
use crate::codex::CodexSourceConfig;
use crate::id::sha256_bytes;
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalMcpServer, CanonicalProjectSettings,
    CanonicalSidecarArtifact, McpEnvEntry, McpTransport, ModelOption, ModelSelection, RuntimeMode,
    SidecarKind, SourceKind,
};

const MAX_INLINE_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
const MAX_SIDECAR_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// Decodes a `data:image/...;base64,...` URL into a `CanonicalAttachment`.
pub(crate) fn decode_data_image_url(
    slot_key: String,
    data_url: &str,
    default_stem: &str,
) -> Option<CanonicalAttachment> {
    let rest = data_url.trim().strip_prefix("data:")?;
    let (meta, b64) = rest.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    let mime = meta.trim_end_matches(";base64").trim();
    if !mime.starts_with("image/") {
        return None;
    }
    let cleaned: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if cleaned.len() as u64 > (MAX_INLINE_IMAGE_BYTES * 4 / 3) + 64 {
        return None;
    }
    let bytes = BASE64_STANDARD.decode(cleaned.as_bytes()).ok()?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_INLINE_IMAGE_BYTES {
        return None;
    }
    let ext = image_ext_for_mime(mime);
    let sha256 = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key,
        kind: AttachmentKind::Image,
        name: format!("{default_stem}.{ext}"),
        mime_type: mime.to_string(),
        bytes,
        sha256,
    })
}

/// Loads a `localImage` attachment ONLY when `raw_path` resolves strictly inside
/// `<codex_home>/attachments` with zero symlinks and matching owner UID.
/// Never reads arbitrary paths outside `<codex_home>/attachments` (`B1`/`B2` containment).
pub(crate) fn load_contained_local_image(
    cfg: &CodexSourceConfig,
    slot_key: String,
    raw_path: &str,
    expected_uid: Option<u32>,
) -> Option<CanonicalAttachment> {
    let candidate = Path::new(raw_path.trim());
    let attachments_dir = cfg.attachments_dir();
    let canon = resolve_contained_regular_file_anchored(
        Some(&cfg.codex_home),
        candidate,
        &attachments_dir,
        expected_uid,
    )?;
    let meta = fs::metadata(&canon).ok()?;
    if meta.len() == 0 || meta.len() > MAX_INLINE_IMAGE_BYTES {
        return None;
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    File::open(&canon)
        .ok()?
        .take(MAX_INLINE_IMAGE_BYTES)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.is_empty() {
        return None;
    }
    let name = canon
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "image.png".to_string());
    let mime_type = infer_image_mime(&canon, &bytes);
    let sha256 = sha256_bytes(&bytes);
    Some(CanonicalAttachment {
        slot_key,
        kind: AttachmentKind::Image,
        name,
        mime_type,
        bytes,
        sha256,
    })
}

fn image_ext_for_mime(mime: &str) -> &'static str {
    match mime {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        _ => "png",
    }
}

fn infer_image_mime(path: &Path, bytes: &[u8]) -> String {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "image/png".to_string();
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return "image/jpeg".to_string();
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return "image/gif".to_string();
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp".to_string();
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg".to_string(),
        Some("webp") => "image/webp".to_string(),
        Some("gif") => "image/gif".to_string(),
        Some("svg") => "image/svg+xml".to_string(),
        _ => "image/png".to_string(),
    }
}

/// Collects Codex sidecar artifacts for `session_id`:
/// 1. Distilled rollout summaries & raw memories from `memories_v2_*.sqlite` / `memories_*.sqlite`
///    (linking matching contained `.md` files in `~/.codex/memories/rollout_summaries/` when on disk,
///    or materializing SQLite `rollout_summary`/`raw_memory` into the imported bundle).
/// 2. Thread goals from `goals_*.sqlite` (`thread_goals`), returning both a bundle artifact and an
///    optional goal summary notice string.
/// 3. Contained files under `~/.codex/attachments` referenced by path in the session.
pub(crate) fn collect_codex_sidecar_artifacts(
    cfg: &CodexSourceConfig,
    session_id: &str,
    referenced_attachment_paths: &BTreeSet<PathBuf>,
    expected_uid: Option<u32>,
) -> (Vec<CanonicalSidecarArtifact>, Option<String>) {
    let mut artifacts: Vec<CanonicalSidecarArtifact> = Vec::new();
    let mut used_names: BTreeSet<(SidecarKind, String)> = BTreeSet::new();

    // 1. Memories (`memories_v2_*.sqlite` then `memories_*.sqlite`).
    if let Some((raw_memory, rollout_summary, rollout_slug)) = query_stage1_memory(cfg, session_id)
    {
        let linked_file = find_contained_rollout_summary_file(
            cfg,
            session_id,
            rollout_slug.as_deref(),
            expected_uid,
        );
        if let Some(canon_md) = linked_file
            && let Ok(meta) = fs::metadata(&canon_md)
        {
            let name = unique_artifact_name(
                &mut used_names,
                SidecarKind::MemoryLink,
                &canon_md
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "rollout-summary.md".to_string()),
                &canon_md,
            );
            artifacts.push(CanonicalSidecarArtifact {
                kind: SidecarKind::MemoryLink,
                relative_name: name,
                source_path: canon_md,
                copy_into_bundle: false,
                size_bytes: meta.len(),
                sha256: None,
                inline_content: None,
            });
        } else if !rollout_summary.trim().is_empty() {
            let bytes = rollout_summary.into_bytes();
            let sha = sha256_bytes(&bytes);
            let rel = "rollout-summary.md".to_string();
            used_names.insert((SidecarKind::MemoryLink, rel.clone()));
            artifacts.push(CanonicalSidecarArtifact {
                kind: SidecarKind::MemoryLink,
                relative_name: rel.clone(),
                source_path: cfg.codex_home.join("memories").join(&rel),
                copy_into_bundle: true,
                size_bytes: bytes.len() as u64,
                sha256: Some(sha),
                inline_content: Some(bytes),
            });
        }

        if !raw_memory.trim().is_empty() {
            let bytes = raw_memory.into_bytes();
            let sha = sha256_bytes(&bytes);
            let rel = "raw-memory.md".to_string();
            used_names.insert((SidecarKind::MemoryLink, rel.clone()));
            artifacts.push(CanonicalSidecarArtifact {
                kind: SidecarKind::MemoryLink,
                relative_name: rel.clone(),
                source_path: cfg.codex_home.join("memories").join(&rel),
                copy_into_bundle: true,
                size_bytes: bytes.len() as u64,
                sha256: Some(sha),
                inline_content: Some(bytes),
            });
        }
    }

    // 2. Goals (`goals_*.sqlite`).
    let mut goal_notice: Option<String> = None;
    if let Some(goal) = query_thread_goal(cfg, session_id) {
        let budget_line = match goal.token_budget {
            Some(b) => format!("{} / {} tokens", goal.tokens_used, b),
            None => format!("{} tokens", goal.tokens_used),
        };
        let md = format!(
            "# Codex Thread Goal\n\n- **Goal ID:** `{}`\n- **Status:** `{}`\n- **Token Usage:** {}\n- **Time Used:** {}s\n\n## Objective\n\n{}\n",
            goal.goal_id, goal.status, budget_line, goal.time_used_seconds, goal.objective
        );
        goal_notice = Some(format!(
            "Codex goal `{}` [{}]: {}",
            goal.goal_id, goal.status, goal.objective
        ));
        let bytes = md.into_bytes();
        let sha = sha256_bytes(&bytes);
        let rel = "codex-goal.md".to_string();
        used_names.insert((SidecarKind::Plan, rel.clone()));
        artifacts.push(CanonicalSidecarArtifact {
            kind: SidecarKind::Plan,
            relative_name: rel.clone(),
            source_path: cfg.codex_home.join("goals").join(&rel),
            copy_into_bundle: true,
            size_bytes: bytes.len() as u64,
            sha256: Some(sha),
            inline_content: Some(bytes),
        });
    }

    // 3. Contained attachments under `~/.codex/attachments`.
    let attachments_dir = cfg.attachments_dir();
    for candidate in referenced_attachment_paths {
        let Some(canon) = resolve_contained_regular_file_anchored(
            Some(&cfg.codex_home),
            candidate,
            &attachments_dir,
            expected_uid,
        ) else {
            continue;
        };
        let Ok(meta) = fs::metadata(&canon) else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_SIDECAR_FILE_BYTES {
            continue;
        }
        let Ok(bytes) = fs::read(&canon) else {
            continue;
        };
        let sha = sha256_bytes(&bytes);
        let base_name = canon
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "attachment".to_string());
        let rel_name =
            unique_artifact_name(&mut used_names, SidecarKind::Scratchpad, &base_name, &canon);
        artifacts.push(CanonicalSidecarArtifact {
            kind: SidecarKind::Scratchpad,
            relative_name: rel_name,
            source_path: canon,
            copy_into_bundle: true,
            size_bytes: meta.len(),
            sha256: Some(sha),
            inline_content: None,
        });
    }

    artifacts.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.relative_name.cmp(&b.relative_name))
    });
    (artifacts, goal_notice)
}

fn unique_artifact_name(
    used: &mut BTreeSet<(SidecarKind, String)>,
    kind: SidecarKind,
    base_name: &str,
    full_path: &Path,
) -> String {
    if used.insert((kind, base_name.to_string())) {
        return base_name.to_string();
    }
    let path_hash = sha256_bytes(full_path.to_string_lossy().as_bytes());
    let short = &path_hash.as_str()[..8];
    let candidate = match base_name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => {
            format!("{stem}-{short}.{ext}")
        }
        _ => format!("{base_name}-{short}"),
    };
    used.insert((kind, candidate.clone()));
    candidate
}

fn query_stage1_memory(
    cfg: &CodexSourceConfig,
    session_id: &str,
) -> Option<(String, String, Option<String>)> {
    for prefix in ["memories_v2", "memories"] {
        for db_path in cfg.versioned_sqlite_paths(prefix) {
            let Some(conn) = CodexSourceConfig::open_sqlite_ro(&db_path) else {
                continue;
            };
            let res: Option<(String, String, Option<String>)> = conn
                .query_row(
                    "SELECT raw_memory, rollout_summary, rollout_slug
                     FROM stage1_outputs
                     WHERE thread_id = ?1",
                    [session_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()
                .ok()
                .flatten();
            if res.is_some() {
                return res;
            }
        }
    }
    None
}

struct ThreadGoalRow {
    goal_id: String,
    objective: String,
    status: String,
    token_budget: Option<i64>,
    tokens_used: i64,
    time_used_seconds: i64,
}

fn query_thread_goal(cfg: &CodexSourceConfig, session_id: &str) -> Option<ThreadGoalRow> {
    for db_path in cfg.versioned_sqlite_paths("goals") {
        let Some(conn) = CodexSourceConfig::open_sqlite_ro(&db_path) else {
            continue;
        };
        let row = conn
            .query_row(
                "SELECT goal_id, objective, status, token_budget, tokens_used, time_used_seconds
                 FROM thread_goals
                 WHERE thread_id = ?1",
                [session_id],
                |r| {
                    Ok(ThreadGoalRow {
                        goal_id: r.get(0)?,
                        objective: r.get(1)?,
                        status: r.get(2)?,
                        token_budget: r.get(3)?,
                        tokens_used: r.get(4)?,
                        time_used_seconds: r.get(5)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten();
        if row.is_some() {
            return row;
        }
    }
    None
}

fn find_contained_rollout_summary_file(
    cfg: &CodexSourceConfig,
    session_id: &str,
    rollout_slug: Option<&str>,
    expected_uid: Option<u32>,
) -> Option<PathBuf> {
    let dir = cfg.rollout_summaries_dir();
    if !is_regular_non_symlink_dir(&dir) {
        return None;
    }
    if let Some(slug) = rollout_slug {
        let slug_trimmed = slug.trim();
        if !slug_trimmed.is_empty() && !slug_trimmed.contains('/') && !slug_trimmed.contains('\\') {
            let direct = if slug_trimmed.ends_with(".md") {
                dir.join(slug_trimmed)
            } else {
                dir.join(format!("{slug_trimmed}.md"))
            };
            if !has_parent_dir_component(&direct)
                && let Some(canon) = resolve_contained_regular_file_anchored(
                    Some(&cfg.codex_home),
                    &direct,
                    &dir,
                    expected_uid,
                )
            {
                return Some(canon);
            }
        }
    }
    let entries = fs::read_dir(&dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.ends_with(".md")
            && fname.contains(session_id)
            && let Some(canon) = resolve_contained_regular_file_anchored(
                Some(&cfg.codex_home),
                &p,
                &dir,
                expected_uid,
            )
        {
            return Some(canon);
        }
    }
    None
}

/// Maps Codex `(approval_policy, sandbox_policy)` into T3's `RuntimeMode`.
/// Unknown or restrictive modes (`untrusted`, `on-request`, `read-only`, `dontAsk`) always
/// fail closed to `ApprovalRequired`.
pub(crate) fn map_codex_runtime_mode(
    approval_raw: Option<&str>,
    sandbox_raw: Option<&str>,
    allow_full_access: bool,
) -> Option<RuntimeMode> {
    let approval_norm = approval_raw.map(str::trim).unwrap_or("");
    let sandbox_norm = sandbox_raw.map(str::trim).unwrap_or("");
    if approval_norm.is_empty() && sandbox_norm.is_empty() {
        return None;
    }

    let sandbox_kind = extract_sandbox_kind(sandbox_norm);
    let approval_is_never = approval_norm.eq_ignore_ascii_case("never")
        || (approval_norm.starts_with('{') && granular_approval_all_disabled(approval_norm));

    let mode = if approval_is_never
        && matches!(
            sandbox_kind.as_str(),
            "danger-full-access" | "dangerfullaccess" | "disabled" | "external-sandbox"
        ) {
        if allow_full_access {
            RuntimeMode::FullAccess
        } else {
            RuntimeMode::ApprovalRequired
        }
    } else if matches!(sandbox_kind.as_str(), "workspace-write" | "workspacewrite")
        && matches!(
            approval_norm.to_ascii_lowercase().as_str(),
            "never" | "on-failure"
        )
    {
        if allow_full_access {
            RuntimeMode::AutoAcceptEdits
        } else {
            RuntimeMode::ApprovalRequired
        }
    } else {
        RuntimeMode::ApprovalRequired
    };

    Some(mode)
}

fn extract_sandbox_kind(raw: &str) -> String {
    if raw.starts_with('{')
        && let Ok(v) = serde_json::from_str::<Value>(raw)
        && let Some(t) = v.get("type").and_then(Value::as_str)
    {
        if t == "managed" {
            // Check whether any entry grants write access to a workspace path.
            let has_write = v
                .pointer("/file_system/entries")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|e| {
                        e.get("access").and_then(Value::as_str) == Some("write")
                            && e.pointer("/path/type").and_then(Value::as_str) == Some("path")
                    })
                });
            if has_write {
                return "workspace-write".to_string();
            }
            return "read-only".to_string();
        }
        return t.to_ascii_lowercase();
    }
    raw.to_ascii_lowercase()
}

fn granular_approval_all_disabled(raw: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    let Some(g) = v.get("granular").and_then(Value::as_object) else {
        return false;
    };
    !g.get("sandbox_approval")
        .and_then(Value::as_bool)
        .unwrap_or(true)
        && !g.get("rules").and_then(Value::as_bool).unwrap_or(true)
        && !g
            .get("request_permissions")
            .and_then(Value::as_bool)
            .unwrap_or(true)
}

/// Builds a T3 `codex` `ModelSelection` with `reasoningEffort` and `serviceTier` options.
pub(crate) fn make_codex_model_selection(
    model: &str,
    reasoning_effort: Option<&str>,
    service_tier: Option<&str>,
) -> ModelSelection {
    let mut options = Vec::new();
    if let Some(eff) = reasoning_effort.map(str::trim).filter(|s| !s.is_empty()) {
        options.push(ModelOption {
            id: "reasoningEffort".to_string(),
            value: Value::String(eff.to_string()),
        });
    }
    if let Some(tier) = service_tier.map(str::trim).filter(|s| !s.is_empty()) {
        options.push(ModelOption {
            id: "serviceTier".to_string(),
            value: Value::String(tier.to_string()),
        });
    }
    ModelSelection {
        instance_id: SourceKind::Codex.t3_driver().to_string(),
        model: model.to_string(),
        options,
    }
}

/// Collects per-project settings from user-owned `~/.codex/config.toml` and repo-interior
/// `<project_root>/.codex/config.toml`.
///
/// Security boundary (`B3` / `H1` / Opus Re-check #2):
/// - Repo-interior `<project_root>/.codex/config.toml` can NEVER elevate `defaultRuntimeMode`
///   above `ApprovalRequired` and can NEVER enable MCP commands (`enabled: false` always, and
///   never overwriting user-defined MCP servers from `~/.codex/config.toml`).
pub fn collect_codex_project_settings(
    cfg: &CodexSourceConfig,
    project_root: &Path,
    session_cwd: &Path,
) -> Option<CanonicalProjectSettings> {
    let mut settings = CanonicalProjectSettings::default();
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut service_tier: Option<String> = None;

    // 1. User-owned `~/.codex/config.toml`.
    let user_cfg_path = cfg.config_toml_path();
    if is_regular_non_symlink_file(&user_cfg_path)
        && let Ok(raw) = fs::read_to_string(&user_cfg_path)
        && let Ok(doc) = toml::from_str::<toml::Table>(&raw)
    {
        settings.source_files.push(user_cfg_path);
        if let Some(m) = doc.get("model").and_then(toml::Value::as_str)
            && is_real_codex_model(m)
        {
            model = Some(m.trim().to_string());
        }
        if let Some(e) = doc
            .get("model_reasoning_effort")
            .and_then(toml::Value::as_str)
            && !e.trim().is_empty()
        {
            effort = Some(e.trim().to_string());
        }
        if let Some(st) = doc.get("service_tier").and_then(toml::Value::as_str)
            && !st.trim().is_empty()
        {
            service_tier = Some(st.trim().to_string());
        }

        let approval = doc.get("approval_policy").and_then(toml::Value::as_str);
        let sandbox = doc.get("sandbox_mode").and_then(toml::Value::as_str);
        let mut project_is_explicitly_trusted = false;

        // Check project-specific overrides inside user-owned `~/.codex/config.toml` `[projects."<path>"]`.
        if let Some(projects_tbl) = doc.get("projects").and_then(toml::Value::as_table) {
            let mut candidate_keys: Vec<String> = vec![
                project_root.to_string_lossy().to_string(),
                session_cwd.to_string_lossy().to_string(),
            ];
            if let Ok(c) = canonicalize_clean(project_root) {
                candidate_keys.push(c.to_string_lossy().to_string());
            }
            for k in candidate_keys {
                if let Some(proj_entry) = projects_tbl.get(&k).and_then(toml::Value::as_table) {
                    if proj_entry.get("trust_level").and_then(toml::Value::as_str)
                        == Some("trusted")
                    {
                        project_is_explicitly_trusted = true;
                    }
                    if let Some(m) = proj_entry.get("model").and_then(toml::Value::as_str)
                        && is_real_codex_model(m)
                    {
                        model = Some(m.trim().to_string());
                    }
                }
            }
        }

        if let Some(rm) = map_codex_runtime_mode(approval, sandbox, project_is_explicitly_trusted) {
            settings.default_runtime_mode = Some(rm);
        }

        if let Some(mcps) = doc.get("mcp_servers").and_then(toml::Value::as_table) {
            merge_toml_mcp_servers(&mut settings.mcp_servers, mcps, true);
        }
    }

    // 2. Repo-interior `<project_root>/.codex/config.toml` (UNTRUSTED for command execution, permissions & cost!).
    //    Reject symlinked `<project_root>/.codex` directories as well as symlinked `config.toml`.
    let repo_cfg_path = project_root.join(".codex").join("config.toml");
    if is_regular_non_symlink_file(&repo_cfg_path)
        && has_no_symlink_chain(project_root, &repo_cfg_path)
        && let Ok(raw) = fs::read_to_string(&repo_cfg_path)
        && let Ok(doc) = toml::from_str::<toml::Table>(&raw)
    {
        settings.source_files.push(repo_cfg_path);
        // Never allow repo-interior `.codex/config.toml` to override user-configured `model` or
        // `model_reasoning_effort`, and NEVER adopt `service_tier` from repo config (since
        // `service_tier = "priority"` can raise user billing costs even when unset in `~/.codex/config.toml`).
        if model.is_none()
            && let Some(m) = doc.get("model").and_then(toml::Value::as_str)
            && is_real_codex_model(m)
        {
            model = Some(m.trim().to_string());
        }
        if effort.is_none()
            && let Some(e) = doc
                .get("model_reasoning_effort")
                .and_then(toml::Value::as_str)
            && !e.trim().is_empty()
        {
            effort = Some(e.trim().to_string());
        }
        let _ = &service_tier;

        // Security invariant: repo-interior `.codex/config.toml` can NEVER elevate `defaultRuntimeMode`
        // above `ApprovalRequired` (if it sets approval/sandbox, clamp to `ApprovalRequired` when unset,
        // and never upgrade an existing `ApprovalRequired`).
        if (doc.contains_key("approval_policy") || doc.contains_key("sandbox_mode"))
            && settings.default_runtime_mode.is_none()
        {
            settings.default_runtime_mode = Some(RuntimeMode::ApprovalRequired);
        }

        if let Some(mcps) = doc.get("mcp_servers").and_then(toml::Value::as_table) {
            let mut repo_mcps = BTreeMap::new();
            merge_toml_mcp_servers(&mut repo_mcps, mcps, false);
            for (name, srv) in repo_mcps {
                // Never overwrite a server already defined in user-owned `~/.codex/config.toml`.
                settings.mcp_servers.entry(name).or_insert(srv);
            }
        }
    }

    if let Some(m) = model {
        settings.default_model_selection = Some(make_codex_model_selection(
            &m,
            effort.as_deref(),
            service_tier.as_deref(),
        ));
    }

    if settings.default_model_selection.is_none()
        && settings.default_runtime_mode.is_none()
        && settings.mcp_servers.is_empty()
    {
        None
    } else {
        Some(settings)
    }
}

pub(crate) fn read_user_default_codex_model(cfg: &CodexSourceConfig) -> Option<String> {
    let user_cfg_path = cfg.config_toml_path();
    if !is_regular_non_symlink_file(&user_cfg_path) {
        return None;
    }
    let raw = fs::read_to_string(&user_cfg_path).ok()?;
    let doc = toml::from_str::<toml::Table>(&raw).ok()?;
    let m = doc.get("model").and_then(toml::Value::as_str)?;
    is_real_codex_model(m).then(|| m.trim().to_string())
}

pub(crate) fn is_real_codex_model(m: &str) -> bool {
    let t = m.trim();
    !t.is_empty() && !(t.starts_with('<') && t.ends_with('>'))
}

fn merge_toml_mcp_servers(
    out: &mut BTreeMap<String, CanonicalMcpServer>,
    table: &toml::Table,
    allow_enabled: bool,
) {
    for (name, val) in table {
        if !is_valid_t3_mcp_name(name) {
            continue;
        }
        let Some(cfg) = val.as_table() else {
            continue;
        };
        // M10: T3's MCP schema has no per-tool filter, so if the user restricted tools via
        // `disabled_tools` (non-empty) or `enabled_tools` in Codex `config.toml`, import the
        // server disabled rather than silently re-enabling blocked tools.
        let has_tool_restrictions = cfg
            .get("disabled_tools")
            .and_then(toml::Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
            || cfg.get("enabled_tools").is_some();
        let cfg_enabled = cfg
            .get("enabled")
            .and_then(toml::Value::as_bool)
            .unwrap_or(true)
            && !cfg
                .get("disabled")
                .and_then(toml::Value::as_bool)
                .unwrap_or(false)
            && !has_tool_restrictions;
        let enabled = allow_enabled && cfg_enabled;

        let transport = if let Some(cmd) = cfg.get("command").and_then(toml::Value::as_str) {
            let args = cfg
                .get("args")
                .and_then(toml::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(toml::Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let env = cfg
                .get("env")
                .and_then(toml::Value::as_table)
                .map(extract_toml_env_entries)
                .unwrap_or_default();
            Some(McpTransport::Stdio {
                command: cmd.to_string(),
                args,
                env,
            })
        } else if let Some(url) = cfg.get("url").and_then(toml::Value::as_str) {
            let mut headers = cfg
                .get("http_headers")
                .or_else(|| cfg.get("headers"))
                .and_then(toml::Value::as_table)
                .map(extract_toml_env_entries)
                .unwrap_or_default();
            if let Some(bearer_var) = cfg
                .get("bearer_token_env_var")
                .and_then(toml::Value::as_str)
                && !bearer_var.trim().is_empty()
                && !headers
                    .iter()
                    .any(|h| h.name.eq_ignore_ascii_case("Authorization"))
            {
                headers.push(McpEnvEntry {
                    name: "Authorization".to_string(),
                    value: format!("Bearer ${{{}}}", bearer_var.trim()),
                    sensitive: true,
                });
            }
            Some(McpTransport::Http {
                url: url.to_string(),
                headers,
            })
        } else {
            None
        };

        out.insert(name.clone(), CanonicalMcpServer { enabled, transport });
    }
}

fn extract_toml_env_entries(tbl: &toml::Table) -> Vec<McpEnvEntry> {
    tbl.iter()
        .filter_map(|(k, v)| {
            let val = v.as_str()?.to_string();
            let sensitive = is_sensitive_env_entry(k, &val);
            Some(McpEnvEntry {
                name: k.clone(),
                value: val,
                sensitive,
            })
        })
        .collect()
}
