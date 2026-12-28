use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::claude::artifacts::{is_sensitive_env_entry, is_valid_t3_mcp_name};
use crate::claude::path_guard::{
    canonicalize_clean, expected_owner_uid, has_no_symlink_chain, has_parent_dir_component,
    is_regular_non_symlink_dir, is_regular_non_symlink_file, matches_expected_uid,
};
use crate::id::sha256_bytes;
use crate::model::{
    CanonicalMcpServer, CanonicalProjectSettings, CanonicalSidecarArtifact, McpEnvEntry,
    McpTransport, ModelOption, ModelSelection, RuntimeMode, SidecarKind, SourceKind,
};

pub const DEFAULT_GROK_MODEL: &str = "grok-4.7";
const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;
const MAX_SIDECAR_FILE_BYTES: u64 = 5 * 1024 * 1024;
const MAX_SIDECAR_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

pub fn is_real_grok_model(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && !(trimmed.starts_with('<') && trimmed.ends_with('>'))
}

/// Normalizes a Grok Build model identifier and optional reasoning effort into T3 Code's
/// `ModelSelection` (`instanceId = "grok"`, `options = [{ id: "reasoningEffort", value }]`).
pub fn normalize_grok_model_selection(
    raw_model: Option<&str>,
    raw_reasoning_effort: Option<&str>,
) -> ModelSelection {
    let model = raw_model
        .map(str::trim)
        .filter(|s| is_real_grok_model(s))
        .map(normalize_grok_model_slug)
        .unwrap_or_else(|| DEFAULT_GROK_MODEL.to_string());

    let mut options = Vec::new();
    if let Some(effort) = raw_reasoning_effort.and_then(normalize_reasoning_effort) {
        options.push(ModelOption {
            id: "reasoningEffort".to_string(),
            value: json!(effort),
        });
    }

    ModelSelection {
        instance_id: SourceKind::GrokBuild.t3_driver().to_string(),
        model,
        options,
    }
}

fn normalize_grok_model_slug(raw: &str) -> String {
    match raw {
        "grok-4.7-build" => "grok-4.7".to_string(),
        other => other.to_string(),
    }
}

pub fn normalize_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "extra_high" | "extra-high" => Some("xhigh"),
        _ => None,
    }
}

pub fn grok_max_context_tokens(declared: Option<u64>) -> u64 {
    declared.filter(|&v| v > 0).unwrap_or(256_000)
}

/// Collects project-level T3 settings derived strictly from user-owned files under `grok_home`
/// (`config.toml` and `trusted_folders.toml`).
///
/// Security boundary: NEVER reads repo-interior `.grok/config.toml` or `.grok/mcp.json` to
/// elevate `defaultRuntimeMode` or register enabled MCP commands. Elevates `defaultRuntimeMode`
/// to `FullAccess` ONLY when BOTH `project_root` AND `worktree_path` (if distinct) are
/// explicitly trusted in `trusted_folders.toml` and the user opted into auto-approve/yolo in
/// `config.toml`.
pub fn collect_grok_project_settings(
    grok_home: &Path,
    project_root: &Path,
    worktree_path: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Option<CanonicalProjectSettings> {
    if !is_regular_non_symlink_dir(grok_home) {
        return None;
    }

    let config_path = grok_home.join("config.toml");
    let trust_path = grok_home.join("trusted_folders.toml");

    let mut source_files = Vec::new();
    let mut default_model_selection = None;
    let mut user_wants_full_access = false;
    let mut mcp_servers: BTreeMap<String, CanonicalMcpServer> = BTreeMap::new();

    if let Some(config_text) =
        read_bounded_user_file(&config_path, grok_home, MAX_CONFIG_BYTES, warnings)
    {
        match toml::from_str::<toml::Value>(&config_text) {
            Ok(doc) => {
                source_files.push(config_path.clone());

                if let Some(models_tbl) = doc.get("models").and_then(toml::Value::as_table) {
                    let default_model = models_tbl.get("default").and_then(toml::Value::as_str);
                    let default_effort = models_tbl
                        .get("default_reasoning_effort")
                        .and_then(toml::Value::as_str);
                    if default_model.is_some_and(is_real_grok_model) || default_effort.is_some() {
                        default_model_selection = Some(normalize_grok_model_selection(
                            default_model,
                            default_effort,
                        ));
                    }
                }

                if let Some(ui_tbl) = doc.get("ui").and_then(toml::Value::as_table) {
                    let yolo = ui_tbl
                        .get("yolo")
                        .and_then(toml::Value::as_bool)
                        .unwrap_or(false);
                    let perm = ui_tbl
                        .get("permission_mode")
                        .and_then(toml::Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase());
                    if yolo
                        || matches!(
                            perm.as_deref(),
                            Some("always-approve" | "auto-approve" | "bypass-permissions" | "yolo")
                        )
                    {
                        user_wants_full_access = true;
                    }
                }

                let mut disabled_servers: HashSet<String> = HashSet::new();
                if let Some(arr) = doc
                    .get("disabled_mcp_servers")
                    .and_then(toml::Value::as_array)
                {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            disabled_servers.insert(s.to_string());
                        }
                    }
                }
                if let Some(arr) = doc
                    .get("mcp")
                    .and_then(toml::Value::as_table)
                    .and_then(|t| t.get("disabled_mcp_servers"))
                    .and_then(toml::Value::as_array)
                {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            disabled_servers.insert(s.to_string());
                        }
                    }
                }

                if let Some(mcp_tbl) = doc.get("mcp_servers").and_then(toml::Value::as_table) {
                    extract_grok_mcp_servers(
                        mcp_tbl,
                        &disabled_servers,
                        &mut mcp_servers,
                        warnings,
                    );
                }
            }
            Err(err) => {
                warnings.push(format!(
                    "failed to parse Grok Build config {}: {err}",
                    config_path.display()
                ));
            }
        }
    }

    let trusted_roots = if let Some(trust_text) =
        read_bounded_user_file(&trust_path, grok_home, MAX_CONFIG_BYTES, warnings)
    {
        match toml::from_str::<toml::Value>(&trust_text) {
            Ok(doc) => {
                source_files.push(trust_path.clone());
                parse_trusted_folders(&doc)
            }
            Err(err) => {
                warnings.push(format!(
                    "failed to parse Grok Build trusted_folders {}: {err}",
                    trust_path.display()
                ));
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    if source_files.is_empty() {
        return None;
    }

    let project_trusted = is_path_trusted(project_root, &trusted_roots);
    let worktree_trusted = match worktree_path {
        Some(wt) => is_path_trusted(wt, &trusted_roots),
        None => true,
    };

    let default_runtime_mode = if user_wants_full_access && project_trusted && worktree_trusted {
        Some(RuntimeMode::FullAccess)
    } else {
        Some(RuntimeMode::ApprovalRequired)
    };

    Some(CanonicalProjectSettings {
        default_model_selection,
        default_runtime_mode,
        mcp_servers,
        source_files,
    })
}

fn parse_trusted_folders(doc: &toml::Value) -> Vec<(PathBuf, bool)> {
    let mut entries = Vec::new();
    let Some(folders) = doc.get("folders").and_then(toml::Value::as_table) else {
        return entries;
    };
    for (raw_path, val) in folders {
        let Some(trusted) = val
            .as_table()
            .and_then(|t| t.get("trusted"))
            .and_then(toml::Value::as_bool)
        else {
            continue;
        };
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            continue;
        }
        let pb = PathBuf::from(trimmed);
        if !pb.is_absolute() || has_parent_dir_component(&pb) {
            continue;
        }
        if trusted {
            let Ok(meta) = fs::symlink_metadata(&pb) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                continue;
            }
        } else {
            // Explicit `trusted = false` deny entries must still apply even when keyed by a
            // symlinked alias pointing to the folder.
            let Ok(meta) = fs::metadata(&pb) else {
                continue;
            };
            if !meta.is_dir() {
                continue;
            }
        }
        if let Ok(canon) = canonicalize_clean(&pb) {
            entries.push((canon, trusted));
        }
    }
    entries
}

/// Finds the nearest git repository/worktree root (an ancestor directory containing `.git`,
/// whether a directory or a worktree `.git` file).
fn find_git_repo_root(dir: &Path) -> Option<PathBuf> {
    for ancestor in dir.ancestors() {
        let dot_git = ancestor.join(".git");
        if fs::symlink_metadata(&dot_git).is_ok() {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn is_path_trusted(candidate: &Path, folder_entries: &[(PathBuf, bool)]) -> bool {
    if folder_entries.is_empty() || !candidate.is_absolute() || has_parent_dir_component(candidate)
    {
        return false;
    }
    // Never grant elevated trust to a directory that no longer exists on disk.
    let Ok(meta) = fs::symlink_metadata(candidate) else {
        return false;
    };
    if !meta.file_type().is_dir() || meta.file_type().is_symlink() {
        return false;
    }
    let Ok(canon) = canonicalize_clean(candidate) else {
        return false;
    };

    // Nearest (deepest component count) matching folder entry wins, including `trusted = false`.
    let mut best_match: Option<(&PathBuf, bool, usize)> = None;
    for (root, trusted) in folder_entries {
        if canon.starts_with(root) {
            let depth = root.components().count();
            let take = match best_match {
                None => true,
                Some((_, prev_trusted, prev_depth)) => {
                    depth > prev_depth || (depth == prev_depth && !*trusted && prev_trusted)
                }
            };
            if take {
                best_match = Some((root, *trusted, depth));
            }
        }
    }

    let Some((matched_root, true, _)) = best_match else {
        return false;
    };

    // Nested git checkouts are never covered by an enclosing folder's trust: if `canon` is inside
    // a git repo/worktree, `matched_root` must belong to the EXACT same git repo/worktree root.
    if let Some(cand_git_root) = find_git_repo_root(&canon) {
        let root_git_root = find_git_repo_root(matched_root);
        if root_git_root.as_deref() != Some(cand_git_root.as_path()) {
            return false;
        }
    }

    true
}

fn extract_grok_mcp_servers(
    tbl: &toml::map::Map<String, toml::Value>,
    disabled_servers: &HashSet<String>,
    out: &mut BTreeMap<String, CanonicalMcpServer>,
    warnings: &mut Vec<String>,
) {
    for (name, val) in tbl {
        if !is_valid_t3_mcp_name(name) {
            warnings.push(format!(
                "skipping Grok Build MCP server `{name}`: name is not valid for T3 Code"
            ));
            continue;
        }
        let Some(cfg) = val.as_table() else {
            continue;
        };
        let mut enabled = cfg
            .get("enabled")
            .and_then(toml::Value::as_bool)
            .unwrap_or(true);
        if cfg
            .get("disabled")
            .and_then(toml::Value::as_bool)
            .unwrap_or(false)
            || disabled_servers.contains(name.as_str())
        {
            enabled = false;
        }

        let mut has_unresolved = false;

        let command = cfg
            .get("command")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let url = cfg
            .get("url")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let transport = if let Some(cmd) = command {
            if has_unresolved_placeholder(&cmd) {
                has_unresolved = true;
            }
            let mut args = Vec::new();
            if let Some(arr) = cfg.get("args").and_then(toml::Value::as_array) {
                for a in arr {
                    if let Some(s) = a.as_str() {
                        if has_unresolved_placeholder(s) {
                            has_unresolved = true;
                        }
                        args.push(s.to_string());
                    }
                }
            }
            let mut env = Vec::new();
            if let Some(env_tbl) = cfg.get("env").and_then(toml::Value::as_table) {
                for (ek, ev) in env_tbl {
                    if let Some(vs) = ev.as_str() {
                        if has_unresolved_placeholder(vs) {
                            has_unresolved = true;
                        }
                        env.push(McpEnvEntry {
                            name: ek.clone(),
                            value: vs.to_string(),
                            sensitive: is_sensitive_env_entry(ek, vs),
                        });
                    }
                }
            }
            Some(McpTransport::Stdio {
                command: cmd,
                args,
                env,
            })
        } else if let Some(u) = url {
            if has_unresolved_placeholder(&u) {
                has_unresolved = true;
            }
            let mut headers = Vec::new();
            if let Some(h_tbl) = cfg
                .get("headers")
                .or_else(|| cfg.get("http_headers"))
                .and_then(toml::Value::as_table)
            {
                for (hk, hv) in h_tbl {
                    if let Some(vs) = hv.as_str() {
                        if has_unresolved_placeholder(vs) {
                            has_unresolved = true;
                        }
                        headers.push(McpEnvEntry {
                            name: hk.clone(),
                            value: vs.to_string(),
                            sensitive: is_sensitive_env_entry(hk, vs),
                        });
                    }
                }
            }
            if let Some(tok_env) = cfg
                .get("bearer_token_env_var")
                .and_then(toml::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                has_unresolved = true;
                headers.push(McpEnvEntry {
                    name: "Authorization".to_string(),
                    value: format!("Bearer ${{{tok_env}}}"),
                    sensitive: true,
                });
            }
            Some(McpTransport::Http { url: u, headers })
        } else {
            None
        };

        let Some(transport) = transport else {
            warnings.push(format!(
                "skipping Grok Build MCP server `{name}`: missing both command and url"
            ));
            continue;
        };

        if has_unresolved && enabled {
            enabled = false;
            warnings.push(format!(
                "disabled Grok Build MCP server `{name}` because it references unresolved environment variables"
            ));
        }

        out.insert(
            name.clone(),
            CanonicalMcpServer {
                enabled,
                transport: Some(transport),
            },
        );
    }
}

fn has_unresolved_placeholder(s: &str) -> bool {
    if s.contains("${") || s.contains("{env:") {
        return true;
    }
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next.is_ascii_uppercase() || next == b'_' {
                let mut end = i + 2;
                while end < bytes.len()
                    && (bytes[end].is_ascii_uppercase()
                        || bytes[end].is_ascii_digit()
                        || bytes[end] == b'_')
                {
                    end += 1;
                }
                if end - (i + 1) >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

/// Collects strictly contained sidecar artifacts from a Grok Build session directory
/// (`plan.md`, non-empty `plan.json`, `compaction/*.md`, `goal/*.md`).
/// Never follows symlinks, never leaves `session_dir`, and never copies auth/lock/debug files.
pub fn collect_grok_sidecar_artifacts(
    session_dir: &Path,
    warnings: &mut Vec<String>,
) -> Vec<CanonicalSidecarArtifact> {
    let mut artifacts = Vec::new();
    let Some(canon_session) = canonicalize_clean(session_dir).ok() else {
        return artifacts;
    };
    if !is_regular_non_symlink_dir(&canon_session) {
        return artifacts;
    }

    let mut total_bytes = 0u64;

    // 1. plan.md
    collect_single_sidecar(
        &canon_session,
        &canon_session.join("plan.md"),
        SidecarKind::Plan,
        "plan.md",
        &mut total_bytes,
        &mut artifacts,
        warnings,
    );

    // 2. plan.json (only if it has non-empty todos)
    let plan_json_path = canon_session.join("plan.json");
    if is_regular_non_symlink_file(&plan_json_path)
        && has_no_symlink_chain(&canon_session, &plan_json_path)
        && check_owner_uid(&plan_json_path, &canon_session)
        && let Ok(raw) = read_bounded_bytes(&plan_json_path, MAX_SIDECAR_FILE_BYTES)
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw)
        && val
            .get("todos")
            .and_then(|t| t.as_object())
            .is_some_and(|m| !m.is_empty())
        && total_bytes.saturating_add(raw.len() as u64) <= MAX_SIDECAR_TOTAL_BYTES
    {
        total_bytes = total_bytes.saturating_add(raw.len() as u64);
        artifacts.push(CanonicalSidecarArtifact {
            kind: SidecarKind::Plan,
            relative_name: "plan.json".to_string(),
            source_path: plan_json_path,
            copy_into_bundle: true,
            size_bytes: raw.len() as u64,
            sha256: Some(sha256_bytes(&raw)),
            inline_content: None,
        });
    }

    // 3. compaction/*.md
    collect_subdir_markdown(
        &canon_session,
        "compaction",
        SidecarKind::Scratchpad,
        "compaction",
        &mut total_bytes,
        &mut artifacts,
        warnings,
    );

    // 4. goal/*.md
    collect_subdir_markdown(
        &canon_session,
        "goal",
        SidecarKind::Plan,
        "goal",
        &mut total_bytes,
        &mut artifacts,
        warnings,
    );

    artifacts.sort_by(|a, b| a.relative_name.cmp(&b.relative_name));
    artifacts
}

fn collect_subdir_markdown(
    canon_session: &Path,
    subdir_name: &str,
    kind: SidecarKind,
    rel_prefix: &str,
    total_bytes: &mut u64,
    out: &mut Vec<CanonicalSidecarArtifact>,
    warnings: &mut Vec<String>,
) {
    let dir = canon_session.join(subdir_name);
    if !is_regular_non_symlink_dir(&dir)
        || !has_no_symlink_chain(canon_session, &dir)
        || !check_owner_uid(&dir, canon_session)
    {
        return;
    }
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".md") || name.contains('/') || name.contains('\\') || name == ".." {
            continue;
        }
        files.push((name, entry.path()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in files {
        let rel_name = format!("{rel_prefix}-{name}");
        collect_single_sidecar(
            canon_session,
            &path,
            kind,
            &rel_name,
            total_bytes,
            out,
            warnings,
        );
    }
}

fn collect_single_sidecar(
    canon_session: &Path,
    path: &Path,
    kind: SidecarKind,
    rel_name: &str,
    total_bytes: &mut u64,
    out: &mut Vec<CanonicalSidecarArtifact>,
    warnings: &mut Vec<String>,
) {
    if !path.exists() && fs::symlink_metadata(path).is_err() {
        return;
    }
    if !is_regular_non_symlink_file(path)
        || !has_no_symlink_chain(canon_session, path)
        || !check_owner_uid(path, canon_session)
    {
        warnings.push(format!(
            "refused unsafe Grok Build sidecar path {}",
            path.display()
        ));
        return;
    }
    let Ok(canon_file) = canonicalize_clean(path) else {
        return;
    };
    if !canon_file.starts_with(canon_session) {
        warnings.push(format!(
            "refused out-of-session Grok Build sidecar path {}",
            path.display()
        ));
        return;
    }
    let Ok(meta) = fs::symlink_metadata(&canon_file) else {
        return;
    };
    if meta.len() == 0 || meta.len() > MAX_SIDECAR_FILE_BYTES {
        return;
    }
    if total_bytes.saturating_add(meta.len()) > MAX_SIDECAR_TOTAL_BYTES {
        return;
    }
    let Ok(bytes) = read_bounded_bytes(&canon_file, MAX_SIDECAR_FILE_BYTES) else {
        return;
    };
    *total_bytes = total_bytes.saturating_add(bytes.len() as u64);
    out.push(CanonicalSidecarArtifact {
        kind,
        relative_name: rel_name.to_string(),
        source_path: canon_file,
        copy_into_bundle: true,
        size_bytes: bytes.len() as u64,
        sha256: Some(sha256_bytes(&bytes)),
        inline_content: None,
    });
}

pub(crate) fn check_owner_uid(path: &Path, reference: &Path) -> bool {
    let expected = expected_owner_uid(reference);
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    matches_expected_uid(&meta, expected)
}

pub(crate) fn read_bounded_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>, std::io::Error> {
    let file = File::open(path)?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("file exceeds {max_bytes} byte limit"),
        ));
    }
    Ok(buf)
}

fn read_bounded_user_file(
    path: &Path,
    owner_ref: &Path,
    max_bytes: u64,
    warnings: &mut Vec<String>,
) -> Option<String> {
    if fs::symlink_metadata(path).is_err() {
        return None;
    }
    if !is_regular_non_symlink_file(path) || !check_owner_uid(path, owner_ref) {
        warnings.push(format!(
            "skipping unsafe Grok Build config file {}",
            path.display()
        ));
        return None;
    }
    match read_bounded_bytes(path, max_bytes) {
        Ok(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
        Err(err) => {
            warnings.push(format!(
                "skipping Grok Build config {}: {err}",
                path.display()
            ));
            None
        }
    }
}
