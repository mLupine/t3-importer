use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::claude::artifacts::{is_sensitive_env_entry, is_valid_t3_mcp_name};
use crate::claude::path_guard::{
    canonicalize_clean, expected_owner_uid, has_no_symlink_chain, has_parent_dir_component,
    is_regular_non_symlink_dir, is_regular_non_symlink_file, matches_expected_uid,
    resolve_contained_regular_file_anchored,
};
use crate::id::sha256_bytes;
use crate::model::{
    CanonicalMcpServer, CanonicalProjectSettings, CanonicalSidecarArtifact, McpEnvEntry,
    McpTransport, ModelOption, ModelSelection, RuntimeMode, SidecarKind, SourceKind,
};

pub const DEFAULT_CURSOR_MODEL: &str = "auto-smart";
const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;
const MAX_SIDECAR_FILE_BYTES: u64 = 5 * 1024 * 1024;
const MAX_SIDECAR_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

pub fn is_real_cursor_model(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && !(trimmed.starts_with('<') && trimmed.ends_with('>'))
}

/// Normalizes a Cursor model identifier and optional provider model options into T3 Code's
/// `ModelSelection` (`instanceId = "cursor"`).
pub fn normalize_cursor_model_selection(
    raw_model: Option<&str>,
    raw_options: Option<&[ModelOption]>,
) -> ModelSelection {
    let model = raw_model
        .map(str::trim)
        .filter(|s| is_real_cursor_model(s))
        .map(ToString::to_string)
        .unwrap_or_else(|| DEFAULT_CURSOR_MODEL.to_string());

    let options = raw_options
        .map(|opts| {
            opts.iter()
                .filter(|o| !o.id.trim().is_empty())
                .cloned()
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    ModelSelection {
        instance_id: SourceKind::Cursor.t3_driver().to_string(),
        model,
        options,
    }
}

/// Collects project-level T3 settings derived strictly from user-owned files under `cursor_home`
/// (`mcp.json` and `cli-config.json`).
///
/// Security boundary: NEVER reads repo-interior `.cursor/mcp.json` or `.cursor/cli.json` to
/// register enabled MCP commands or elevate `defaultRuntimeMode`.
pub fn collect_cursor_project_settings(
    cursor_home: &Path,
    warnings: &mut Vec<String>,
) -> Option<CanonicalProjectSettings> {
    if !is_regular_non_symlink_dir(cursor_home) {
        return None;
    }

    let mcp_path = cursor_home.join("mcp.json");
    let cli_config_path = cursor_home.join("cli-config.json");

    let mut source_files = Vec::new();
    let mut default_model_selection = None;
    let mut mcp_servers: BTreeMap<String, CanonicalMcpServer> = BTreeMap::new();

    if let Some(mcp_text) =
        read_bounded_user_file(&mcp_path, cursor_home, MAX_CONFIG_BYTES, warnings)
    {
        match serde_json::from_str::<Value>(&mcp_text) {
            Ok(doc) => {
                source_files.push(mcp_path.clone());
                if let Some(servers_obj) = doc.get("mcpServers").and_then(Value::as_object) {
                    extract_cursor_mcp_servers(servers_obj, &mut mcp_servers, warnings);
                }
            }
            Err(err) => {
                warnings.push(format!(
                    "failed to parse Cursor mcp.json {}: {err}",
                    mcp_path.display()
                ));
            }
        }
    }

    if let Some(cfg_text) =
        read_bounded_user_file(&cli_config_path, cursor_home, MAX_CONFIG_BYTES, warnings)
    {
        match serde_json::from_str::<Value>(&cfg_text) {
            Ok(doc) => {
                source_files.push(cli_config_path.clone());
                let raw_model = doc
                    .get("defaultModel")
                    .or_else(|| doc.get("model"))
                    .and_then(Value::as_str);
                if raw_model.is_some_and(is_real_cursor_model) {
                    default_model_selection =
                        Some(normalize_cursor_model_selection(raw_model, None));
                }
            }
            Err(err) => {
                warnings.push(format!(
                    "failed to parse Cursor cli-config.json {}: {err}",
                    cli_config_path.display()
                ));
            }
        }
    }

    if source_files.is_empty() {
        return None;
    }

    Some(CanonicalProjectSettings {
        default_model_selection,
        default_runtime_mode: Some(RuntimeMode::ApprovalRequired),
        mcp_servers,
        source_files,
    })
}

fn extract_cursor_mcp_servers(
    tbl: &serde_json::Map<String, Value>,
    out: &mut BTreeMap<String, CanonicalMcpServer>,
    warnings: &mut Vec<String>,
) {
    for (name, val) in tbl {
        if !is_valid_t3_mcp_name(name) {
            warnings.push(format!(
                "skipping Cursor MCP server `{name}`: name is not valid for T3 Code"
            ));
            continue;
        }
        let Some(cfg) = val.as_object() else {
            continue;
        };
        let mut enabled = cfg.get("enabled").and_then(Value::as_bool).unwrap_or(true);
        if cfg
            .get("disabled")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            enabled = false;
        }

        let mut has_unresolved = false;

        let command = cfg
            .get("command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let url = cfg
            .get("url")
            .or_else(|| cfg.get("serverUrl"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let transport = if let Some(cmd) = command {
            if has_unresolved_placeholder(&cmd) {
                has_unresolved = true;
            }
            let mut args = Vec::new();
            if let Some(arr) = cfg.get("args").and_then(Value::as_array) {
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
            if let Some(env_obj) = cfg.get("env").and_then(Value::as_object) {
                for (ek, ev) in env_obj {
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
            if let Some(h_obj) = cfg.get("headers").and_then(Value::as_object) {
                for (hk, hv) in h_obj {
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
            Some(McpTransport::Http { url: u, headers })
        } else {
            None
        };

        let Some(transport) = transport else {
            warnings.push(format!(
                "skipping Cursor MCP server `{name}`: missing both command and url"
            ));
            continue;
        };

        if has_unresolved && enabled {
            enabled = false;
            warnings.push(format!(
                "disabled Cursor MCP server `{name}` because it references unresolved environment variables"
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

/// Collects strictly contained sidecar artifacts for a Cursor session:
/// 1. `<session_dir>/compaction/*.md` (compaction segment summaries)
/// 2. Transcript-referenced plan files strictly inside `<cursor_home>/plans/`
/// 3. Transcript-referenced upload files strictly inside `<project_dir>/uploads/`
///
/// Never follows symlinks, never leaves allowlisted roots, enforces owner UID and size caps,
/// and never copies auth/cache/lock files.
pub fn collect_cursor_sidecar_artifacts(
    cursor_home: &Path,
    project_dir: Option<&Path>,
    session_dir: Option<&Path>,
    referenced_plan_paths: &[PathBuf],
    referenced_upload_paths: &[PathBuf],
    warnings: &mut Vec<String>,
) -> Vec<CanonicalSidecarArtifact> {
    let mut artifacts = Vec::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut total_bytes = 0u64;

    // 1. `<session_dir>/compaction/*.md`
    if let Some(sdir) = session_dir
        && is_regular_non_symlink_dir(sdir)
        && let Ok(canon_session) = canonicalize_clean(sdir)
    {
        let comp_dir = canon_session.join("compaction");
        if is_regular_non_symlink_dir(&comp_dir)
            && has_no_symlink_chain(&canon_session, &comp_dir)
            && check_owner_uid(&comp_dir, &canon_session)
            && let Ok(entries) = fs::read_dir(&comp_dir)
        {
            let mut files: Vec<(String, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !name.ends_with(".md")
                    || name.contains('/')
                    || name.contains('\\')
                    || name == ".."
                {
                    continue;
                }
                files.push((name, entry.path()));
            }
            files.sort_by(|a, b| a.0.cmp(&b.0));

            for (name, path) in files {
                let rel_name = format!("compaction-{name}");
                collect_contained_sidecar(
                    Some(&canon_session),
                    &comp_dir,
                    &path,
                    SidecarKind::Scratchpad,
                    &rel_name,
                    &mut seen_canon,
                    &mut total_bytes,
                    &mut artifacts,
                    warnings,
                );
            }
        }
    }

    // 2. Referenced plan files strictly under `<cursor_home>/plans/`
    if is_regular_non_symlink_dir(cursor_home) {
        let plans_dir = cursor_home.join("plans");
        if is_regular_non_symlink_dir(&plans_dir) && has_no_symlink_chain(cursor_home, &plans_dir) {
            let mut sorted_plans: Vec<&PathBuf> = referenced_plan_paths.iter().collect();
            sorted_plans.sort();
            sorted_plans.dedup();
            for p in sorted_plans {
                let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !fname.ends_with(".md") {
                    continue;
                }
                collect_contained_sidecar(
                    Some(cursor_home),
                    &plans_dir,
                    p,
                    SidecarKind::Plan,
                    fname,
                    &mut seen_canon,
                    &mut total_bytes,
                    &mut artifacts,
                    warnings,
                );
            }
        }
    }

    // 3. Referenced uploaded documents strictly under `<project_dir>/uploads/` or `<project_dir>/attachments/`
    if let Some(pdir) = project_dir
        && is_regular_non_symlink_dir(pdir)
    {
        let allowed_doc_dirs: Vec<PathBuf> = [pdir.join("uploads"), pdir.join("attachments")]
            .into_iter()
            .filter(|d| is_regular_non_symlink_dir(d) && has_no_symlink_chain(pdir, d))
            .collect();
        if !allowed_doc_dirs.is_empty() {
            let mut sorted_uploads: Vec<&PathBuf> = referenced_upload_paths.iter().collect();
            sorted_uploads.sort();
            sorted_uploads.dedup();
            for p in sorted_uploads {
                let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let rel_name = format!("upload-{fname}");
                // Pick the matching allowlisted root (`uploads` or `attachments`) so we don't emit
                // a false warning when the file lives in the other allowlisted root.
                let target_root = allowed_doc_dirs
                    .iter()
                    .find(|root| p.starts_with(root))
                    .unwrap_or(&allowed_doc_dirs[0]);
                collect_contained_sidecar(
                    Some(pdir),
                    target_root,
                    p,
                    SidecarKind::Scratchpad,
                    &rel_name,
                    &mut seen_canon,
                    &mut total_bytes,
                    &mut artifacts,
                    warnings,
                );
            }
        }
    }

    artifacts.sort_by(|a, b| a.relative_name.cmp(&b.relative_name));
    artifacts
}

#[allow(clippy::too_many_arguments)]
fn collect_contained_sidecar(
    anchor: Option<&Path>,
    allowed_root: &Path,
    candidate: &Path,
    kind: SidecarKind,
    rel_name: &str,
    seen_canon: &mut BTreeSet<PathBuf>,
    total_bytes: &mut u64,
    out: &mut Vec<CanonicalSidecarArtifact>,
    warnings: &mut Vec<String>,
) {
    if !candidate.is_absolute() || has_parent_dir_component(candidate) {
        return;
    }
    if fs::symlink_metadata(candidate).is_err() {
        return;
    }
    let owner_uid = expected_owner_uid(allowed_root);
    let Some(canon_file) =
        resolve_contained_regular_file_anchored(anchor, candidate, allowed_root, owner_uid)
    else {
        warnings.push(format!(
            "refused unsafe Cursor sidecar path {}",
            candidate.display()
        ));
        return;
    };
    if !seen_canon.insert(canon_file.clone()) {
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
            "skipping unsafe Cursor config file {}",
            path.display()
        ));
        return None;
    }
    match read_bounded_bytes(path, max_bytes) {
        Ok(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
        Err(err) => {
            warnings.push(format!("skipping Cursor config {}: {err}", path.display()));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_cursor_model_selection() {
        let def = normalize_cursor_model_selection(None, None);
        assert_eq!(def.instance_id, "cursor");
        assert_eq!(def.model, DEFAULT_CURSOR_MODEL);
        assert!(def.options.is_empty());

        let custom = normalize_cursor_model_selection(
            Some("deepseek-v41-flash-1017"),
            Some(&[ModelOption {
                id: "reasoning_effort".to_string(),
                value: json!("high"),
            }]),
        );
        assert_eq!(custom.instance_id, "cursor");
        assert_eq!(custom.model, "deepseek-v41-flash-1017");
        assert_eq!(custom.options.len(), 1);
    }
}
