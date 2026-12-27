use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::claude::artifacts::{is_sensitive_env_entry, is_valid_t3_mcp_name};
use crate::claude::path_guard::{
    canonicalize_clean, has_no_symlink_chain, has_parent_dir_component,
    is_regular_non_symlink_file, resolve_contained_regular_file_anchored,
};
use crate::id::sha256_bytes;
use crate::model::{
    AttachmentKind, CanonicalAttachment, CanonicalMcpServer, CanonicalProjectSettings,
    CanonicalSidecarArtifact, McpEnvEntry, McpTransport, ModelOption, ModelSelection, RuntimeMode,
    SidecarKind, SourceKind,
};

pub const DEFAULT_ANTIGRAVITY_MODEL: &str = "gemini-4-neon";
const MAX_SPILLOVER_BYTES: usize = 256 * 1024;
const MAX_MEDIA_BYTES: usize = 25 * 1024 * 1024;

pub fn is_real_antigravity_model(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && !(trimmed.starts_with('<') && trimmed.ends_with('>'))
}

/// Normalizes an Antigravity transcript model slug (e.g. `"gemini-4-neon-high"`,
/// `"claude-opus-5-5-high"`, `"gemini-4-hydrogen-tiered-high"`) into T3 Code's
/// `ModelSelection` (`instanceId = "antigravity"`, base model slug, and optional
/// `thought_level` option when the suffix represents a reasoning level).
pub fn normalize_antigravity_model_selection(raw: Option<&str>) -> ModelSelection {
    let trimmed = raw
        .map(str::trim)
        .filter(|s| is_real_antigravity_model(s))
        .unwrap_or(DEFAULT_ANTIGRAVITY_MODEL);

    let (base, thought_level) = split_antigravity_thought_level(trimmed);
    let mut options = Vec::new();
    if let Some(level) = thought_level {
        options.push(ModelOption {
            id: "thought_level".to_string(),
            value: json!(level),
        });
    }
    ModelSelection {
        instance_id: SourceKind::Antigravity.t3_driver().to_string(),
        model: base.to_string(),
        options,
    }
}

fn split_antigravity_thought_level(raw: &str) -> (&str, Option<&str>) {
    let levels = ["xhigh", "high", "medium", "low"];
    for level in levels {
        let suffix = format!("-{level}");
        if let Some(prefix) = raw.strip_suffix(&suffix) {
            if prefix.ends_with("-tiered") {
                return (raw, None);
            }
            if supports_thought_level_split(prefix) {
                return (prefix, Some(level));
            }
        }
    }
    (raw, None)
}

fn supports_thought_level_split(base: &str) -> bool {
    matches!(
        base,
        "gemini-4-neon"
            | "gemini-4-carbon"
            | "gemini-4-hydrogen"
            | "gemini-4-argon"
            | "gemini-helium"
            | "gemini-4-helium"
    ) || base.starts_with("claude-")
        || base.starts_with("gemini-3")
        || base.starts_with("gemini-4-")
}

pub fn antigravity_max_context_tokens(model: &str) -> u64 {
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("gemini") {
        1_048_576
    } else {
        200_000
    }
}

/// Decodes a `file://` URI or raw absolute path, rejecting remote URLs, relative paths,
/// NUL bytes, and `..` traversal components.
pub fn decode_file_uri_or_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let path_str = if let Some(rest) = trimmed.strip_prefix("file://") {
        let stripped = if let Some(after_local) = rest.strip_prefix("localhost/") {
            format!("/{after_local}")
        } else if rest.starts_with('/') {
            rest.to_string()
        } else {
            return None;
        };
        let without_query = stripped.split(['?', '#']).next().unwrap_or(&stripped);
        percent_decode_utf8(without_query)?
    } else if trimmed.contains("://") || trimmed.starts_with("data:") {
        return None;
    } else {
        trimmed.to_string()
    };

    if path_str.contains('\0') {
        return None;
    }
    #[cfg(windows)]
    let normalized = if path_str.len() >= 3
        && path_str.as_bytes()[0] == b'/'
        && path_str.as_bytes()[1].is_ascii_alphabetic()
        && path_str.as_bytes()[2] == b':'
    {
        &path_str[1..]
    } else {
        &path_str
    };
    #[cfg(not(windows))]
    let normalized = path_str.as_str();

    let pb = PathBuf::from(normalized);
    if !pb.is_absolute() || has_parent_dir_component(&pb) {
        return None;
    }
    Some(pb)
}

fn percent_decode_utf8(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Extracts a spillover file path from Antigravity truncation notices and hydrates up to
/// 256 KB ONLY when the resolved non-symlink regular file lies strictly inside
/// `<brain_dir>/.system_generated/steps` or `<brain_dir>/.system_generated/tasks`.
///
/// For truncation notices (`You can find the full output in a file at ...`, `The output was
/// large and was saved to: ...`, `Full output saved to: ...`), replaces the preview with the
/// hydrated output. For task-log lines (`Task logs are available at: file://...` or leading
/// `Log: file://...`), preserves the original status text and appends the hydrated log so
/// polling metadata (`Status: RUNNING`, etc.) is never lost (`M2`).
pub fn hydrate_contained_spillover(
    content: &str,
    brain_dir: Option<&Path>,
    expected_uid: Option<u32>,
    warnings: &mut Vec<String>,
) -> String {
    let Some((raw_uri, replace_whole)) = extract_spillover_uri(content) else {
        return content.to_string();
    };
    let Some(bdir) = brain_dir else {
        return content.to_string();
    };
    let Some(candidate) = decode_file_uri_or_path(raw_uri) else {
        warnings.push(format!(
            "refused invalid spillover output reference `{raw_uri}`"
        ));
        return content.to_string();
    };

    let steps_root = bdir.join(".system_generated").join("steps");
    let tasks_root = bdir.join(".system_generated").join("tasks");
    let resolved =
        resolve_contained_regular_file_anchored(Some(bdir), &candidate, &steps_root, expected_uid)
            .or_else(|| {
                resolve_contained_regular_file_anchored(
                    Some(bdir),
                    &candidate,
                    &tasks_root,
                    expected_uid,
                )
            });

    let Some(safe_path) = resolved else {
        warnings.push(format!(
            "refused spillover output outside session `.system_generated/{{steps,tasks}}` (or symlink): {}",
            candidate.display()
        ));
        return content.to_string();
    };

    let Ok(file) = File::open(&safe_path) else {
        return content.to_string();
    };
    let mut buf = Vec::new();
    let Ok(_) = file
        .take((MAX_SPILLOVER_BYTES + 1) as u64)
        .read_to_end(&mut buf)
    else {
        return content.to_string();
    };
    let truncated = buf.len() > MAX_SPILLOVER_BYTES;
    if truncated {
        buf.truncate(MAX_SPILLOVER_BYTES);
    }
    let mut hydrated = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        hydrated.push_str("\n... [truncated at 256 KB by t3-importer]");
    }
    if replace_whole {
        hydrated
    } else if hydrated.trim().is_empty() {
        content.to_string()
    } else {
        format!("{content}\n\n--- Task log ---\n{hydrated}")
    }
}

fn extract_spillover_uri(content: &str) -> Option<(&str, bool)> {
    // Truncation markers where replacing the truncated preview with the full file is desired.
    let replace_markers = [
        "You can find the full output in a file at ",
        "The output was large and was saved to: ",
        "Full output saved to: ",
    ];
    // Task-log markers: only match at line start with an explicit `file://` or absolute `/` path
    // (avoiding false positives on prose like `Git Log: abc123`) and append rather than replace.
    let append_line_prefix_markers = ["Task logs are available at: ", "Log: "];

    for line in content.lines() {
        let trimmed = line.trim();
        for marker in replace_markers {
            if let Some(pos) = trimmed.find(marker) {
                let rest = &trimmed[pos + marker.len()..];
                let candidate = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches(['.', ',', ';', ')', ']', '`']);
                if !candidate.is_empty() {
                    return Some((candidate, true));
                }
            }
        }
        // Skip hydrating `manage_task` status polling responses while still running (`Status: RUNNING`).
        if content.contains("Status: RUNNING") {
            continue;
        }
        for marker in append_line_prefix_markers {
            if let Some(rest) = trimmed.strip_prefix(marker) {
                let candidate = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches(['.', ',', ';', ')', ']', '`']);
                if candidate.starts_with("file://") || candidate.starts_with('/') {
                    return Some((candidate, false));
                }
            }
        }
    }
    None
}

/// Loads media attachments referenced by a `USER_INPUT` or tool result `media` array ONLY when
/// strictly contained inside `<brain_dir>`, `<app_data_root>/brain`, or `<app_data_root>/media_cas`
/// (with zero symlinks, zero `..` traversal, matching UID, and a 25 MB per-file read cap).
pub fn load_contained_media_attachments(
    media: &[Value],
    slot_prefix: &str,
    app_data_root: Option<&Path>,
    brain_dir: Option<&Path>,
    expected_uid: Option<u32>,
    warnings: &mut Vec<String>,
) -> Vec<CanonicalAttachment> {
    let mut out = Vec::new();
    let mut seen_hashes: HashSet<String> = HashSet::new();

    for (idx, item) in media.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(uri) = obj.get("uri").and_then(Value::as_str) else {
            continue;
        };
        let Some(candidate) = decode_file_uri_or_path(uri) else {
            warnings.push(format!(
                "skipped non-local or invalid media URI in `{slot_prefix}`: {uri}"
            ));
            continue;
        };

        let mut safe_path = None;
        if let Some(bdir) = brain_dir {
            let anchor = app_data_root.map(|r| r.join("brain"));
            safe_path = resolve_contained_regular_file_anchored(
                anchor.as_deref(),
                &candidate,
                bdir,
                expected_uid,
            );
        }
        if safe_path.is_none()
            && let Some(root) = app_data_root
        {
            let all_brains = root.join("brain");
            let media_cas = root.join("media_cas");
            safe_path = resolve_contained_regular_file_anchored(
                Some(root),
                &candidate,
                &all_brains,
                expected_uid,
            )
            .or_else(|| {
                resolve_contained_regular_file_anchored(
                    Some(root),
                    &candidate,
                    &media_cas,
                    expected_uid,
                )
            });
        }

        let Some(resolved) = safe_path else {
            warnings.push(format!(
                "refused media attachment outside Antigravity brain/media_cas (or symlink): {}",
                candidate.display()
            ));
            continue;
        };

        // M3: Strictly refuse any file inside `brain/<id>/scratch/` (even from another session!).
        if is_inside_brain_scratch(&resolved, app_data_root, brain_dir) {
            warnings.push(format!(
                "refused media attachment inside excluded Antigravity `scratch/` directory: {}",
                resolved.display()
            ));
            continue;
        }

        let Ok(file) = File::open(&resolved) else {
            warnings.push(format!(
                "could not open media attachment {}",
                resolved.display()
            ));
            continue;
        };
        let mut bytes = Vec::new();
        if file
            .take((MAX_MEDIA_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .is_err()
        {
            warnings.push(format!(
                "failed reading media attachment {}",
                resolved.display()
            ));
            continue;
        }
        if bytes.is_empty() {
            continue;
        }
        if bytes.len() > MAX_MEDIA_BYTES {
            warnings.push(format!(
                "skipped oversized media attachment (>25 MB): {}",
                resolved.display()
            ));
            continue;
        }

        let sha = sha256_bytes(&bytes);
        if !seen_hashes.insert(sha.as_str().to_string()) {
            continue;
        }

        let mime = obj
            .get("mime_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| infer_mime_from_path(&resolved));
        let kind = if mime.to_ascii_lowercase().starts_with("image/") {
            AttachmentKind::Image
        } else {
            AttachmentKind::File
        };
        let name = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("attachment")
            .to_string();

        out.push(CanonicalAttachment {
            slot_key: format!("{slot_prefix}:media:{idx}"),
            kind,
            name,
            mime_type: mime,
            bytes,
            sha256: sha,
        });
    }

    out
}

fn is_inside_brain_scratch(
    resolved: &Path,
    app_data_root: Option<&Path>,
    brain_dir: Option<&Path>,
) -> bool {
    if let Some(bdir) = brain_dir
        && let Ok(canon_bdir) = canonicalize_clean(bdir)
        && let Ok(rel) = resolved.strip_prefix(&canon_bdir)
        && rel
            .components()
            .next()
            .is_some_and(|c| c.as_os_str() == "scratch")
    {
        return true;
    }
    if let Some(root) = app_data_root
        && let Ok(canon_brains) = canonicalize_clean(&root.join("brain"))
        && let Ok(rel) = resolved.strip_prefix(&canon_brains)
    {
        let mut comps = rel.components();
        let _conv_id = comps.next();
        if comps.next().is_some_and(|c| c.as_os_str() == "scratch") {
            return true;
        }
    }
    false
}

fn infer_mime_from_path(path: &Path) -> String {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "pdf" => "application/pdf",
        "md" => "text/markdown",
        "txt" => "text/plain",
        "json" => "application/json",
        _ => "application/octet-stream",
    }
    .to_string()
}

/// Collects ONLY top-level regular non-symlink Markdown artifacts directly under `brain/<id>/*.md`
/// (never descending into `scratch/`, `.system_generated/`, `.user_uploaded/`, or copying
/// `.resolved*`, `.pem`, `.key`, or auth files).
pub fn collect_antigravity_sidecar_artifacts(
    app_data_root: &Path,
    brain_dir: &Path,
    expected_uid: Option<u32>,
) -> Vec<CanonicalSidecarArtifact> {
    let brain_root = app_data_root.join("brain");
    if !has_no_symlink_chain(&brain_root, brain_dir) {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(brain_dir) else {
        return Vec::new();
    };

    let mut artifacts = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || !name.to_ascii_lowercase().ends_with(".md") {
            continue;
        }
        let Some(safe_path) = resolve_contained_regular_file_anchored(
            Some(&brain_root),
            &path,
            brain_dir,
            expected_uid,
        ) else {
            continue;
        };
        let Ok(meta) = fs::metadata(&safe_path) else {
            continue;
        };
        let size_bytes = meta.len();
        if size_bytes == 0 || size_bytes > MAX_MEDIA_BYTES as u64 {
            continue;
        }
        let Ok(bytes) = fs::read(&safe_path) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let kind = if lower.contains("plan") {
            SidecarKind::Plan
        } else {
            SidecarKind::Scratchpad
        };
        artifacts.push(CanonicalSidecarArtifact {
            kind,
            relative_name: name,
            source_path: safe_path,
            copy_into_bundle: true,
            size_bytes,
            sha256: Some(sha256_bytes(&bytes)),
            inline_content: None,
        });
    }

    artifacts.sort_by(|a, b| a.relative_name.cmp(&b.relative_name));
    artifacts
}

/// Collects user-owned Antigravity MCP servers and conservative runtime mode defaults for
/// `trust_roots`. Every path in `trust_roots` (both `project_root` and `worktree_path` when
/// present) must be trusted by `trustedWorkspaces` before elevating above `ApprovalRequired`,
/// preventing bidirectional `.git` `gitdir:` trust borrowing. Never reads workspace-interior
/// `.agents/` or repo-controlled configs.
pub fn collect_antigravity_project_settings(
    gemini_dir: &Path,
    app_data_root: &Path,
    trust_roots: &[&Path],
    warnings: &mut Vec<String>,
) -> Option<CanonicalProjectSettings> {
    let mut settings = CanonicalProjectSettings::default();

    // 1. User-owned MCP server definitions (`<gemini_dir>/config/mcp_config.json`,
    //    `<gemini_dir>/settings.json`, `<app_data_root>/settings.json`).
    let mut mcp_candidates = vec![
        gemini_dir.join("config").join("mcp_config.json"),
        gemini_dir.join("settings.json"),
    ];
    let app_settings_path = app_data_root.join("settings.json");
    if !mcp_candidates.contains(&app_settings_path) {
        mcp_candidates.push(app_settings_path.clone());
    }

    for path in mcp_candidates {
        if !is_regular_non_symlink_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let cleaned = raw.strip_prefix('\u{FEFF}').unwrap_or(&raw);
        let Ok(val) = serde_json::from_str::<Value>(cleaned) else {
            warnings.push(format!(
                "ignoring malformed Antigravity config JSON {}",
                path.display()
            ));
            continue;
        };
        let Some(servers) = val.get("mcpServers").and_then(Value::as_object) else {
            continue;
        };
        if !settings.source_files.contains(&path) {
            settings.source_files.push(path.clone());
        }
        merge_antigravity_mcp_servers(&mut settings.mcp_servers, servers, warnings);
    }

    // 2. Conservative user-owned runtime mode from `<app_data_root>/settings.json`.
    if is_regular_non_symlink_file(&app_settings_path)
        && let Ok(raw) = fs::read_to_string(&app_settings_path)
        && let Ok(val) = serde_json::from_str::<Value>(raw.strip_prefix('\u{FEFF}').unwrap_or(&raw))
        && let Some(mode) = resolve_user_runtime_mode(&val, trust_roots)
    {
        settings.default_runtime_mode = Some(mode);
        if !settings.source_files.contains(&app_settings_path) {
            settings.source_files.push(app_settings_path);
        }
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

fn resolve_user_runtime_mode(settings_val: &Value, trust_roots: &[&Path]) -> Option<RuntimeMode> {
    let agent_mode = settings_val
        .get("agentMode")
        .and_then(Value::as_str)?
        .trim()
        .to_ascii_lowercase();
    if agent_mode.is_empty() {
        return None;
    }

    let trusted = !trust_roots.is_empty()
        && trust_roots
            .iter()
            .all(|p| is_workspace_trusted(settings_val, p));
    let tool_perm = settings_val
        .get("toolPermission")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());

    match agent_mode.as_str() {
        "accept-edits" | "auto-accept-edits" if trusted => Some(RuntimeMode::AutoAcceptEdits),
        "yolo" | "full-access" if trusted && tool_perm.as_deref() == Some("always-proceed") => {
            Some(RuntimeMode::FullAccess)
        }
        _ => Some(RuntimeMode::ApprovalRequired),
    }
}

fn is_workspace_trusted(settings_val: &Value, project_root: &Path) -> bool {
    let Some(trusted) = settings_val
        .get("trustedWorkspaces")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let canon_proj =
        canonicalize_clean(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    for entry in trusted {
        let Some(raw) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let p = Path::new(raw);
        if !p.is_absolute() || has_parent_dir_component(p) {
            continue;
        }
        let canon_entry = canonicalize_clean(p).unwrap_or_else(|_| p.to_path_buf());
        if canon_proj == canon_entry || canon_proj.starts_with(&canon_entry) {
            return true;
        }
    }
    false
}

fn merge_antigravity_mcp_servers(
    out: &mut BTreeMap<String, CanonicalMcpServer>,
    raw_map: &serde_json::Map<String, Value>,
    warnings: &mut Vec<String>,
) {
    for (name, cfg) in raw_map {
        if !is_valid_t3_mcp_name(name) {
            warnings.push(format!(
                "skipped Antigravity MCP server `{name}`: name is not valid in T3 Code"
            ));
            continue;
        }
        let Some(obj) = cfg.as_object() else {
            continue;
        };
        let cfg_enabled = !obj
            .get("disabled")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && obj.get("enabled").and_then(Value::as_bool).unwrap_or(true);

        let mut has_unresolved_placeholder = false;

        let transport = if let Some(cmd) = obj.get("command").and_then(Value::as_str) {
            let cmd = cmd.trim();
            if cmd.is_empty() {
                continue;
            }
            if contains_env_placeholder(cmd) {
                has_unresolved_placeholder = true;
            }
            let args: Vec<String> = obj
                .get("args")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| {
                            if contains_env_placeholder(s) {
                                has_unresolved_placeholder = true;
                            }
                            s.to_string()
                        })
                        .collect()
                })
                .unwrap_or_default();
            let env: Vec<McpEnvEntry> = obj
                .get("env")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| {
                            let val = v.as_str()?.to_string();
                            if contains_env_placeholder(&val) {
                                has_unresolved_placeholder = true;
                            }
                            let sensitive = is_sensitive_env_entry(k, &val);
                            Some(McpEnvEntry {
                                name: k.clone(),
                                value: val,
                                sensitive,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(McpTransport::Stdio {
                command: cmd.to_string(),
                args,
                env,
            })
        } else if let Some(url) = obj
            .get("serverUrl")
            .or_else(|| obj.get("url"))
            .or_else(|| obj.get("httpUrl"))
            .and_then(Value::as_str)
        {
            let url = url.trim();
            if url.is_empty() {
                continue;
            }
            if contains_env_placeholder(url) {
                has_unresolved_placeholder = true;
            }
            let headers: Vec<McpEnvEntry> = obj
                .get("headers")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| {
                            let val = v.as_str()?.to_string();
                            if contains_env_placeholder(&val) {
                                has_unresolved_placeholder = true;
                            }
                            let sensitive = is_sensitive_env_entry(k, &val);
                            Some(McpEnvEntry {
                                name: k.clone(),
                                value: val,
                                sensitive,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(McpTransport::Http {
                url: url.to_string(),
                headers,
            })
        } else {
            None
        };

        let Some(transport) = transport else {
            continue;
        };

        let enabled = if has_unresolved_placeholder {
            warnings.push(format!(
                "disabled imported Antigravity MCP server `{name}` because it contains unresolved env placeholders"
            ));
            false
        } else {
            cfg_enabled
        };

        out.insert(
            name.clone(),
            CanonicalMcpServer {
                enabled,
                transport: Some(transport),
            },
        );
    }
}

fn contains_env_placeholder(s: &str) -> bool {
    if s.contains("${") || s.contains("{env:") {
        return true;
    }
    // Also detect bare POSIX `$UPPER_VAR` references (e.g. `$API_KEY`, `$MY_TOKEN`).
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next.is_ascii_uppercase() || next == b'_' {
                let mut j = i + 2;
                while j < bytes.len()
                    && (bytes[j].is_ascii_uppercase()
                        || bytes[j].is_ascii_digit()
                        || bytes[j] == b'_')
                {
                    j += 1;
                }
                if j - (i + 1) >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_antigravity_models_and_thought_levels() {
        let neon = normalize_antigravity_model_selection(Some("gemini-4-neon-high"));
        assert_eq!(neon.instance_id, "antigravity");
        assert_eq!(neon.model, "gemini-4-neon");
        assert_eq!(neon.options.len(), 1);
        assert_eq!(neon.options[0].id, "thought_level");
        assert_eq!(neon.options[0].value, json!("high"));

        let xhigh = normalize_antigravity_model_selection(Some("gemini-4-neon-xhigh"));
        assert_eq!(xhigh.model, "gemini-4-neon");
        assert_eq!(xhigh.options[0].value, json!("xhigh"));

        let tiered = normalize_antigravity_model_selection(Some("gemini-4-hydrogen-tiered-high"));
        assert_eq!(tiered.model, "gemini-4-hydrogen-tiered-high");
        assert!(tiered.options.is_empty());

        let orch = normalize_antigravity_model_selection(Some("gemini-pro-orchestrator-neon"));
        assert_eq!(orch.model, "gemini-pro-orchestrator-neon");
        assert!(orch.options.is_empty());

        let synth = normalize_antigravity_model_selection(Some("<synthetic>"));
        assert_eq!(synth.model, DEFAULT_ANTIGRAVITY_MODEL);
        assert!(synth.options.is_empty());
    }

    #[test]
    fn decodes_file_uris_and_rejects_traversal_and_remote_urls() {
        assert_eq!(
            decode_file_uri_or_path("file:///Users/alice/my%20repo/file.png"),
            Some(PathBuf::from("/Users/alice/my repo/file.png"))
        );
        assert_eq!(
            decode_file_uri_or_path("file://localhost/tmp/test.txt"),
            Some(PathBuf::from("/tmp/test.txt"))
        );
        assert!(decode_file_uri_or_path("file:///Users/alice/../etc/passwd").is_none());
        assert!(decode_file_uri_or_path("https://example.com/a.png").is_none());
        assert!(decode_file_uri_or_path("relative/path.png").is_none());
    }
}
