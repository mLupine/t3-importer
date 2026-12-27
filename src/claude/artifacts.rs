use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::claude::ClaudeSourceConfig;
use crate::claude::jsonl::parse_claude_session;
use crate::claude::path_guard::{
    AllowedArtifactRoots, canonicalize_clean, deterministic_file_mtime, has_no_symlink_chain,
    is_regular_non_symlink_dir, is_regular_non_symlink_file, matches_expected_uid,
};
use crate::id::{sha256_bytes, sha256_short};
use crate::model::{
    CanonicalMcpServer, CanonicalProjectSettings, CanonicalSidecarArtifact, CanonicalSubagent,
    ItemStatus, McpEnvEntry, McpTransport, ModelOption, ModelSelection, NativeSessionId,
    RuntimeMode, SidecarKind, SourceKind,
};

const RESERVED_MCP_NAMES: &[&str] = &["t3-code", "t3-code-direct"];
const MAX_MCP_NAME_LEN: usize = 48;

pub fn load_subagent_records(
    cfg: &ClaudeSourceConfig,
    sidecar_dir: &Path,
    warnings: &mut Vec<String>,
) -> HashMap<String, CanonicalSubagent> {
    let mut out = HashMap::new();
    if !is_regular_non_symlink_dir(sidecar_dir) {
        return out;
    }
    let subagents_dir = sidecar_dir.join("subagents");
    if !is_regular_non_symlink_dir(&subagents_dir)
        || !has_no_symlink_chain(sidecar_dir, &subagents_dir)
    {
        return out;
    }

    let mut jsonl_files = Vec::new();
    collect_subagent_jsonl_recursive(&subagents_dir, &mut jsonl_files);
    jsonl_files.sort();

    for path in jsonl_files {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let parent_dir = path.parent().unwrap_or(&subagents_dir);
        let rel_prefix = parent_dir
            .strip_prefix(&subagents_dir)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| {
                p.components()
                    .map(|c| c.as_os_str().to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join("__")
            });

        let base_agent_id = stem.strip_prefix("agent-").unwrap_or(stem);
        let agent_id = match rel_prefix {
            Some(pref) => format!("{pref}__{base_agent_id}"),
            None => base_agent_id.to_string(),
        };

        let meta_path = parent_dir.join(format!("{stem}.meta.json"));
        let meta: Option<Value> = if is_regular_non_symlink_file(&meta_path) {
            fs::read_to_string(&meta_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        } else {
            None
        };

        let child_native_id = match NativeSessionId::new(format!("agent-{agent_id}")) {
            Ok(id) => id,
            Err(_) => continue,
        };
        let child_session = match parse_claude_session(cfg, &path, &child_native_id, true) {
            Ok(cs) => Some(Box::new(cs)),
            Err(err) => {
                warnings.push(format!(
                    "subagent {}: failed to parse: {err}",
                    path.display()
                ));
                None
            }
        };

        let tool_use_id = meta
            .as_ref()
            .and_then(|m| m.get("toolUseId"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let agent_type = meta
            .as_ref()
            .and_then(|m| m.get("agentType"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let model = meta
            .as_ref()
            .and_then(|m| m.get("pickedEffortModel"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| {
                child_session
                    .as_ref()
                    .map(|c| c.model_selection.model.clone())
            });
        let title = meta
            .as_ref()
            .and_then(|m| m.get("description"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| child_session.as_ref().map(|c| c.title.clone()))
            .unwrap_or_else(|| format!("Subagent {agent_id}"));
        let prompt = child_session
            .as_ref()
            .and_then(|c| c.turns.first())
            .map(|t| t.user_text.clone())
            .unwrap_or_default();
        let result = child_session
            .as_deref()
            .and_then(extract_final_assistant_text);
        let started_at = child_session
            .as_ref()
            .map(|c| c.created_at)
            .unwrap_or_else(|| deterministic_file_mtime(&path));
        let completed_at = child_session
            .as_ref()
            .map(|c| c.updated_at)
            .unwrap_or(started_at);
        let finished = meta
            .as_ref()
            .and_then(|m| m.get("finished"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let status = if finished {
            ItemStatus::Completed
        } else {
            ItemStatus::Interrupted
        };

        out.insert(
            agent_id.clone(),
            CanonicalSubagent {
                native_agent_id: agent_id,
                tool_use_id,
                title,
                agent_type,
                model,
                prompt,
                result,
                attachments: Vec::new(),
                status,
                started_at,
                completed_at,
                child_session,
            },
        );
    }

    out
}

fn collect_subagent_jsonl_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if !is_regular_non_symlink_dir(dir) {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if is_regular_non_symlink_dir(&p) {
            if entry.file_name().to_str() == Some("model-calls") {
                continue;
            }
            collect_subagent_jsonl_recursive(&p, out);
        } else if is_regular_non_symlink_file(&p)
            && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
        {
            out.push(p);
        }
    }
}

fn extract_final_assistant_text(session: &crate::model::CanonicalSession) -> Option<String> {
    for turn in session.turns.iter().rev() {
        for item in turn.items.iter().rev() {
            if let crate::model::CanonicalItem::AssistantMessage { text, .. } = item
                && !text.trim().is_empty()
            {
                return Some(text.clone());
            }
        }
    }
    None
}

pub fn collect_sidecar_artifacts(
    cfg: &ClaudeSourceConfig,
    native_session_id: &NativeSessionId,
    sidecar_dir: &Path,
    project_slug_dir: Option<&Path>,
    project_root: &Path,
    expected_uid: Option<u32>,
    referenced_paths: &BTreeSet<PathBuf>,
) -> Vec<CanonicalSidecarArtifact> {
    let mut artifacts = Vec::new();
    let mut seen_sources = BTreeSet::new();

    let sidecar_valid = match project_slug_dir {
        Some(slug_dir) => {
            is_regular_non_symlink_dir(sidecar_dir) && has_no_symlink_chain(slug_dir, sidecar_dir)
        }
        None => is_regular_non_symlink_dir(sidecar_dir),
    };

    if sidecar_valid {
        collect_dir_files(
            Some(sidecar_dir),
            &sidecar_dir.join("tool-results"),
            SidecarKind::ToolResult,
            true,
            expected_uid,
            &mut seen_sources,
            &mut artifacts,
        );

        collect_dir_files(
            Some(sidecar_dir),
            &sidecar_dir.join("workflows"),
            SidecarKind::Workflow,
            true,
            expected_uid,
            &mut seen_sources,
            &mut artifacts,
        );
    }

    let fh_dir = cfg
        .claude_home
        .join("file-history")
        .join(native_session_id.as_str());
    collect_dir_files(
        Some(&cfg.claude_home),
        &fh_dir,
        SidecarKind::FileHistory,
        true,
        expected_uid,
        &mut seen_sources,
        &mut artifacts,
    );

    let allowed_roots = AllowedArtifactRoots::new(
        &cfg.claude_home,
        project_slug_dir,
        sidecar_dir,
        Some(project_root),
        expected_uid,
    );
    for p in referenced_paths {
        let Some((kind, canon_path)) = allowed_roots.validate_referenced_path(p) else {
            continue;
        };
        if !seen_sources.insert(canon_path.clone()) {
            continue;
        }
        if let Some(art) = build_artifact(kind, &canon_path, true, expected_uid) {
            artifacts.push(art);
        }
    }

    let plans_dir = cfg.claude_home.join("plans");
    if is_regular_non_symlink_dir(&plans_dir)
        && has_no_symlink_chain(&cfg.claude_home, &plans_dir)
        && let Ok(rd) = fs::read_dir(&plans_dir)
    {
        for entry in rd.flatten() {
            let p = entry.path();
            if !is_regular_non_symlink_file(&p) {
                continue;
            }
            let Ok(canon_p) = canonicalize_clean(&p) else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().to_string();
            if name.contains(native_session_id.as_str())
                && seen_sources.insert(canon_p.clone())
                && let Some(art) = build_artifact(SidecarKind::Plan, &canon_p, true, expected_uid)
            {
                artifacts.push(art);
            }
        }
    }

    if let Some(slug_dir) = project_slug_dir {
        collect_dir_files(
            Some(slug_dir),
            &slug_dir.join("memory"),
            SidecarKind::MemoryLink,
            false,
            expected_uid,
            &mut seen_sources,
            &mut artifacts,
        );
    }

    // Disambiguate colliding basenames within the same SidecarKind so distinct files
    // from different directories never overwrite each other.
    let mut name_counts: HashMap<(SidecarKind, String), usize> = HashMap::new();
    for art in &artifacts {
        *name_counts
            .entry((art.kind, art.relative_name.clone()))
            .or_insert(0) += 1;
    }
    for art in &mut artifacts {
        if name_counts
            .get(&(art.kind, art.relative_name.clone()))
            .copied()
            .unwrap_or(0)
            > 1
        {
            let tag = &sha256_short(&art.source_path.to_string_lossy())[..8];
            art.relative_name = format!("{tag}-{}", art.relative_name);
        }
    }

    artifacts.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.relative_name.cmp(&b.relative_name))
    });
    artifacts
}

fn collect_dir_files(
    anchor: Option<&Path>,
    dir: &Path,
    kind: SidecarKind,
    copy_into_bundle: bool,
    expected_uid: Option<u32>,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<CanonicalSidecarArtifact>,
) {
    if !is_regular_non_symlink_dir(dir) {
        return;
    }
    if let Some(a) = anchor
        && !has_no_symlink_chain(a, dir)
    {
        return;
    }
    let Ok(canon_dir) = canonicalize_clean(dir) else {
        return;
    };
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if !is_regular_non_symlink_file(&p) {
            continue;
        }
        let Ok(canon_p) = canonicalize_clean(&p) else {
            continue;
        };
        if !canon_p.starts_with(&canon_dir) || !seen.insert(canon_p.clone()) {
            continue;
        }
        if let Some(art) = build_artifact(kind, &canon_p, copy_into_bundle, expected_uid) {
            out.push(art);
        }
    }
}

fn build_artifact(
    kind: SidecarKind,
    path: &Path,
    copy_into_bundle: bool,
    expected_uid: Option<u32>,
) -> Option<CanonicalSidecarArtifact> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file()
        || meta.file_type().is_symlink()
        || !matches_expected_uid(&meta, expected_uid)
    {
        return None;
    }
    let size_bytes = meta.len();
    let sha256 = if copy_into_bundle && size_bytes <= 32 * 1024 * 1024 {
        fs::read(path).ok().map(|b| sha256_bytes(&b))
    } else {
        None
    };
    let relative_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "artifact".to_string());
    Some(CanonicalSidecarArtifact {
        kind,
        relative_name,
        source_path: path.to_path_buf(),
        copy_into_bundle,
        size_bytes,
        sha256,
        inline_content: None,
    })
}

pub fn collect_project_settings(
    cfg: &ClaudeSourceConfig,
    project_root: &Path,
    session_cwd: &Path,
) -> Option<CanonicalProjectSettings> {
    let mut settings = CanonicalProjectSettings::default();
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut disabled_mcp_names: HashSet<String> = HashSet::new();
    let mut approved_mcpjson_names: HashSet<String> = HashSet::new();
    let mut enable_all_project_mcp = false;

    // 1. ~/.claude.json user-trusted project entries (including explicit `.mcp.json` approvals).
    if is_regular_non_symlink_file(&cfg.claude_json_path)
        && let Ok(raw) = fs::read_to_string(&cfg.claude_json_path)
        && let Ok(root_val) = serde_json::from_str::<Value>(&raw)
        && let Some(projects) = root_val.get("projects").and_then(Value::as_object)
    {
        for key_path in [project_root, session_cwd] {
            let key = key_path.to_string_lossy();
            if let Some(entry) = projects.get(key.as_ref()) {
                if !settings.source_files.contains(&cfg.claude_json_path) {
                    settings.source_files.push(cfg.claude_json_path.clone());
                }
                if entry
                    .get("enableAllProjectMcpServers")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    enable_all_project_mcp = true;
                }
                if let Some(enabled_arr) =
                    entry.get("enabledMcpjsonServers").and_then(Value::as_array)
                {
                    for name in enabled_arr.iter().filter_map(Value::as_str) {
                        if is_valid_t3_mcp_name(name) {
                            approved_mcpjson_names.insert(name.to_string());
                        }
                    }
                }
                if let Some(mcps) = entry.get("mcpServers").and_then(Value::as_object) {
                    merge_mcp_servers(&mut settings.mcp_servers, mcps, |_| true);
                }
                for disabled_key in ["disabledMcpServers", "disabledMcpjsonServers"] {
                    if let Some(disabled) = entry.get(disabled_key).and_then(Value::as_array) {
                        for name in disabled.iter().filter_map(Value::as_str) {
                            if is_valid_t3_mcp_name(name) {
                                disabled_mcp_names.insert(name.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. <project>/.mcp.json (repo-controlled): NEVER enable commands from a checked-in `.mcp.json`
    //    unless the user explicitly approved that server in `~/.claude.json`.
    let mcp_json = project_root.join(".mcp.json");
    if is_regular_non_symlink_file(&mcp_json)
        && let Ok(raw) = fs::read_to_string(&mcp_json)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(mcps) = val.get("mcpServers").and_then(Value::as_object)
    {
        settings.source_files.push(mcp_json);
        let mut repo_mcps = BTreeMap::new();
        merge_mcp_servers(&mut repo_mcps, mcps, |name| {
            enable_all_project_mcp || approved_mcpjson_names.contains(name)
        });
        for (name, srv) in repo_mcps {
            // Do not overwrite a server already defined directly in user-owned `~/.claude.json`.
            settings.mcp_servers.entry(name).or_insert(srv);
        }
    }

    // Apply disabled overrides LAST so `.mcp.json` cannot re-enable servers the user disabled.
    for name in disabled_mcp_names {
        settings
            .mcp_servers
            .entry(name)
            .and_modify(|s| s.enabled = false)
            .or_insert(CanonicalMcpServer {
                enabled: false,
                transport: None,
            });
    }

    // 3. <project>/.claude/settings.json and settings.local.json.
    //    Security boundary: BOTH files live inside the project tree (a cloned repo or archive can
    //    ship a tracked `.claude/settings.local.json`!), so NO file inside `<project_root>` may
    //    ever elevate `defaultRuntimeMode` above `ApprovalRequired`.
    for rel in [".claude/settings.json", ".claude/settings.local.json"] {
        let path = project_root.join(rel);
        if !is_regular_non_symlink_file(&path) {
            continue;
        };
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        settings.source_files.push(path);
        if let Some(m) = val.get("model").and_then(Value::as_str)
            && !m.trim().is_empty()
            && !(m.trim().starts_with('<') && m.trim().ends_with('>'))
        {
            model = Some(m.trim().to_string());
        }
        if let Some(e) = val.get("effortLevel").and_then(Value::as_str)
            && !e.trim().is_empty()
        {
            effort = Some(e.trim().to_string());
        }
        if let Some(mode) = val
            .get("permissions")
            .and_then(|p| p.get("defaultMode"))
            .and_then(Value::as_str)
        {
            settings.default_runtime_mode = match mode {
                "bypassPermissions" | "acceptEdits" | "default" | "plan" | "dontAsk" => {
                    Some(RuntimeMode::ApprovalRequired)
                }
                _ => settings.default_runtime_mode,
            };
        }
    }

    if let Some(m) = model {
        let mut options = Vec::new();
        if let Some(eff) = effort {
            options.push(ModelOption {
                id: "effort".to_string(),
                value: Value::String(eff),
            });
        }
        settings.default_model_selection = Some(ModelSelection {
            instance_id: SourceKind::ClaudeCode.t3_driver().to_string(),
            model: m,
            options,
        });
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

pub(crate) fn is_valid_t3_mcp_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_MCP_NAME_LEN
        && !RESERVED_MCP_NAMES.contains(&name)
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn merge_mcp_servers<F>(
    out: &mut BTreeMap<String, CanonicalMcpServer>,
    raw_map: &serde_json::Map<String, Value>,
    mut is_approved: F,
) where
    F: FnMut(&str) -> bool,
{
    for (name, cfg) in raw_map {
        if !is_valid_t3_mcp_name(name) {
            continue;
        }
        let cfg_enabled = !cfg
            .get("disabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let enabled = cfg_enabled && is_approved(name);
        let transport = if let Some(cmd) = cfg.get("command").and_then(Value::as_str) {
            let args = cfg
                .get("args")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let env = cfg
                .get("env")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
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
                })
                .unwrap_or_default();
            Some(McpTransport::Stdio {
                command: cmd.to_string(),
                args,
                env,
            })
        } else if let Some(url) = cfg.get("url").and_then(Value::as_str) {
            let headers = cfg
                .get("headers")
                .and_then(Value::as_object)
                .map(|m| {
                    m.iter()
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
                })
                .unwrap_or_default();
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

pub(crate) fn is_sensitive_env_entry(key: &str, value: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    let by_name = [
        "KEY",
        "TOKEN",
        "SECRET",
        "PASS",
        "PWD",
        "AUTH",
        "CREDENTIAL",
        "COOKIE",
        "SESSION",
        "PRIVATE",
        "CERT",
        "BEARER",
        "DSN",
        "CONNECTION",
    ]
    .iter()
    .any(|pat| upper.contains(pat));
    if by_name {
        return true;
    }

    let trimmed = value.trim();
    let has_url_credentials = trimmed.find("://").is_some_and(|scheme_end| {
        let after_scheme = &trimmed[scheme_end + 3..];
        let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
        authority.contains('@')
    });
    has_url_credentials
        || trimmed.starts_with("Bearer ")
        || trimmed.starts_with("Basic ")
        || trimmed.starts_with("sk-")
        || trimmed.starts_with("ghp_")
        || trimmed.starts_with("gho_")
        || trimmed.starts_with("github_pat_")
        || trimmed.starts_with("xoxb-")
        || trimmed.starts_with("xoxp-")
        || trimmed.starts_with("AIza")
        || trimmed.starts_with("AKIA")
}
